"""생성 평가 시범(tests 전용, 2026-11-14): 공정하게 문맥을 만들고 생성·판정하는지 눈으로 확인(문항 몇 개).

방법: fixed·struct(크기 맞춤, 정적), 최종안(우리 잎 + Ward 트리 + 올라가기, 튜닝된 δ·ε), 정답 근거(상한).
문맥: 검색 순위대로 칸을 담아 bge-m3 토큰 2,048 예산(마지막 칸은 잘라 맞춤) — 검색 채점과 같은 목록(experiments/rag/climb_exp.climb).
생성: Gemma 4 12B(GPU 0, 탐욕). Qasper는 LongBench 공식 지시문, docx·vectara는 한두 문장 지시문.
판정: Llama-3.1-8B(GPU 1). '모름'류 답은 판정 없이 틀림. 지표: 토큰 F1 + 판정.

  source env.sh && CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH=src .venv311/bin/python -W ignore experiments/rag/gen_pilot.py
"""
import collections
import json
import pickle
import re
import string
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src")); sys.path.insert(0, str(HERE))
import climb_exp as CE  # noqa: E402
from rag import chunks as C, index as I  # noqa: E402
from rag.datasets import load  # noqa: E402

N_Q, BUDGET = 3, 2048
JUDGE = "Qwen/Qwen2.5-32B-Instruct"     # 2026-11-14: Judge's Verdict(arXiv 2510.09738)에서 사람 수준, 8B는 관대함으로 교체
P_QASPER = ("You are given a scientific article and a question. Answer the question as concisely as you can, using a single phrase or sentence if possible. "
            "If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, "
            "answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nArticle: {ctx}\n\n Answer the question based on the above article "
            "as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, "
            "write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\n"
            "Question: {q}\n\nAnswer:")
P_DOC = ("Answer the question using only the context below. Answer in one or two sentences. If the context does not contain the answer, reply \"Unknown\".\n\n"
         "Context:\n{ctx}\n\nQuestion: {q}\nAnswer:")
P_JUDGE = """You are grading an answer. Compare the predicted answer only with the gold answer; do not use outside knowledge.
It is CORRECT if it conveys the same key information as the gold answer (wording may differ; it may be shorter but must not miss the main point or contradict it).
Rules: an answer saying the information is unknown/unanswerable is INCORRECT. Yes/no must match. Numbers must match.
Examples:
Q: What dataset do they use? Gold: SQuAD and TriviaQA Pred: They use SQuAD. -> INCORRECT
Q: What dataset do they use? Gold: SQuAD Pred: The authors evaluate on the SQuAD benchmark. -> CORRECT
Q: How many layers? Gold: 12 Pred: Unknown -> INCORRECT
Q: Is it trained jointly? Gold: Yes Pred: The model shares an encoder across tasks. -> INCORRECT

Question: {q}
Gold answer: {gold}
Predicted answer: {pred}
Reply with exactly one word: CORRECT or INCORRECT."""


def norm(s):
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def f1(pred, gold):
    p, g = norm(pred).split(), norm(gold).split()
    c = sum((collections.Counter(p) & collections.Counter(g)).values())
    if c == 0:
        return 0.0
    return 2 * c / (len(p) + len(g))


def context(m, items, ds, count):
    parts, used = [], 0
    for v in items:
        if used >= BUDGET:
            break
        nd = m.nodes[v]; d = m.rows[nd["lo"]]["doc_id"]
        t = "\n".join(ds.docs[d][s:e] for s, e in m.span(v))
        n = count([t])[0]
        if used + n > BUDGET:                        # 토큰 예산에 정확히 맞게(글자 길이 이분 탐색)
            lo, hi = 0, len(t)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if count([t[:mid]])[0] <= BUDGET - used:
                    lo = mid
                else:
                    hi = mid - 1
            t = t[:lo]; n = count([t])[0]
        parts.append(t); used += n
    return "\n\n".join(parts), used, len(parts)


def qasper_golds():
    """Qasper 공식 채점: 주석자 정답 전부(답 없음 제외) → {question_id: [답…]}."""
    import pandas as pd
    out = {}
    for sp in ("validation", "test"):
        df = pd.read_parquet(HERE.parents[1] / "data/raw_bench/qasper/qasper" / sp / "0000.parquet")
        for qa in df["qas"]:
            for qid, ans in zip(qa["question_id"], qa["answers"]):
                gs = []
                for a in ans["answer"]:
                    if a["unanswerable"]:
                        continue
                    g = a["free_form_answer"] or "; ".join(a["extractive_spans"]) or ("Yes" if a["yes_no"] else "No" if a["yes_no"] is not None else "")
                    if g and g not in gs:
                        gs.append(g)
                out[qid] = gs
    return out


def main():
    from common.models import generate_batch, load_llm, make_token_counter
    count = make_token_counter()
    QG = qasper_golds()
    jobs = []
    for dn in ("docx_corpus", "qasper"):
        ds = load(dn)
        qs, qpos, QV, starts = CE.setup(ds)
        ev = sorted([q for q in qs if q.split == "eval"], key=lambda q: q.qid)
        rng = np.random.default_rng(1); pick = [ev[i] for i in rng.choice(len(ev), N_Q, replace=False)]
        match = json.loads((CE.OUT / f"match_{dn}.json").read_text())
        t5 = json.loads((CE.OUT / f"tune_{dn}_ours.json").read_text())
        tr5 = pickle.loads((CE.OUT / "trees" / f"{dn}_ours.pkl").read_bytes())
        methods = [("fixed", CE.Method(ds, match["fixed"]["name"], CE.CH_ROOT, CE.IX_ROOT), None, None),
                   ("struct", CE.Method(ds, match["struct"]["name"], CE.CH_ROOT, CE.IX_ROOT), None, None),
                   ("최종안", CE.Method(ds, t5["leaf_name"], C.CHUNKS_DIR, I.INDEX_DIR, tr5), t5["best"]["delta"], t5["best"]["eps"])]
        for lab, m, dl, ep in methods:
            orders = m.orders(ds, pick, qpos, QV)
            for q in pick:
                items, _ = CE.climb(m, orders[q.qid], QV[qpos[q.qid]].astype(np.float32), dl, ep, BUDGET)
                ctx, used, k = context(m, items, ds, count)
                jobs.append({"ds": dn, "method": lab, "q": q, "ctx": ctx, "tok": used, "k": k,
                             "kinds": [m.nodes[v].get("kind", "청크") for v in items[:k]]})
        for q in pick:
            ctx = "\n\n".join(" ".join(t.split()) for t in q.texts)
            jobs.append({"ds": dn, "method": "정답근거", "q": q, "ctx": ctx, "tok": count([ctx])[0], "k": len(q.texts), "kinds": []})
    llm = load_llm()
    prompts = [(P_QASPER if j["ds"] == "qasper" else P_DOC).format(ctx=j["ctx"], q=j["q"].question) for j in jobs]
    outs = []
    for i in range(0, len(prompts), 8):
        outs += generate_batch(llm, prompts[i:i + 8], max_new_tokens=96)
    del llm
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.cuda.empty_cache()
    from transformers import BitsAndBytesConfig
    jt = AutoTokenizer.from_pretrained(JUDGE); jt.pad_token = jt.pad_token or jt.eos_token
    jm = AutoModelForCausalLM.from_pretrained(JUDGE, device_map={"": 1}, dtype=torch.bfloat16,
                                              quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                                                     bnb_4bit_compute_dtype=torch.bfloat16)).eval()
    print(f"판정 모델 메모리 {torch.cuda.memory_allocated(1) / 2**30:.1f}GB", flush=True)
    golds = [QG.get(j["q"].qid) or [j["q"].answer] if j["ds"] == "qasper" else [j["q"].answer] for j in jobs]
    jp = [P_JUDGE.format(q=j["q"].question, gold=" || ".join(g) + ("  (any one of these is acceptable)" if len(g) > 1 else ""), pred=o)
          for j, o, g in zip(jobs, outs, golds)]
    jo = []
    for i in range(0, len(jp), 4):                   # 판정 모델 32B 4비트(19GB): 카드당 22GB 안에서 작은 배치
        jo += generate_batch((jt, jm), jp[i:i + 4], max_new_tokens=4)
    for j, o, r, g in zip(jobs, outs, jo, golds):
        refuse = bool(re.match(r"\W*(unknown|unanswerable)\b", o, re.I))
        j.update(pred=o, f1=max(f1(o, x) for x in g), golds=g, judge=0 if refuse else int(r.strip().upper().startswith("CORRECT")), raw=r.strip())
    cur = None
    for j in jobs:
        if (j["ds"], j["q"].qid) != cur:
            cur = (j["ds"], j["q"].qid)
            print(f"\n■ [{j['ds']}] {j['q'].question}\n  정답({len(j['golds'])}개): {' || '.join(j['golds'])[:200]}")
        print(f"  - {j['method']:<6} 문맥 {j['tok']:>4}토큰·{j['k']}칸{(' ' + str(sorted(set(j['kinds'])))) if j['kinds'] else ''} | F1 {100 * j['f1']:5.1f} 판정 {'O' if j['judge'] else 'X'}({j['raw']}) | {j['pred'][:110]}")
    print("\n요약(문항 평균, ×100):")
    for dn in ("docx_corpus", "qasper"):
        for lab in ("fixed", "struct", "최종안", "정답근거"):
            g = [j for j in jobs if j["ds"] == dn and j["method"] == lab]
            print(f"  {dn} {lab}: 문맥 {np.mean([j['tok'] for j in g]):.0f}토큰, F1 {100 * np.mean([j['f1'] for j in g]):.1f}, 판정 {100 * np.mean([j['judge'] for j in g]):.0f}")


if __name__ == "__main__":
    main()
