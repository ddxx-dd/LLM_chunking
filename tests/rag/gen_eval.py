"""생성 품질 간이 시험(tests 전용, 2026-11-13): struct 대 우리 청커, 같은 2,048토큰 예산.

질문: 데이터셋마다 평가 질문 N개 무작위(seed 0, 두 청커 같은 질문).
문맥: 검색 순위대로 청크 글을 담아 bge-m3 토큰 2,048에서 멈춤(넘치는 마지막 청크는 글자 비율로 자름).
  docx·vectara = 본 실험 검색 결과(results/main, 코퍼스 전체), qasper = 정답 논문 안 순위(tests/rag/qasper_indoc.py와 같음).
생성: Gemma 4 12B-it QAT(4비트, 탐욕, 최대 96토큰). 판정: Llama-3.1-8B-Instruct(bf16), 정답과 비교해 CORRECT/INCORRECT.
지표: 토큰 F1(SQuAD 정규화), 판정 정확도. 보조: 예산 안 근거 통째 포함(evfull_2048)별 정확도.

  source env.sh && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore tests/rag/gen_eval.py --datasets vectara --n 200
결과 tests/rag/out/gen/<ds>.<chunker>.jsonl (질문마다 바로 저장, 이어 돌리기 가능), 판정은 같은 줄에 judge 필드
"""
import argparse
import collections
import gc
import json
import random
import re
import string
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rag import budget as B, chunks as C, index as I, metrics as M  # noqa: E402
from rag.datasets import load  # noqa: E402

OUT = ROOT / "tests/rag/out/gen"
BUDGET = 2048
JUDGE = "meta-llama/Llama-3.1-8B-Instruct"

GEN_PROMPT = """Answer the question using only the context below. Answer concisely in one sentence (or a short phrase if that suffices). For yes/no questions, start with "Yes" or "No". If the context does not contain the answer, reply "Unknown".

Context:
{ctx}

Question: {q}
Answer:"""

JUDGE_PROMPT = """You are grading an answer to a question. Compare the predicted answer only with the gold answer; do not use outside knowledge.
The predicted answer is CORRECT if it conveys the same key information as the gold answer (it may be shorter or worded differently, but must not contradict it or miss the main point). Otherwise it is INCORRECT.

Question: {q}
Gold answer: {gold}
Predicted answer: {pred}

Rules: an answer saying the information is unknown or not given is INCORRECT. For yes/no questions the predicted answer must state the same yes/no as the gold answer. Numbers must match.

Examples:
Question: What dataset do they use? Gold answer: SQuAD and TriviaQA Predicted answer: They use SQuAD. -> INCORRECT
Question: What dataset do they use? Gold answer: SQuAD Predicted answer: The authors evaluate on the SQuAD benchmark. -> CORRECT
Question: How many layers? Gold answer: 12 Predicted answer: Unknown -> INCORRECT
Question: Is it trained jointly? Gold answer: Yes Predicted answer: The model shares an encoder across tasks. -> INCORRECT

Reply with exactly one word: CORRECT or INCORRECT."""


def norm(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred, gold):
    p, g = norm(pred).split(), norm(gold).split()
    common = collections.Counter(p) & collections.Counter(g)
    ns = sum(common.values())
    if ns == 0:
        return 0.0
    pr, rc = ns / len(p), ns / len(g)
    return 2 * pr * rc / (pr + rc)


def ranked(ds, name, qs, starts):
    """질문마다 [(chunk row)] 순위 + evfull_2048."""
    rows, V = I.load_vectors(ds, name)
    by_id = {r["chunk_id"]: r for r in rows}
    out = {}
    if ds.name == "qasper":
        qpos, QV = I.question_vectors(ds, None)
        by_doc = {}
        for i, r in enumerate(rows):
            by_doc.setdefault(r["doc_id"], []).append(i)
        for q in qs:
            ids = np.array(by_doc[q.doc_id])
            s = V[ids].astype(np.float32) @ QV[qpos[q.qid]].astype(np.float32)
            out[q.qid] = [rows[i] for i in ids[np.lexsort((ids, -s))]]
    else:
        hits = {x["qid"]: x["hits"] for x in map(json.loads, open(ROOT / "results/main" / ds.name / f"{name}.hits.jsonl"))}
        for q in qs:
            out[q.qid] = [by_id[c] for c, _ in hits[q.qid]]
    ev = {q.qid: B.score(q, [(r["doc_id"], C.row_spans(r)) for r in out[q.qid]], starts)["evfull_2048"] for q in qs}
    return out, ev


def context(rows):
    parts, used = [], 0
    for r in rows:
        if used >= BUDGET:
            break
        t, n = r["text"], r["n_tokens"]
        if used + n > BUDGET:
            t = t[: int(len(t) * (BUDGET - used) / max(n, 1))]
            n = BUDGET - used
        parts.append(t); used += n
    return "\n\n---\n\n".join(parts)


def load_judge():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(JUDGE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(JUDGE, device_map={"": 0}, dtype=torch.bfloat16)
    return tok, m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)  # noqa: E731
    from common.models import generate_batch, load_llm
    OUT.mkdir(parents=True, exist_ok=True)
    bud = json.loads((ROOT / "results/main/summary_budget.json").read_text())
    jobs = []
    for dn in a.datasets.split(","):
        ds = load(dn)
        qs = sorted(ds.questions("eval"), key=lambda q: q.qid)
        random.Random(0).shuffle(qs); qs = qs[: a.n]
        starts = M.token_starts(ds, log=log)
        if dn == "qasper":
            tw = "tw_l" + json.loads((ROOT / "tests/rag/out/qasper_indoc.json").read_text())["_tune"]["best"]
        else:
            tw = next(r["name"] for r in bud if r["dataset"] == dn and r["name"].startswith("tw_"))
        for name, lab in (("struct", "struct"), (tw, "ours")):
            rk, ev = ranked(ds, name, qs, starts)
            jobs.append((dn, lab, name, qs, rk, ev))
    # 1) 생성
    llm = load_llm()
    for dn, lab, name, qs, rk, ev in jobs:
        p = OUT / f"{dn}.{lab}.jsonl"
        done = {json.loads(l)["qid"] for l in open(p)} if p.exists() else set()
        todo = [q for q in qs if q.qid not in done]
        t0 = time.time()
        for i in range(0, len(todo), a.batch):
            bq = todo[i:i + a.batch]
            outs = generate_batch(llm, [GEN_PROMPT.format(ctx=context(rk[q.qid]), q=q.question) for q in bq], max_new_tokens=96)
            with open(p, "a") as f:
                for q, o in zip(bq, outs):
                    f.write(json.dumps({"qid": q.qid, "chunker": name, "question": q.question, "gold": q.answer, "pred": o,
                                        "f1": f1(o, q.answer), "evfull_2048": ev[q.qid]}, ensure_ascii=False) + "\n")
        log(f"생성 끝 {dn}/{lab}: {len(todo)}개 {time.time() - t0:.0f}s")
    del llm; gc.collect()
    import torch
    torch.cuda.empty_cache()
    # 2) 판정
    judge = load_judge()
    for dn, lab, *_ in jobs:
        p = OUT / f"{dn}.{lab}.jsonl"
        rs = [json.loads(l) for l in open(p)]
        todo = [r for r in rs if "judge" not in r]
        for i in range(0, len(todo), 16):
            br = todo[i:i + 16]
            outs = generate_batch(judge, [JUDGE_PROMPT.format(q=r["question"], gold=r["gold"], pred=r["pred"]) for r in br], max_new_tokens=4)
            for r, o in zip(br, outs):
                refuse = bool(re.match(r"\W*unknown\b", r["pred"], re.I))      # 모른다는 답은 판정 없이 틀림
                r["judge"] = 0.0 if refuse else (1.0 if o.strip().upper().startswith("CORRECT") else 0.0)
                r["judge_raw"] = o
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs))
        log(f"판정 끝 {dn}/{lab}: 정확도 {np.mean([r['judge'] for r in rs]):.3f}, F1 {np.mean([r['f1'] for r in rs]):.3f}")


if __name__ == "__main__":
    main()
