"""생성 평가 전체 실험(tests 전용, 2026-11-14). 단계마다 결과 파일을 질문 단위로 이어 쓰므로 끊겨도 같은 명령으로 이어 돌린다.

비교: fixed·recursive·semantic·struct(5번이 돌려준 칸 평균 크기에 맞춘 청크, experiments/rag/out/climb/match_<ds>.json),
      우리 정적(본 실험 tree_ward 청크, 올라가기 없음), 5번 최종안(A3-B3: 같은 잎 + Ward 트리 + 올라가기, δ·ε = tune_<ds>_ours.json),
      정답 근거(상한, 근거 글만).
문맥 설정: budget = 검색 순위대로 bge-m3 토큰 2,048까지(마지막 칸은 토큰 수에 정확히 맞춰 자름) — 검색 채점과 같은 목록(climb_exp.climb, B = 2,048)
           top5   = 같은 목록(2,048 목록 + 남은 잎)의 앞 5개 칸 전체(8,192토큰 넘으면 뒤를 자름, 자른 수 기록)
생성: Gemma 4 12B-it QAT(4비트, 탐욕, 최대 96토큰). Qasper = LongBench 공식 지시문, docx·vectara = 한두 문장.
판정: Qwen2.5-32B-Instruct(4비트; Judge's Verdict arXiv 2510.09738에서 사람 수준). '모름'류 답은 판정 없이 틀림.
지표: 답 F1(SQuAD 정규화, Qasper는 주석자 정답 중 최댓값 = 공식), 판정 정확도. 평가 질문 전체.
메모리: 카드당 22GB 상한(set_per_process_memory_fraction), 길이순 정렬 + 토큰 수 기준 배치, OOM이면 배치를 반으로 나눠 다시.

  ctx    --dataset D            문맥 만들기(CPU)
  gen    --setting S --worker i --workers n     생성(작업을 worker 수로 나눠 맡음)
  judge  --setting S --worker i --workers n     판정
  report                        표·부트스트랩
결과: experiments/rag/out/gen/{ctx,gen,judge}/<ds>.<method>.<setting>.jsonl, report.md, params.json
"""
import argparse
import collections
import json
import pickle
import re
import string
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(HERE))
import climb_exp as CE  # noqa: E402
import hier_chunk as HC  # noqa: E402
from rag import chunks as C, index as I, metrics as M  # noqa: E402
from rag.datasets import load  # noqa: E402

OUT = HERE / "out" / "gen"
DATASETS = ("docx_corpus", "vectara", "qasper")
METHODS = ("fixed", "recursive", "semantic", "struct", "ours_static", "ours_climb")
LABEL = {"fixed": "fixed", "recursive": "recursive", "semantic": "semantic", "struct": "struct", "ours_static": "우리 정적",
         "ours_climb": "5번 최종안", "oracle": "정답 근거(상한)"}
BUDGET, TOP5_CAP, MAX_NEW = 2048, 8192, 96
GEN_TOK_CAP, GEN_MAX_BS = 20000, 12            # 배치 안 (문항 수 × 가장 긴 프롬프트 토큰) 상한
JUDGE_TOK_CAP, JUDGE_MAX_BS = 3000, 6
JUDGE = "Qwen/Qwen2.5-32B-Instruct"
MEM_FRACTION = 22.0 / 23.57
log = CE.log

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


def path(kind, ds, method, setting):
    p = OUT / kind / f"{ds}.{method}.{setting}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def read_jsonl(p):
    out = []
    if p.exists():
        for l in open(p, encoding="utf-8"):
            l = l.strip()
            if l:
                try:
                    out.append(json.loads(l))
                except json.JSONDecodeError:          # 끊기며 반쯤 쓰인 마지막 줄
                    pass
    return out


def jobs_of(setting):
    js = [(d, m) for d in DATASETS for m in METHODS]
    if setting == "budget":
        js += [(d, "oracle") for d in DATASETS]
    return js


# ---------- 정답 ----------

def qasper_golds():
    import pandas as pd
    out = {}
    for sp in ("validation", "test"):
        df = pd.read_parquet(ROOT / "data/raw_bench/qasper/qasper" / sp / "0000.parquet")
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


def golds_of(ds):
    qg = qasper_golds() if ds.name == "qasper" else {}
    return {q.qid: (qg.get(q.qid) or [q.answer]) for q in ds.questions("eval")}


def norm(s):
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def f1(pred, gold):
    p, g = norm(pred).split(), norm(gold).split()
    c = sum((collections.Counter(p) & collections.Counter(g)).values())
    return 2 * c / (len(p) + len(g)) if c else 0.0


# ---------- 문맥 ----------

def cut_to(text, limit, count):
    """text를 bge-m3 토큰 limit 이하로 가장 길게(글자 길이 이분 탐색)."""
    if limit <= 0:
        return "", 0
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count([text[:mid]])[0] <= limit:
            lo = mid
        else:
            hi = mid - 1
    t = text[:lo]
    return t, (count([t])[0] if t else 0)


def unit_text(m, ds, v):
    d = m.rows[m.nodes[v]["lo"]]["doc_id"]
    return "\n".join(ds.docs[d][s:e] for s, e in m.span(v))


def cmd_ctx(ds):
    from common.models import make_token_counter
    count = make_token_counter()
    qs, qpos, QV, starts = CE.setup(ds)
    ev = [q for q in qs if q.split == "eval"]
    match = json.loads((CE.OUT / f"match_{ds.name}.json").read_text())
    t5 = json.loads((CE.OUT / f"tune_{ds.name}_ours.json").read_text())
    tr5 = pickle.loads((CE.OUT / "trees" / f"{ds.name}_ours.pkl").read_bytes())
    plan = {"fixed": (match["fixed"]["name"], CE.CH_ROOT, CE.IX_ROOT, None, None, None),
            "recursive": (match["recursive"]["name"], CE.CH_ROOT, CE.IX_ROOT, None, None, None),
            "semantic": (match["semantic"]["name"], CE.CH_ROOT, CE.IX_ROOT, None, None, None),
            "struct": (match["struct"]["name"], CE.CH_ROOT, CE.IX_ROOT, None, None, None),
            "ours_static": (t5["leaf_name"], C.CHUNKS_DIR, I.INDEX_DIR, tr5, None, None),
            "ours_climb": (t5["leaf_name"], C.CHUNKS_DIR, I.INDEX_DIR, tr5, t5["best"]["delta"], t5["best"]["eps"])}
    params = json.loads((OUT / "params.json").read_text()) if (OUT / "params.json").exists() else {}
    params[ds.name] = {"n_eval": len(ev), "size_target": match["struct"]["target"],
                       **{k: {"chunks": v[0], "params": (match[k]["params"] if k in match else C.meta(ds.name, v[0], v[1])["params"]),
                              "chunk_mean": (match[k]["mean"] if k in match else C.meta(ds.name, v[0], v[1])["summary"]["tokens_mean"]),
                              "delta": v[4], "eps": v[5]} for k, v in plan.items()}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "params.json").write_text(json.dumps(params, ensure_ascii=False, indent=1))
    for method, (name, cr, ir, tree, dl, ep) in plan.items():
        pb, pt = path("ctx", ds.name, method, "budget"), path("ctx", ds.name, method, "top5")
        if len(read_jsonl(pb)) == len(ev) and len(read_jsonl(pt)) == len(ev):
            log(f"{ds.name}/{method} 문맥 있음, 건너뜀"); continue
        m = CE.Method(ds, name, cr, ir, tree)
        orders = m.orders(ds, ev, qpos, QV)
        rb, rt, ncut = [], [], 0
        for q in ev:
            items, covered = CE.climb(m, orders[q.qid], QV[qpos[q.qid]].astype(np.float32), dl, ep, BUDGET)
            full = items + [x for x in orders[q.qid] if x not in covered][: max(0, 10 - len(items))]
            # budget: 검색 채점과 같은 셈(칸 토큰 = 청크 n_tokens 합), 마지막 칸만 남은 토큰에 맞춰 자름
            parts, used = [], 0
            for v in items:
                if used >= BUDGET:
                    break
                t, n = unit_text(m, ds, v), m.nodes[v]["tok"]
                if used + n > BUDGET:
                    t, n = cut_to(t, BUDGET - used, count)
                if t:
                    parts.append(t); used += n
            top = [(m.rows[m.nodes[v]["lo"]]["doc_id"], m.span(v)) for v in items]
            sc = HC.budget_score(q, top, starts)
            rb.append({"qid": q.qid, "ctx": "\n\n".join(parts), "tok": used, "units": len(parts),
                       "evrec": sc["evrec_2048"], "evfull": sc["evfull_2048"], "climbed": sum(v >= m.n for v in items)})
            # top5: 앞 5개 칸 전체
            parts, used, cut = [], 0, False
            for v in full[:5]:
                t, n = unit_text(m, ds, v), m.nodes[v]["tok"]
                if used + n > TOP5_CAP:
                    t, n = cut_to(t, TOP5_CAP - used, count); cut = True
                if t:
                    parts.append(t); used += n
            ncut += cut
            top = [(m.rows[m.nodes[v]["lo"]]["doc_id"], m.span(v)) for v in full[:5]]
            rt.append({"qid": q.qid, "ctx": "\n\n".join(parts), "tok": used, "units": len(parts), "evrec": HC.budget_score(q, top, starts)["evrec_top5"],
                       "climbed": sum(v >= m.n for v in full[:5])})
        pb.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rb), encoding="utf-8")
        pt.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rt), encoding="utf-8")
        log(f"{ds.name}/{method}({name}): 예산 문맥 평균 {np.mean([r['tok'] for r in rb]):.0f}토큰·{np.mean([r['units'] for r in rb]):.1f}칸, "
            f"상위5 평균 {np.mean([r['tok'] for r in rt]):.0f}토큰(상한 {TOP5_CAP}으로 자른 문항 {ncut})")
    po = path("ctx", ds.name, "oracle", "budget")
    if len(read_jsonl(po)) != len(ev):
        rows = []
        for q in ev:
            t = "\n\n".join(" ".join(x.split()) for x in q.texts)
            n = count([t])[0]
            if n > TOP5_CAP:
                t, n = cut_to(t, TOP5_CAP, count)
            rows.append({"qid": q.qid, "ctx": t, "tok": n, "units": len(q.texts), "evrec": 1.0, "evfull": 1.0, "climbed": 0})
        po.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        log(f"{ds.name}/oracle: 평균 {np.mean([r['tok'] for r in rows]):.0f}토큰")


# ---------- 배치 생성(OOM 안전) ----------

def setup_gpu():
    import torch
    torch.cuda.set_per_process_memory_fraction(MEM_FRACTION, 0)


def is_oom(e):
    import torch
    return isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower()


def safe_generate(llm, prompts, max_new):
    """프롬프트 묶음 → 출력. OOM이면 반으로 나눠 다시(하나짜리도 안 되면 프롬프트 앞부분을 3/4로 줄여 다시, 줄인 사실을 표시)."""
    import torch
    from common.models import generate_batch
    try:
        return [(o, False) for o in generate_batch(llm, prompts, max_new_tokens=max_new)]
    except Exception as e:  # noqa: BLE001
        if not is_oom(e):
            raise
        torch.cuda.empty_cache()
        if len(prompts) > 1:
            h = len(prompts) // 2
            return safe_generate(llm, prompts[:h], max_new) + safe_generate(llm, prompts[h:], max_new)
        p = prompts[0]
        if len(p) < 2000:
            raise
        keep = int(len(p) * 0.75)                     # 문맥 가운데를 덜어 냄(지시문 머리와 질문 꼬리는 유지)
        cutp = p[: keep // 2] + "\n…\n" + p[len(p) - keep // 2:]
        return [(safe_generate(llm, [cutp], max_new)[0][0], True)]


def batches(lengths, tok_cap, max_bs):
    """길이 내림차순 번호를 (문항 수 × 가장 긴 길이) ≤ tok_cap 이 되게 묶는다."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    out, cur = [], []
    for i in order:
        if cur and (len(cur) + 1 > max_bs or (len(cur) + 1) * lengths[cur[0]] > tok_cap):
            out.append(cur); cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


def run_batched(llm, tok, prompts, max_new, tok_cap, max_bs, sink, every=200):
    lens = [len(x) for x in tok(prompts, add_special_tokens=False)["input_ids"]]
    done, t0 = 0, time.time()
    for b in batches(lens, tok_cap, max_bs):
        outs = safe_generate(llm, [prompts[i] for i in b], max_new)
        sink(b, outs)
        done += len(b)
        if done // every != (done - len(b)) // every:
            log(f"    {done:,}/{len(prompts):,} ({time.time() - t0:.0f}s)")


def cmd_gen(setting, worker, workers, limit=None):
    from common.models import load_llm
    setup_gpu()
    mine = [j for k, j in enumerate(jobs_of(setting)) if k % workers == worker]
    llm = None
    for dn, method in mine:
        ctx = read_jsonl(path("ctx", dn, method, setting))
        if not ctx:
            raise RuntimeError(f"문맥 없음: {dn}.{method}.{setting} (ctx 먼저)")
        pg = path("gen", dn, method, setting)
        done = {r["qid"] for r in read_jsonl(pg)}
        todo = [r for r in ctx if r["qid"] not in done][:limit]
        if not todo:
            log(f"gen {dn}.{method}.{setting}: 끝나 있음({len(done)})"); continue
        if llm is None:
            llm = load_llm()
        qtext = {q.qid: q.question for q in load(dn).questions("eval")}
        tmpl = P_QASPER if dn == "qasper" else P_DOC
        prompts = [tmpl.format(ctx=r["ctx"], q=qtext[r["qid"]]) for r in todo]
        log(f"gen {dn}.{method}.{setting}: {len(todo):,}문항(이미 {len(done):,})")
        with open(pg, "a", encoding="utf-8") as fh:
            def sink(b, outs):
                for i, (o, cut) in zip(b, outs):
                    fh.write(json.dumps({"qid": todo[i]["qid"], "pred": o, **({"prompt_cut": True} if cut else {})}, ensure_ascii=False) + "\n")
                fh.flush()
            run_batched(llm, llm[0], prompts, MAX_NEW, GEN_TOK_CAP, GEN_MAX_BS, sink)
    log(f"gen {setting} worker {worker} ALLDONE")


def load_judge():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(JUDGE); tok.pad_token = tok.pad_token or tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(JUDGE, device_map={"": 0}, dtype=torch.bfloat16,
                                             quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                                                    bnb_4bit_compute_dtype=torch.bfloat16)).eval()
    return tok, m


def cmd_judge(setting, worker, workers, limit=None):
    setup_gpu()
    mine = [j for k, j in enumerate(jobs_of(setting)) if k % workers == worker]
    judge, gold_cache, q_cache = None, {}, {}
    for dn, method in mine:
        gens = read_jsonl(path("gen", dn, method, setting))
        pj = path("judge", dn, method, setting)
        done = {r["qid"] for r in read_jsonl(pj)}
        todo = [r for r in gens if r["qid"] not in done][:limit]
        if not todo:
            log(f"judge {dn}.{method}.{setting}: 끝나 있음({len(done)})"); continue
        if dn not in gold_cache:
            ds = load(dn); gold_cache[dn] = golds_of(ds); q_cache[dn] = {q.qid: q.question for q in ds.questions("eval")}
        G, Q = gold_cache[dn], q_cache[dn]
        refuse = [bool(re.match(r"\W*(unknown|unanswerable)\b", r["pred"], re.I)) or not r["pred"].strip() for r in todo]
        log(f"judge {dn}.{method}.{setting}: {len(todo):,}문항(거부 답 {sum(refuse):,}개는 판정 없이 틀림)")
        with open(pj, "a", encoding="utf-8") as fh:
            for r, rf in zip(todo, refuse):
                if rf:
                    fh.write(json.dumps({"qid": r["qid"], "judge": 0, "raw": "REFUSE"}, ensure_ascii=False) + "\n")
            fh.flush()
            rest = [r for r, rf in zip(todo, refuse) if not rf]
            if rest:
                if judge is None:
                    judge = load_judge()
                prompts = [P_JUDGE.format(q=Q[r["qid"]], pred=r["pred"],
                                          gold=" || ".join(G[r["qid"]]) + ("  (any one of these is acceptable)" if len(G[r["qid"]]) > 1 else "")) for r in rest]

                def sink(b, outs):
                    for i, (o, _) in zip(b, outs):
                        fh.write(json.dumps({"qid": rest[i]["qid"], "judge": int(o.strip().upper().startswith("CORRECT")), "raw": o.strip()}, ensure_ascii=False) + "\n")
                    fh.flush()
                run_batched(judge, judge[0], prompts, 4, JUDGE_TOK_CAP, JUDGE_MAX_BS, sink, every=500)
    log(f"judge {setting} worker {worker} ALLDONE")


# ---------- 보고 ----------

def cmd_report():
    lines = ["# 생성 평가(평가 질문, 지표 ×100) — 생성 Gemma 4 12B, 판정 Qwen2.5-32B\n"]
    rng = np.random.default_rng(0)
    allres = {}
    for dn in DATASETS:
        ds = load(dn); G = golds_of(ds); nq = len(G)
        for setting in ("budget", "top5"):
            rows = {}
            for method in list(METHODS) + (["oracle"] if setting == "budget" else []):
                gens = {r["qid"]: r for r in read_jsonl(path("gen", dn, method, setting))}
                jud = {r["qid"]: r for r in read_jsonl(path("judge", dn, method, setting))}
                ctx = {r["qid"]: r for r in read_jsonl(path("ctx", dn, method, setting))}
                ids = sorted(set(gens) & set(jud))
                if not ids:
                    continue
                rows[method] = {"n": len(ids), "ids": ids, "f1": {i: max(f1(gens[i]["pred"], g) for g in G[i]) for i in ids},
                                "acc": {i: jud[i]["judge"] for i in ids}, "tok": np.mean([ctx[i]["tok"] for i in ids]),
                                "evfull": {i: ctx[i].get("evfull") for i in ids}}
            if not rows:
                continue
            lines.append(f"\n## {dn} — {'예산 2,048토큰' if setting == 'budget' else '상위 5개 칸'} (평가 질문 {nq})\n")
            lines.append("| 방법 | 문항 | 문맥 토큰 | 답 F1 | 판정 정확도 |\n|---|---|---|---|---|")
            for method, r in rows.items():
                lines.append(f"| {LABEL[method]} | {r['n']} | {r['tok']:.0f} | {100 * np.mean(list(r['f1'].values())):.1f} | {100 * np.mean(list(r['acc'].values())):.1f} |")
            if "ours_climb" in rows:
                for base in ("struct", "ours_static"):
                    if base not in rows:
                        continue
                    ids = sorted(set(rows["ours_climb"]["ids"]) & set(rows[base]["ids"]))
                    idx = rng.integers(0, len(ids), size=(2000, len(ids)))
                    cell = []
                    for k in ("f1", "acc"):
                        d = np.array([rows["ours_climb"][k][i] - rows[base][k][i] for i in ids], dtype=float); bs = d[idx].mean(1)
                        cell.append(f"{100 * d.mean():+.1f} [{100 * np.percentile(bs, 2.5):+.1f}, {100 * np.percentile(bs, 97.5):+.1f}]")
                    lines.append(f"| 5번 − {LABEL[base]} (95% 구간, {len(ids)}문항) | | | {cell[0]} | {cell[1]} |")
            if setting == "budget":
                lines.append("\n근거가 예산 안에 통째로 담긴 문항 / 아닌 문항의 판정 정확도:")
                for method in ("struct", "ours_static", "ours_climb"):
                    if method in rows:
                        r = rows[method]
                        a = [r["acc"][i] for i in r["ids"] if r["evfull"][i] == 1.0]; b = [r["acc"][i] for i in r["ids"] if r["evfull"][i] == 0.0]
                        lines.append(f"- {LABEL[method]}: 담김 {100 * np.mean(a):.1f} ({len(a)}문항) / 안 담김 {100 * np.mean(b) if b else float('nan'):.1f} ({len(b)}문항)")
            allres[f"{dn}.{setting}"] = {m: {"n": r["n"], "f1": float(np.mean(list(r["f1"].values()))), "acc": float(np.mean(list(r["acc"].values()))),
                                             "tok": float(r["tok"])} for m, r in rows.items()}
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "summary_gen.json").write_text(json.dumps(allres, ensure_ascii=False, indent=1))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ctx", "gen", "judge", "report"])
    ap.add_argument("--dataset")
    ap.add_argument("--setting", choices=["budget", "top5"])
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "ctx":
        cmd_ctx(load(a.dataset))
    elif a.cmd == "gen":
        cmd_gen(a.setting, a.worker, a.workers, a.limit)
    elif a.cmd == "judge":
        cmd_judge(a.setting, a.worker, a.workers, a.limit)
    else:
        cmd_report()


if __name__ == "__main__":
    main()
