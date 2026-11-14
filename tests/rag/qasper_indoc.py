"""Qasper 문서 안 검색 채점(tests 전용, 2026-11-13). Qasper 질문은 논문 하나를 전제("they", "the dataset")하므로
관행대로(HiChunk 등) 정답 논문의 청크만 질문 유사도로 순위를 매긴다. 저장된 청크·벡터(data/chunks, data/index)만 쓴다(GPU 불필요).
지표: 근거 지표(순위 M.KEYS 중 근거, 예산 rag.budget) — 문서 지표는 항상 1이라 뺌.
λ 고르기: 본 실험과 같은 규칙(개발 질문, ① struct보다 0.02 넘게 낮은 지표 있으면 제외 ② 안 지는 지표 최다 ③ 근거 MRR)을 근거 지표 11개로.

  source env.sh && PYTHONPATH=src .venv311/bin/python -W ignore tests/rag/qasper_indoc.py
결과 tests/rag/out/qasper_indoc.json
"""
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rag import budget as B, chunks as C, index as I, metrics as M  # noqa: E402
from rag.datasets import load  # noqa: E402

KEYS = ["evrec_top5", "evrec_1024", "evrec_2048", "evrec_4096", "evfull_1024", "evfull_2048", "evfull_4096", "ev_mrr10", "ev_f1_5", "ev_r5", "ev_p5"]
SEL = KEYS[:9]
BASE = ["fixed_c256_utoken", "recursive_c256_utoken", "semantic", "struct_recursive", "struct"]
LAMS = ["10", "17.7828", "23.7137", "31.6228", "42.1697", "56.2341", "100"]


def run(ds, name, qs, QV, qpos, starts):
    rows, V = I.load_vectors(ds, name)
    by_doc = {}
    for i, r in enumerate(rows):
        by_doc.setdefault(r["doc_id"], []).append(i)
    out = []
    for q in qs:
        ids = np.array(by_doc[q.doc_id])
        s = V[ids].astype(np.float32) @ QV[qpos[q.qid]].astype(np.float32)
        order = ids[np.lexsort((ids, -s))]
        top = [(rows[i]["doc_id"], C.row_spans(rows[i])) for i in order]
        x = M.score_question(q, top, starts)
        out.append({"qid": q.qid, "split": q.split, **{k: x[k] for k in ("ev_mrr10", "ev_f1_5", "ev_r5", "ev_p5")}, **B.score(q, top, starts)})
    tok = [r["n_tokens"] for r in rows]
    return {sp: {k: st.mean(x[k] for x in out if sp == "all" or x["split"] == sp) for k in KEYS} for sp in ("all", "tune", "eval")} | {"mean_tok": st.mean(tok)}


def main():
    ds = load("qasper"); qs = ds.questions(None)
    starts = M.token_starts(ds, log=print)
    qpos, QV = I.question_vectors(ds, None)
    res = {n: run(ds, n, qs, QV, qpos, starts) for n in BASE + [f"tw_l{l}" for l in LAMS]}
    b = res["struct"]["tune"]
    pts = []
    for l in LAMS:
        d = res[f"tw_l{l}"]["tune"]
        pts.append({"lam": l, "wins": sum(d[k] >= b[k] - 1e-12 for k in SEL), "bigloss": any(d[k] < b[k] - 0.02 for k in SEL), "mrr": d["ev_mrr10"]})
    ok = [p for p in pts if not p["bigloss"]] or pts
    best = max(ok, key=lambda p: (p["wins"], p["mrr"]))
    res["_tune"] = {"points": pts, "best": best["lam"]}
    (ROOT / "tests/rag/out").mkdir(parents=True, exist_ok=True)
    (ROOT / "tests/rag/out/qasper_indoc.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    for p in pts:
        print(p)
    print("λ*", best["lam"])


if __name__ == "__main__":
    main()
