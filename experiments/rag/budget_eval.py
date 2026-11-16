"""토큰 예산 평가(2026-11-11): 검색 순위대로 청크를 담아 토큰 B개까지 넣었을 때 근거가 얼마나 들어오나(Dense X Retrieval, EMNLP 2024의
같은 예산 비교; HiChunk 4,096토큰). 검색은 다시 하지 않고 저장된 hits(상위 100)와 청크 파일만 쓴다.

  PYTHONPATH=src .venv311/bin/python experiments/rag/budget_eval.py --baselines      # 기준선 전체 + 구조 Ward(α 0.75) → out/budget/
  (다른 스크립트에서) evaluate(ds, starts, qs, chunks_path, hits_path) → 질문별 점수

지표(B = 1,024 / 2,048 / 4,096): evrec_B 근거 토큰 중 예산 안에 담긴 비율, evfull_B 근거 묶음 하나가 통째로 들어가면 1,
docB 정답 문서 청크가 예산 안에 있으면 1. 예산은 원문 토큰 위치로 센다(복사한 머리 행·캡션 포함, 머리말 제외).
고르기(2026-11-11 사용자 결정): 개발 질문 [evrec_top5, evrec_2048, evrec_4096] 평균이 가장 높은 설정 → 평가 질문 값 보고.
evrec_top5 = 상위 5개 청크에 담긴 근거 토큰 비율(크기 무관, 검색 결과의 ev_r5와 같은 정의).
"""
import argparse
import bisect
import glob
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rag import chunks as C  # noqa: E402
from rag import metrics as M  # noqa: E402
from rag.datasets import load  # noqa: E402

BUDGETS = (1024, 2048, 4096)
OUT = ROOT / "experiments/rag/out/budget"


def score(q, top, starts):
    groups = [[q.evidence[i] for i in g] for g in q.groups]
    ev = M.merge(q.evidence)
    ev_tok = M.count(starts[q.doc_id], ev)
    out = {}
    got5 = [sp for d, spl in top[:5] if d == q.doc_id for sp in spl]            # 상위 5개 청크(크기 무관, Qu 외·LumberChunker·Chroma 관행)
    out["evrec_top5"] = M.count(starts[q.doc_id], M.intersect(ev, M.merge(got5))) / ev_tok if got5 and ev_tok else 0.0
    for B in BUDGETS:
        used, got, full, doc = 0, [], False, False
        for d, sp in top:
            if used >= B:
                break
            st_ = starts[d]
            put = []
            for s, e in sp:
                if used >= B:
                    break
                i0, i1 = bisect.bisect_left(st_, s), bisect.bisect_left(st_, e)
                n = i1 - i0
                if used + n > B:
                    e = st_[i0 + (B - used)] if i0 + (B - used) < len(st_) else e
                    n = B - used
                used += n
                put.append((s, e))
            if d == q.doc_id:
                doc = True
                got += put
                if any(M.contains(put, g) for g in groups):
                    full = True
        out[f"evrec_{B}"] = M.count(starts[q.doc_id], M.intersect(ev, M.merge(got))) / ev_tok if got and ev_tok else 0.0
        out[f"evfull_{B}"] = float(full)
        out[f"doc_{B}"] = float(doc)
    return out


def evaluate(ds, starts, qs, chunks_path, hits_path):
    rows = {}
    for l in open(chunks_path, encoding="utf-8"):
        c = json.loads(l)
        rows[c["chunk_id"]] = (c["doc_id"], C.row_spans(c))
    out = []
    for l in open(hits_path, encoding="utf-8"):
        h = json.loads(l)
        q = qs.get(h["qid"])
        if q is None:
            continue
        out.append({"qid": q.qid, "split": q.split, **score(q, [rows[i] for i, _ in h["hits"]], starts)})
    return out


def mean_by(sc, split):
    xs = [x for x in sc if x["split"] == split]
    return {k: st.mean(x[k] for x in xs) for k in xs[0] if k not in ("qid", "split")} | {"n": len(xs)}


def configs(ds_name):
    """(chunker, target, chunks_path, hits_path, mean): 크기 기록의 설정 + 구조 Ward(α 0.75, θ 2배)."""
    sizes = [r for r in json.loads((ROOT / "configs/sizes.json").read_text(encoding="utf-8")) if r["dataset"] == ds_name]
    for r in sizes:
        yield r["chunker"], r["target"], ROOT / "data/chunks" / ds_name / f"{r['name']}.jsonl", \
            ROOT / "results/retrieval" / ds_name / f"{r['name']}.hits.jsonl", r["mean"]
    ws = ROOT / "experiments/chunking/out/ws"
    for s in map(json.loads, open(ws / "summary.jsonl", encoding="utf-8")):
        if s["dataset"] == ds_name and s["alpha"] == 0.75 and not s.get("table_iso") and "cap" not in s:
            name = f"wardS_a0.75_t{s['theta']}_l{s['lam']}"
            cp, hp = ws / "chunks" / ds_name / f"{name}.jsonl", ws / "results" / ds_name / f"{name}.hits.jsonl"
            if cp.exists() and hp.exists():
                yield "struct_ward", s["theta"] // 2, cp, hp, s["mean"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--datasets", default="vectara,docx_corpus,allganize,gutenqa")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res = []
    for ds_name in a.datasets.split(","):
        ds = load(ds_name)
        starts = M.token_starts(ds, log=lambda *_: None)
        qs = {q.qid: q for q in ds.questions(None)}
        for chunker, target, cp, hp, mean in configs(ds_name):
            if not (cp.exists() and hp.exists()):
                print("없음", ds_name, chunker, target, flush=True)
                continue
            sc = evaluate(ds, starts, qs, cp, hp)
            rec = {"dataset": ds_name, "chunker": chunker, "target": target, "mean": mean,
                   "tune": mean_by(sc, "tune"), "eval": mean_by(sc, "eval")}
            res.append(rec)
            print(ds_name, chunker, target, "개발 evrec2048 %.3f | 평가 evrec2048 %.3f" % (rec["tune"]["evrec_2048"], rec["eval"]["evrec_2048"]), flush=True)
    (OUT / "baselines.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
