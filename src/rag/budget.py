"""토큰 예산 채점(2026-11-11 experiments/rag/budget_eval.py에서 이식): 검색 순위대로 청크를 담아 토큰 B개까지 넣었을 때 근거가 얼마나 들어오나
(Dense X Retrieval(EMNLP 2024)의 같은 예산 비교; RAPTOR 2,000, HiChunk 4,096). 저장된 hits(상위 100)와 청크 파일만 쓴다.

  rows = B.evaluate(ds, starts, qs, chunks_path, hits_path)   # 질문별 점수
지표(B = 1,024 / 2,048 / 4,096): evrec_B 근거 토큰 중 예산 안에 담긴 비율, evfull_B 근거 묶음 하나가 통째로 들어가면 1,
doc_B 정답 문서 청크가 예산 안에 있으면 1. evrec_top5 = 상위 5개 청크에 담긴 근거 토큰 비율(크기 무관, ev_r5와 같은 정의).
예산은 원문 토큰 위치로 센다(복사한 머리 행·캡션 포함, 머리말 제외).
"""
import bisect
import json
import statistics as st

from rag import chunks as C
from rag import metrics as M

BUDGETS = (1024, 2048, 4096)


def score(q, top, starts):
    groups = [[q.evidence[i] for i in g] for g in q.groups]
    ev = M.merge(q.evidence)
    ev_tok = M.count(starts[q.doc_id], ev)
    out = {}
    got5 = [sp for d, spl in top[:5] if d == q.doc_id for sp in spl]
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
        if q is not None:
            out.append({"qid": q.qid, "split": q.split, **score(q, [rows[i] for i, _ in h["hits"]], starts)})
    return out


def mean_by(sc, split=None):
    xs = [x for x in sc if split is None or x["split"] == split]
    return {k: st.mean(x[k] for x in xs) for k in xs[0] if k not in ("qid", "split")} | {"n": len(xs)}
