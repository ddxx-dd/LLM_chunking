"""보조 지표(2026-11-09): 저장된 검색 결과(상위 100)만으로 다시 채점. 검색은 다시 하지 않는다.

  PYTHONPATH=src .venv311/bin/python tests/rag/extra_metrics.py
근거 Recall@B토큰   순위대로 청크를 담아 토큰 B개까지(넘는 청크는 앞부분만 잘라 넣음) 넣었을 때 근거 토큰 중 담긴 비율(Dense X Retrieval 2024의 같은 예산 비교)
근거 포함@B         같은 예산 안에 근거 묶음 하나가 통째로 들어가면 1
DCG@20, Recall@k    LumberChunker(Duarte et al. 2024) 방식: 관련 청크 = 근거 묶음 하나를 통째로 담은 청크(근거 MRR과 같은 규칙),
                    DCG@20 = Σ_{i≤20} rel_i / log2(i+1), Recall@k = 상위 k 안에 관련 청크가 있는 질문 비율
문서 Hit@1, 문서 실패@10·@100  1위 청크가 정답 문서인가 / 상위 10·100 안에 정답 문서 청크가 하나도 없는가
"""
import bisect
import json
import math
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rag import chunks as C  # noqa: E402
from rag import metrics as M  # noqa: E402
from rag.datasets import load  # noqa: E402

BUDGETS = (512, 1024, 2048)


def score(q, top, starts):
    """top: 순위대로 (doc_id, start, end) 또는 (doc_id, [구간…])(여러 구간 청크: 복사본 먼저, 본문 구간 마지막 — chunks.row_spans 순서)."""
    top = [M.as_spans(x) for x in top]
    groups = [[q.evidence[i] for i in g] for g in q.groups]
    ev = M.merge(q.evidence)
    s_doc = starts[q.doc_id]
    ev_tok = M.count(s_doc, ev)
    out = {}
    rel = [d == q.doc_id and any(M.contains(sp, g) for g in groups) for d, sp in top]
    out["dcg20"] = sum(1 / math.log2(i + 2) for i, r in enumerate(rel[:20]) if r)
    for k in (1, 5, 20):
        out[f"rec{k}"] = float(any(rel[:k]))
    doc = [d == q.doc_id for d, _ in top]
    out["doc_hit1"] = float(doc[0])
    out["doc_fail10"] = float(not any(doc[:10]))
    out["doc_fail100"] = float(not any(doc))
    for B in BUDGETS:
        used, got, full = 0, [], False
        for d, sp in top:
            if used >= B:
                break
            st_ = starts[d]
            put = []
            for s, e in sp:                                   # 청크의 구간을 차례로 담고, 예산을 넘으면 그 구간 앞부분만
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
                got += put
                if any(M.contains(put, g) for g in groups):
                    full = True
        out[f"evrec_{B}"] = M.count(s_doc, M.intersect(ev, M.merge(got))) / ev_tok if got else 0.0
        out[f"evfull_{B}"] = float(full)
    return out


def main():
    summ = json.loads((ROOT / "results/retrieval/summary_all.json").read_text(encoding="utf-8"))
    res = []
    for ds_name in ("vectara", "docx_corpus", "gutenqa", "allganize"):
        ds = load(ds_name)
        starts = M.token_starts(ds, log=lambda *_: None)
        qs = {q.qid: q for q in ds.questions(None)}
        for r in [x for x in summ if x["dataset"] == ds_name]:
            name = r["name"]
            rows = {}
            for l in open(ROOT / "data/chunks" / ds_name / f"{name}.jsonl", encoding="utf-8"):
                c = json.loads(l)
                rows[c["chunk_id"]] = (c["doc_id"], C.row_spans(c))
            sc = []
            for l in open(ROOT / "results/retrieval" / ds_name / f"{name}.hits.jsonl", encoding="utf-8"):
                h = json.loads(l)
                sc.append({"qid": h["qid"], **score(qs[h["qid"]], [rows[i] for i, _ in h["hits"]], starts)})
            avg = {k: st.mean(x[k] for x in sc) for k in sc[0] if k != "qid"}
            res.append({"dataset": ds_name, "target": r["target"], "chunker": r["chunker"], "name": name, **avg})
            (ROOT / "tests/rag/out/extra_scores").mkdir(parents=True, exist_ok=True)
            (ROOT / "tests/rag/out/extra_scores" / f"{ds_name}__{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in sc), encoding="utf-8")
            print(ds_name, r["target"], r["chunker"], {k: round(v, 3) for k, v in avg.items()}, flush=True)
    (ROOT / "tests/rag/out/extra_metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
