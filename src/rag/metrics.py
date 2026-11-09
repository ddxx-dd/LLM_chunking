"""검색 채점: 질문마다 점수 → 데이터셋 × 설정 평균. 신뢰구간(부트스트랩)은 보류(2026-10-29), 질문별 점수를 저장해 나중에 다시 검색 없이 계산할 수 있게 한다.

  from rag import metrics as M
  starts = M.token_starts(ds)                                   # 문서별 bge-m3 토큰 시작 글자(캐시)
  scores = M.score(ds, rows, hits, starts, split="eval")         # [{qid, doc_hit5, doc_mrr10, ev_f1_5, ev_mrr10, ev_r5, ev_p5, …}]
  M.save_scores(ds, name, scores); M.update_summary(ds, name, scores, split="eval")

지표(2026-10-29 확정, AGENTS.md)
  문서 Hit@5   상위 5개 안에 정답 문서의 청크가 있으면 1                                  (표준 IR, Qu et al.처럼 청크 → 출처 문서)
  문서 MRR@10  1 / 정답 문서 청크가 처음 나온 순위, 10위 밖이면 0
  근거 F1@5    토큰 단위(Chroma 방식, bge-m3 토큰): P = 상위 5 청크 토큰 중 근거 토큰, R = 근거 토큰 중 상위 5 청크에 든 것  (Qu et al.의 F1@5)
               상위 5개는 합집합(겹친 글은 한 번), 근거끼리 겹친 곳도 한 번, 다른 문서 청크는 근거 0(P 분모에만)
  근거 MRR@10  1 / 근거 묶음 하나를 통째로 담은 청크가 처음 나온 순위(LumberChunker 포함 규칙, 표는 [머리 행, 행]이 한 청크에)
  ev_r5·ev_p5는 확인용으로 함께 저장
토큰 세기: 토큰 하나의 위치 = 그 토큰 글자 범위의 첫 공백 아닌 글자. 구간 안 토큰 수 = 위치가 구간 안인 토큰 수
  → 낱말 중간에서 잘린 토큰도 한 청크에만 세진다. 근거·청크 위치는 모두 원문 글자 위치(rag.datasets, rag.chunks).
검사(어긋나면 MetricError): 채점할 질문이 검색 결과에 모두 있나, 점수 0~1, 문서 Hit@5 = 0이면 근거 F1@5 = 0,
  근거 순위 ≥ 문서 순위(근거 청크는 정답 문서 청크), 근거 토큰이 0개인 질문 없음.
"""
import bisect
import json
import statistics as st
from datetime import datetime
from pathlib import Path

import numpy as np

from common.config import INDEX_DIR, RESULTS_DIR
from rag import chunks as C

KEYS = ("doc_hit5", "doc_mrr10", "ev_f1_5", "ev_mrr10", "ev_r5", "ev_p5")
RESULTS = RESULTS_DIR / "retrieval"


class MetricError(ValueError):
    """채점 검사 실패."""


# ---------- 토큰 위치 ----------

def _bge_offsets():
    from common.models import get_tokenizer
    tok = get_tokenizer()
    tok.model_max_length = 10 ** 9                       # 세기만 한다(자르지 않음)
    return lambda text: tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]


def doc_token_starts(text, offsets):
    """토큰 글자 범위 목록 → 토큰 위치(첫 공백 아닌 글자) 정렬 배열. 공백뿐인 범위는 뺀다."""
    out = []
    for a, b in offsets:
        while a < b and text[a].isspace():
            a += 1
        if a < b:
            out.append(a)
    return np.asarray(sorted(out), dtype=np.int64)


def token_starts(ds, offsets_fn=None, root=INDEX_DIR, log=print):
    """문서별 토큰 위치 {doc_id: 정렬 배열}. 코퍼스 해시가 같으면 저장본(data/index/<데이터셋>/_token_starts.*)을 쓴다."""
    h = C.corpus_hash(ds.docs)
    base = Path(root) / ds.name
    npy, meta = base / "_token_starts.npy", base / "_token_starts.json"
    if offsets_fn is None and npy.exists() and meta.exists():
        m = json.loads(meta.read_text(encoding="utf-8"))
        if m["corpus_hash"] == h:
            allv = np.load(npy)
            return {d: allv[a:b] for d, (a, b) in m["ranges"].items()}
    fn = offsets_fn or _bge_offsets()
    out = {d: doc_token_starts(t, fn(t)) for d, t in sorted(ds.docs.items())}
    if offsets_fn is None:                               # 진짜 토크나이저 결과만 저장
        base.mkdir(parents=True, exist_ok=True)
        ranges, pos = {}, 0
        for d, v in out.items():
            ranges[d] = (pos, pos + len(v))
            pos += len(v)
        np.save(npy, np.concatenate(list(out.values())) if out else np.zeros(0, np.int64))
        meta.write_text(json.dumps({"corpus_hash": h, "tokens": pos, "ranges": ranges, "created": datetime.now().isoformat(timespec="seconds")},
                                   ensure_ascii=False), encoding="utf-8")
        log(f"[{ds.name}] 토큰 위치표 {pos:,}개")
    return out


# ---------- 구간 셈 ----------

def merge(spans):
    """구간 [(s, e)] → 겹치거나 붙은 것을 합친 정렬 목록."""
    out = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [tuple(x) for x in out]


def intersect(a, b):
    """합친 구간 목록 두 개의 교집합."""
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if s < e:
            out.append((s, e))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def count(starts, spans):
    """합친 구간 목록 안의 토큰 수."""
    return sum(bisect.bisect_left(starts, e) - bisect.bisect_left(starts, s) for s, e in spans)


# ---------- 채점 ----------

def as_spans(item):
    """(doc_id, start, end) 또는 (doc_id, [구간…]) → (doc_id, [구간…])."""
    if len(item) == 3:
        return item[0], [(item[1], item[2])]
    return item[0], [tuple(x) for x in item[1]]


def contains(spans, group):
    """근거 묶음의 모든 근거 구간이 청크 구간 중 어느 하나 안에 들어 있으면 True(여러 구간 청크: 복사한 머리 행·캡션도 청크 글에 실제로 있음)."""
    return all(any(s <= a and b <= e for s, e in spans) for a, b in group)


def score_question(q, top, starts):
    """q: rag.datasets.Question, top: 순위대로 [(doc_id, start, end)] 또는 [(doc_id, [구간…])](10개 이상이면 앞 10개만 씀), starts: {doc_id: 토큰 위치}."""
    top = [as_spans(x) for x in top[:10]]
    doc_rank = next((r for r, (d, _) in enumerate(top, 1) if d == q.doc_id), None)
    groups = [[q.evidence[i] for i in g] for g in q.groups]
    ev_rank = next((r for r, (d, sp) in enumerate(top, 1)
                    if d == q.doc_id and any(contains(sp, g) for g in groups)), None)
    ev = merge(q.evidence)
    ev_tok = count(starts[q.doc_id], ev)
    if ev_tok == 0:
        raise MetricError(f"{q.qid}: 근거 토큰이 0개 {ev}")
    by_doc = {}
    for d, sp in top[:5]:
        by_doc.setdefault(d, []).extend(sp)
    got = {d: merge(v) for d, v in by_doc.items()}
    p_den = sum(count(starts[d], v) for d, v in got.items())
    inter = count(starts[q.doc_id], intersect(ev, got.get(q.doc_id, [])))
    r = inter / ev_tok
    p = inter / p_den if p_den else 0.0
    return {"qid": q.qid, "doc_rank": doc_rank, "ev_rank": ev_rank,
            "doc_hit5": float(doc_rank is not None and doc_rank <= 5), "doc_mrr10": 1 / doc_rank if doc_rank else 0.0,
            "ev_f1_5": 2 * p * r / (p + r) if p + r else 0.0, "ev_mrr10": 1 / ev_rank if ev_rank else 0.0,
            "ev_r5": r, "ev_p5": p, "ev_tokens": ev_tok, "top5_tokens": p_den}


def _top_list(hits_q, rows, by_id):
    out = []
    for h in hits_q:
        i = h[0]
        r = rows[by_id[i]] if isinstance(i, str) else rows[i]
        out.append((r["doc_id"], C.row_spans(r)))
    return out


def check_scores(scores):
    for x in scores:
        for k in KEYS:
            if not 0 <= x[k] <= 1:
                raise MetricError(f"{x['qid']}: {k} = {x[k]} (0~1 밖)")
        if x["doc_hit5"] == 0 and x["ev_f1_5"] > 0:
            raise MetricError(f"{x['qid']}: 정답 문서가 상위 5에 없는데 근거 F1 > 0")
        if x["ev_rank"] is not None and (x["doc_rank"] is None or x["ev_rank"] < x["doc_rank"]):
            raise MetricError(f"{x['qid']}: 근거 순위 {x['ev_rank']}가 문서 순위 {x['doc_rank']}보다 앞")


def score(ds, rows, hits, starts, split="eval"):
    """한 설정의 질문 채점. rows = load_chunks 결과, hits = {qid: [(줄 번호 또는 chunk_id, 점수)]}(index.search / load_hits)."""
    qs = ds.questions(split)
    missing = [q.qid for q in qs if q.qid not in hits]
    if missing:
        raise MetricError(f"{ds.name}: 검색 결과에 없는 질문 {len(missing)}개(예: {missing[:3]})")
    by_id = {r["chunk_id"]: i for i, r in enumerate(rows)}
    out = [score_question(q, _top_list(hits[q.qid], rows, by_id), starts) for q in qs]
    check_scores(out)
    return out


def summarize(scores):
    return {"questions": len(scores), **{k: round(st.mean(x[k] for x in scores), 4) for k in KEYS}} if scores else {"questions": 0}


# ---------- 저장 ----------

def save_scores(ds, name, scores, split="eval", root=RESULTS):
    p = Path(root) / ds.name / f"{name}.{split}.scores.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in scores), encoding="utf-8")
    return p


def update_summary(ds, name, scores, split="eval", root=RESULTS, chunks_root=C.CHUNKS_DIR, extra=None):
    """results/retrieval/summary_<split>.json에 (데이터셋, 설정) 한 줄을 넣거나 바꾼다(git 추적 대상)."""
    from common.filelock import locked
    p = Path(root) / f"summary_{split}.json"
    m = C.meta(ds.name, name, chunks_root)
    row = {"dataset": ds.name, "name": name, "chunker": m["chunker"], "params": m["params"],
           "chunk_tokens_mean": m["summary"]["tokens_mean"], "chunks": m["summary"]["chunks"], **summarize(scores),
           **(extra or {}), "corpus_hash": m["corpus_hash"], "updated": datetime.now().isoformat(timespec="seconds")}
    p.parent.mkdir(parents=True, exist_ok=True)
    with locked(p):                                   # 데이터셋 여러 개를 동시에 돌려도 서로의 줄을 지우지 않게
        data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
        data = [r for r in data if (r["dataset"], r["name"]) != (ds.name, name)] + [row]
        data.sort(key=lambda r: (r["dataset"], r["name"]))
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(p)
    return p
