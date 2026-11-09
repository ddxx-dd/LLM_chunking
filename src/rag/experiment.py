"""실험 1 실행 단위: 설정 하나(데이터셋 × 목표 크기 × 청커, configs/sizes.json 한 줄) → 인덱스 → 검색 → 개발·평가 질문 채점 → 저장.

  from rag import experiment as X
  out = X.run_config(ds, rec, encode, starts)          # {"tune": 평균, "eval": 평균}

채점 오류를 막는 장치(어긋나면 RunError로 멈춤)
  - 검색 결과: 질문마다 청크 중복 없음, 점수 내림차순, 개수 = min(100, 청크 수)
  - 채점한 질문 수 = 전체 질문 수, tune + eval = 전체(metrics.score가 빠진 질문을 막고, 여기서 수를 다시 셈)
  - 독립 재계산: 질문 표본(기본 30개, 시드 고정)을 metrics와 전혀 다른 단순 방식(토큰 번호 집합을 직접 만들어 셈, naive_score)으로
    다시 채점해 6개 값이 모두 같은지(1e-9) 대조
  - 청크·벡터·질문 해시는 chunks·index가 확인
"""
import random
import time

from rag import chunks as C
from rag import index as I
from rag import metrics as M

AUDIT_N = 50
SPLITS = ("all", "tune", "eval")     # 실험 1은 질문으로 아무것도 고르지 않아 전체(all)가 본 결과, eval만의 평균은 실험 2와 같은 질문으로 비교할 때(2026-10-29)


class RunError(ValueError):
    """실행 검사 실패."""


def naive_score(q, top, starts):
    """metrics.score_question과 같은 정의를 다른 방식으로: 토큰 번호 집합을 직접 만들어 센다(대조용, 느림)."""
    top = top[:10]
    st = starts

    def toks(d, spans):
        return {i for i, t in enumerate(st[d]) if any(s <= t < e for s, e in spans)}
    top = [M.as_spans(x) for x in top]
    doc_rank = ev_rank = None
    for r, (d, sp) in enumerate(top, 1):
        if d == q.doc_id:
            doc_rank = doc_rank or r
            if ev_rank is None:
                for g in q.groups:                     # 근거 구간마다, 그것을 통째로 담은 청크 구간이 하나라도 있는지
                    if all(any(s0 <= q.evidence[i][0] and q.evidence[i][1] <= e0 for s0, e0 in sp) for i in g):
                        ev_rank = r
                        break
    ev = toks(q.doc_id, q.evidence)
    got = set()
    for d, sp in top[:5]:
        got |= {(d, i) for i in toks(d, sp)}
    inter = len({i for d, i in got if d == q.doc_id} & ev)
    r = inter / len(ev)
    p = inter / len(got) if got else 0.0
    return {"doc_hit5": float(doc_rank is not None and doc_rank <= 5), "doc_mrr10": 1 / doc_rank if doc_rank else 0.0,
            "ev_f1_5": 2 * p * r / (p + r) if p + r else 0.0, "ev_mrr10": 1 / ev_rank if ev_rank else 0.0, "ev_r5": r, "ev_p5": p}


def check_hits(hits, rows, k):
    want = min(k, len(rows))
    for qid, h in hits.items():
        ids = [i for i, _ in h]
        if len(ids) != want:
            raise RunError(f"{qid}: 검색 결과 {len(ids)}개 / 기대 {want}개")
        if len(set(ids)) != len(ids):
            raise RunError(f"{qid}: 검색 결과에 같은 청크가 두 번")
        sc = [s for _, s in h]
        if any(a < b for a, b in zip(sc, sc[1:])):
            raise RunError(f"{qid}: 점수가 내림차순이 아님")


def audit(ds, rows, hits, starts, scores, n=AUDIT_N, seed=0):
    by_q = {q.qid: q for q in ds.qs}
    pick = random.Random(seed).sample(scores, min(n, len(scores)))
    for x in pick:
        q = by_q[x["qid"]]
        top = [(rows[i]["doc_id"], C.row_spans(rows[i])) for i, _ in hits[q.qid]]
        y = naive_score(q, top, starts)
        for k in M.KEYS:
            if abs(x[k] - y[k]) > 1e-9:
                raise RunError(f"{q.qid} {k}: metrics {x[k]} / 단순 재계산 {y[k]}")
    return len(pick)


def run_config(ds, rec, encode, starts, k=I.TOP_K, chunks_root=C.CHUNKS_DIR, index_root=I.INDEX_DIR, results_root=M.RESULTS, log=print):
    """설정 하나 실행 → {분할: 요약}. rec = configs/sizes.json 한 줄."""
    t0 = time.time()
    name = rec["name"]
    if rec["corpus_hash"] != C.corpus_hash(ds.docs):
        raise RunError(f"{ds.name}/{name}: 크기를 맞춘 코퍼스가 지금 코퍼스와 다름(scripts/tune.py 다시)")
    im = I.build(ds, name, encode, chunks_root, index_root, log=log)
    rows, _ = I.load_vectors(ds, name, chunks_root, index_root)
    hits = I.search(ds, name, encode, k=k, chunks_root=chunks_root, root=index_root)
    check_hits(hits, rows, k)
    I.save_hits(ds, name, hits, rows, results_root)
    sc_all = M.score(ds, rows, hits, starts, None)                       # 전체 질문을 한 번 채점하고 분할은 나눠서 평균
    split_of = {q.qid: q.split for q in ds.qs}
    for x in sc_all:
        x["split"] = split_of[x["qid"]]
    if len(sc_all) != len(ds.qs):
        raise RunError(f"{ds.name}/{name}: 채점 {len(sc_all)}개 / 질문 {len(ds.qs)}개")
    n_audit = audit(ds, rows, hits, starts, sc_all)
    M.save_scores(ds, name, sc_all, "all", results_root)
    out = {}
    for sp in SPLITS:
        sc = sc_all if sp == "all" else [x for x in sc_all if x["split"] == sp]
        if len(sc) != len(ds.questions(None if sp == "all" else sp)):
            raise RunError(f"{ds.name}/{name} {sp}: 채점 {len(sc)}개 / 질문 {len(ds.questions(None if sp == 'all' else sp))}개")
        M.update_summary(ds, name, sc, sp, results_root, chunks_root,
                         extra={"target": rec["target"], "truncated": im["truncated"], "oom_splits": im["oom_splits"]})
        out[sp] = M.summarize(sc)
    out["audited"] = n_audit
    log(f"[{ds.name} {rec['target']} {rec['chunker']}] {name}: 전체 " + " ".join(f"{kk} {out['all'][kk]:.3f}" for kk in M.KEYS[:4])
        + f" | 단순 재계산 대조 {n_audit}개 일치 | {time.time() - t0:.0f}s")
    return out
