"""실험 1 크기 맞추기: 데이터셋 × 목표 평균 크기(256·512·1,024 bge-m3 토큰) × 청커 4종 → 손잡이 값을 이분 탐색해 평균을 목표에 맞추고 최종 청크를 저장.

  from rag import tune as T
  rec = T.fit(ds, "lumber_t", 512, encode, count)        # 손잡이 탐색 → chunks.build → configs/sizes.json 한 줄

알고리즘은 건드리지 않는다. 바꾸는 것은 각 청커가 원래 받는 설정값 하나(데이터셋 안 모든 문서에 같은 값)뿐이다.
  fixed·recursive chunk_size(글자) / semantic 백분위(LangChain breakpoint_threshold_amount) / semantic_lumber θ(α 0.5 고정) / semantic_ward θ / paragraph θ
평균 = 데이터셋 전체 문서 청크의 bge-m3 토큰 평균(rag.chunks와 같은 셈: 청커가 낸 청크 글의 토큰 수). 질문은 쓰지 않는다.
탐색: 손잡이를 키우면 평균이 커진다(allganize 확인, tests/rag/out/size_match_allganize.md). 범위 양 끝을 먼저 재서 목표를 감싸지 못하면
  범위를 넓히고, 이분 탐색 → 목표 ±1%면 멈춤, 시도한 값 중 목표에 가장 가까운 값을 고른다(±2% 밖이면 기록에 within_tol=false).
semantic 탐색: 문서마다 문장 거리를 한 번 계산(LangChain 내부 함수 그대로)하고 백분위만 바꿔 자른다(SemanticCache). 최종 청크는
  진짜 semantic.chunk로 만들고(메모 인코더라 다시 임베딩하지 않음) 탐색 평균과 같은지 확인한다.
저장 검사: chunks.build가 쓴 청크(위치 검사 통과)의 평균 = 탐색 때 그 값의 평균(정확히 같아야 함), 아니면 TuneError.
"""
import json
import statistics as st
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from common.config import CHUNKS_DIR, ROOT
from rag import chunks as C

SIZES_FILE = ROOT / "configs" / "sizes.json"
TARGETS = (128, 256, 512, 1024)
CHUNKERS = ("fixed", "recursive", "semantic", "semantic_lumber", "semantic_ward", "paragraph", "docling")
KNOB = {"fixed": "chunk_size", "recursive": "chunk_size", "semantic": "percentile", "semantic_lumber": "theta", "semantic_ward": "lam", "paragraph": "theta", "docling": "max_tokens"}
# 손잡이 말고 고정하는 값(목표 크기 t의 함수). 2026-11-07 본 실험: 표·수식 보호 없음(옛 보호판은 results/retrieval/ablation_protect/)
# 2026-11-09 semantic_ward = 정확한 Ward: 손잡이 lam(청크당 벌점), θ = CAP_FACTOR × 목표
#   (옛 θ 채우기 판은 results/retrieval/ablation_wardcap/, 개수로 자르기 판은 results/retrieval/ablation_wardkcut/)
EXTRA = {"semantic_ward": lambda t: {"protect": 0, "theta": int(round(_ward_cap() * t))}, "paragraph": lambda t: {"protect": 0}}


LOG_KNOB = {"semantic_ward"}          # 이분 탐색을 log10 값으로(λ는 데이터셋마다 수십 배 차이 날 수 있음), 실제 값 = 10^v를 유효숫자 4자리로


def knob_value(chunker, v):
    if chunker in LOG_KNOB:
        return float(f"{10 ** v:.4g}")
    return v


def _ward_cap():
    from chunking.semantic_ward import CAP_FACTOR
    return CAP_FACTOR
STOP, TOL = 0.01, 0.02
MAX_ITER = 30


class TuneError(ValueError):
    """크기 맞추기 검사 실패."""


# ---------- semantic 빠른 탐색 ----------

class SemanticCache:
    """문서마다 (문장 목록, 이웃 거리)를 한 번 계산해 두고 백분위만 바꿔 자른다(langchain_experimental 0.4.2 split_text와 같은 규칙)."""

    def __init__(self, docs, lang, encode, buffer_size=1):
        from langchain_experimental.text_splitter import SemanticChunker

        from chunking.embeddings import as_langchain
        from chunking.sentences import split_text
        sp = SemanticChunker(as_langchain(encode), buffer_size=buffer_size, breakpoint_threshold_type="percentile")
        self.items = {}
        for d in sorted(docs):
            ss = split_text(docs[d], lang) or [docs[d]]
            if len(ss) == 1:
                self.items[d] = (ss, None)
            else:
                dist, sents = sp._calculate_sentence_distances(ss)
                self.items[d] = ([x["sentence"] for x in sents], np.asarray(dist, dtype=np.float64))

    def chunks(self, d, p):
        ss, dist = self.items[d]
        if dist is None:
            return list(ss)
        thr = np.percentile(dist, p)
        out, start = [], 0
        for i in np.flatnonzero(dist > thr):
            out.append(" ".join(ss[start:i + 1]))
            start = i + 1
        if start < len(ss):
            out.append(" ".join(ss[start:]))
        return out


# ---------- 평균 재기 ----------

class Meter:
    """손잡이 값 → 데이터셋 전체 청크 토큰 목록(같은 값은 다시 재지 않음)."""

    def __init__(self, ds, chunker, encode, count, sem_cache=None):
        self.ds, self.chunker, self.encode, self.count, self.sem = ds, chunker, encode, count, sem_cache
        self.seen = {}

    target = None                       # fit이 탐색 전에 정함(EXTRA가 목표에 따라 θ를 정하는 청커용)

    def params(self, v):
        extra = EXTRA[self.chunker](self.target) if self.chunker in EXTRA else {}
        return {KNOB[self.chunker]: knob_value(self.chunker, v), **extra}

    def tokens(self, v):
        if v not in self.seen:
            if self.chunker == "semantic":
                pieces = [c for d in sorted(self.ds.docs) for c in self.sem.chunks(d, v)]
            else:
                pieces = [c for d in sorted(self.ds.docs)
                          for c in C.split_doc(self.ds.docs[d], self.chunker, self.params(v), self.ds.lang, self.encode, self.count)]
            self.seen[v] = self.count(pieces)
        return self.seen[v]

    def mean(self, v):
        return st.mean(self.tokens(v))


def search(f, lo, hi, target, integer, lo_min, hi_max, log=None):
    """f(값) → 평균(값이 커지면 평균이 커짐). 목표를 감싸도록 범위를 넓힌 뒤 이분 탐색. (고른 값, 평균, 시도 [(값, 평균)])."""
    tries = []

    def g(v):
        v = int(round(v)) if integer else round(float(v), 4)
        m = f(v)
        tries.append((v, m))
        if log:
            log(f"    {v} → {m:.1f}")
        return v, m

    lo, mlo = g(lo)
    while mlo > target and lo > lo_min:
        lo, mlo = g(max(lo_min, lo / 2 if integer else lo - (lo - lo_min) / 2 - 1e-9))
    hi, mhi = g(hi)
    while mhi < target and hi < hi_max:
        hi, mhi = g(min(hi_max, hi * 2 if integer else hi + (hi_max - hi) / 2 + 1e-9))
    for _ in range(MAX_ITER):
        best = min(tries, key=lambda x: abs(x[1] - target))
        if abs(best[1] - target) <= STOP * target or (integer and hi - lo <= 1) or (not integer and hi - lo < 1e-4):
            break
        mid, m = g((lo + hi) // 2 if integer else (lo + hi) / 2)
        if m < target:
            lo = mid
        else:
            hi = mid
    best = min(tries, key=lambda x: (abs(x[1] - target), x[0]))
    return best[0], best[1], tries


def bracket(chunker, target, tpc):
    """처음 범위와 넓힐 수 있는 한계. tpc = 데이터셋 글자당 토큰."""
    est = target / tpc
    return {"fixed": (int(est * 0.7), int(est * 1.5), True, 50, 200000),
            "recursive": (int(est * 0.9), int(est * 2.5), True, 50, 400000),
            "semantic": (50.0, 99.0, False, 0.0, 100.0),
            "semantic_lumber": (int(target * 1.0), int(target * 2.5), True, 32, 50000),
            "semantic_ward": (1.3, 2.2, False, -3.0, 5.0),      # log10 λ (LOG_KNOB)
            "paragraph": (int(target * 1.0), int(target * 2.5), True, 32, 50000),
            "docling": (int(target * 0.8), int(target * 2.5), True, 16, 50000)}[chunker]


# ---------- 기록 ----------

def load_sizes(path=SIZES_FILE):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def save_record(rec, path=SIZES_FILE):
    """sizes.json에 한 줄을 넣거나 바꾼다. 여러 프로세스(데이터셋·청커 동시 실행)가 함께 쓰므로 잠금 안에서 읽고-고치고-쓴다."""
    from common.filelock import locked
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with locked(p):
        data = [r for r in load_sizes(p) if (r["dataset"], r["target"], r["chunker"]) != (rec["dataset"], rec["target"], rec["chunker"])] + [rec]
        data.sort(key=lambda r: (r["dataset"], r["target"], CHUNKERS.index(r["chunker"]) if r["chunker"] in CHUNKERS else len(CHUNKERS)))   # lumberchunker는 이분 탐색 대상이 아니라 목록 밖
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(p)


def find(ds_name, target, chunker, path=SIZES_FILE):
    return next((r for r in load_sizes(path) if (r["dataset"], r["target"], r["chunker"]) == (ds_name, target, chunker)), None)


def fit(ds, chunker, target, meter, tpc, chunks_root=CHUNKS_DIR, sizes_path=SIZES_FILE, log=print):
    """한 (데이터셋, 목표, 청커): 탐색 → 최종 청크 저장(chunks.build) → 평균 대조 → 기록. 같은 코퍼스로 이미 했으면 건너뜀."""
    chash = C.corpus_hash(ds.docs)
    old = find(ds.name, target, chunker, sizes_path)
    if old and old["corpus_hash"] == chash and C.paths(ds.name, old["name"], chunks_root)[1].exists():
        log(f"[{ds.name} {target} {chunker}] 이미 맞춤({old['name']}, 평균 {old['mean']}), 건너뜀")
        return old
    t0 = time.time()
    if meter.target != target:
        meter.target, meter.seen = target, {}
    lo, hi, integer, lo_min, hi_max = bracket(chunker, target, tpc)
    log(f"[{ds.name} {target} {chunker}] 탐색 {lo}~{hi}")
    v, m, tries = search(meter.mean, lo, hi, target, integer, lo_min, hi_max, log)
    params = meter.params(v)
    tries = [(knob_value(chunker, a), b) for a, b in tries]
    name = C.build(ds, chunker, params, encode=meter.encode, count=meter.count, root=chunks_root, log_every=0)
    saved = [r["n_tokens"] for r in C.load_chunks(ds, name, root=chunks_root)]
    if sorted(saved) != sorted(meter.tokens(v)):
        raise TuneError(f"{ds.name}/{name}: 저장된 청크의 토큰 분포가 탐색 때와 다름(탐색 평균 {m:.2f}, 저장 평균 {st.mean(saved):.2f})")
    return record(ds, chunker, target, params, name, tries, t0, chunks_root, sizes_path, log)


def record(ds, chunker, target, params, name, tries, t0, chunks_root=CHUNKS_DIR, sizes_path=SIZES_FILE, log=print):
    """저장된 청크(chunks.build)로 sizes.json 한 줄을 만든다. fit과 scripts/lumberchunker_run.py(LLM이라 이분 탐색 대신 보정 한 번)가 함께 쓴다."""
    chash = C.corpus_hash(ds.docs)
    meta = C.meta(ds.name, name, chunks_root)
    saved = [r["n_tokens"] for r in C.load_chunks(ds, name, root=chunks_root)]
    s = meta["summary"]
    rec = {"dataset": ds.name, "target": target, "chunker": chunker, "params": params, "name": name,
           "mean": s["tokens_mean"], "error": round((s["tokens_mean"] - target) / target, 4), "within_tol": abs(s["tokens_mean"] - target) <= TOL * target,
           "chunks": s["chunks"], "median": s["median"], "p10": s["p10"], "p90": s["p90"], "max": s["max"],
           "over_embed_max": s["over_embed_max"], "under_20": round(sum(x < 20 for x in saved) / len(saved), 4),
           "tries": [[a, round(b, 2)] for a, b in tries], "corpus_hash": chash, "seconds": round(time.time() - t0, 1),
           "created": datetime.now().isoformat(timespec="seconds")}
    save_record(rec, sizes_path)
    log(f"[{ds.name} {target} {chunker}] {name} 평균 {rec['mean']} ({rec['error']:+.1%}), 시도 {len(tries)}, {rec['seconds']}s"
        + ("" if rec["within_tol"] else "  ← ±2% 밖"))
    return rec


def tokens_per_char(ds, count):
    texts = [ds.docs[d] for d in sorted(ds.docs)]
    return sum(count(texts)) / sum(len(t) for t in texts)


def check_semantic_cache(ds, sem, encode, n=5, ps=(95, 80)):
    """빠른 탐색 = 진짜 semantic.chunk인지 문서 n편(긴 것부터)에서 대조."""
    from chunking import semantic
    docs = sorted(ds.docs, key=lambda d: -len(ds.docs[d]))[:n]
    for p in ps:
        for d in docs:
            if sem.chunks(d, p) != semantic.chunk(ds.docs[d], encode, ds.lang, "percentile", p):
                raise TuneError(f"{ds.name}/{d}: 저장한 문장 거리로 자른 결과가 semantic.chunk와 다름(백분위 {p})")
