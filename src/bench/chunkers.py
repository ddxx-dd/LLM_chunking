"""공식 틀에서 청커 실행(2026-11-16 experiments/official/official_chunkers.py에서 이식).

평면 청커: 문서 글 → 청크 [{text, (start, end)}].
  C200       공식 고정 200(200단어, nltk 문장 채우기, hichunk_official.split_long_sentence 그대로)
  fixed      토큰 창(bge-m3 토큰, 겹침 0)             설정값 = chunk_size
  recursive  LangChain recursive(bge-m3 토큰)        설정값 = chunk_size
  semantic   LangChain SemanticChunker(우리 문장 분할) 설정값 = 경계 백분위
  struct     구조 기준선(section_struct)              설정값 = max_tokens
  ours       StructClimb의 잎(tree_ward, λ·θ)         설정값 = {"lam", "theta"}
크기 맞춤(calibrate): 평균 bge-m3 토큰이 목표에 가장 가까운 설정값을 이분 탐색(정답을 보지 않음).
"""
import numpy as np

from bench import data as D
from bench import hichunk_official as H

POSITIONED = ("struct", "ours")


def chunk_docs(name, param, docs, srecs, count, encode=None):
    """→ {문서: [{"text"} 또는 {"text", "start", "end"}]}(빈 청크 제외). count: bge 토큰 세기, encode: 청커 안 임베딩(semantic·ours)."""
    from chunking import fixed, recursive, semantic, section_struct as SS, tree_ward as TW
    out = {}
    for d in sorted(docs):
        t = docs[d]
        if name == "C200":
            cs = [{"text": s.strip()} for s in H.split_long_sentence(t, 200, d)]
        elif name == "fixed":
            cs = [{"text": s} for s in fixed.chunk(t, param, 0, "", "token")]
        elif name == "recursive":
            cs = [{"text": s} for s in recursive.chunk(t, param, 0, "token")]
        elif name == "semantic":
            cs = [{"text": s} for s in semantic.chunk(t, encode, "en", breakpoint_threshold_amount=param)]
        elif name in POSITIONED:
            chs = (SS.chunk_spans(t, count, param, srec=srecs[d]) if name == "struct"
                   else TW.chunk_spans(t, encode, count, param["lam"], param["theta"], srec=srecs[d]))
            cs = [{"start": c["main"][0], "end": c["main"][1], "text": SS.chunk_text(t, c)} for c in chs]
        else:
            raise ValueError(f"모르는 청커 {name!r}")
        out[d] = [c for c in cs if c["text"].strip()]
    return out


def mean_tokens(chunks, count):
    return float(np.mean(count([c["text"] for cs in chunks.values() for c in cs])))


def calibrate(name, docs, srecs, count, target, lo, hi, integer=True, encode=None, iters=14, tol=0.01):
    """→ (설정값, 평균). 평균은 설정값에 단조 증가라고 가정(fixed·recursive·struct 크기, semantic 백분위)."""
    best = None
    for _ in range(iters):
        mid = (lo + hi) // 2 if integer else (lo + hi) / 2
        m = mean_tokens(chunk_docs(name, mid, docs, srecs, count, encode), count)
        if best is None or abs(m - target) < abs(best[1] - target):
            best = (mid, m)
        if abs(m - target) / target < tol or (integer and hi - lo <= 1):
            break
        if m < target:
            lo = mid
        else:
            hi = mid
    return best


def srecs_of(docs):
    return {d: D.srec_of(t) for d, t in docs.items()}
