"""크기 맞추기 가능성 확인(tests 전용, 2026-10-29, 읽기만 하고 data·results에 쓰지 않음): 네 청커의 평균 청크 토큰을 목표(400·600·800)에 맞출 수 있나.

  source env.sh && PYTHONPATH=src .venv311/bin/python -W ignore tests/rag/size_match_check.py [데이터셋=allganize]

손잡이: fixed·recursive = chunk_size(글자), semantic = 백분위, semantic_lumber = θ. 평균 = 데이터셋 전체 청크의 bge-m3 토큰 평균.
semantic: 문장 거리를 문서마다 한 번만 계산(LangChain 내부 함수 그대로)하고 백분위만 바꿔 자른다 → 진짜 semantic.chunk와 같은지 대조.
lumber: 단위 임베딩을 메모(rag.chunks.memo_encode)로 재사용하고 θ만 바꿔 자른다.
① 격자: 손잡이를 바꿨을 때 평균이 매끄럽게(단조롭게) 변하나 ② 이분 탐색: 목표 ±2% 안에 드나, 몇 번 만에, 그때 분포
출력: tests/rag/out/size_match_<데이터셋>.md
"""
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from chunking import fixed, recursive, semantic, semantic_lumber  # noqa: E402
from chunking.embeddings import as_langchain  # noqa: E402
from chunking.sentences import split_text  # noqa: E402
from common.models import load_embedder, make_encode, make_token_counter  # noqa: E402
from rag import chunks as C  # noqa: E402
from rag.datasets import load  # noqa: E402

TARGETS = (400, 600, 800)
TOL = 0.02


class SemanticCache:
    """문서마다 (문장 목록, 이웃 거리)를 한 번 계산해 두고 백분위만 바꿔 자른다(langchain_experimental 0.4.2 split_text와 같은 규칙)."""
    def __init__(self, docs, lang, encode):
        from langchain_experimental.text_splitter import SemanticChunker
        sp = SemanticChunker(as_langchain(encode), buffer_size=1, breakpoint_threshold_type="percentile")
        self.items = {}
        for d, t in docs.items():
            ss = split_text(t, lang) or [t]
            if len(ss) == 1:
                self.items[d] = (ss, None)
            else:
                dist, sents = sp._calculate_sentence_distances(ss)
                self.items[d] = ([x["sentence"] for x in sents], np.asarray(dist))

    def chunks(self, d, p):
        ss, dist = self.items[d]
        if dist is None:
            return ss
        thr = np.percentile(dist, p)
        out, start = [], 0
        for i in [i for i, x in enumerate(dist) if x > thr]:
            out.append(" ".join(ss[start:i + 1]))
            start = i + 1
        if start < len(ss):
            out.append(" ".join(ss[start:]))
        return out


def stats(tok):
    t = sorted(tok)
    q = lambda f: t[min(len(t) - 1, int(f * len(t)))]
    return {"mean": st.mean(t), "median": st.median(t), "p10": q(.1), "p90": q(.9), "max": t[-1], "n": len(t),
            "tiny": sum(x < 20 for x in t) / len(t)}


def bisect(f, lo, hi, target, integer, max_iter=25):
    """f(값) → 평균. lo < hi에서 평균이 커지는 쪽으로 이분 탐색, 시도 기록과 목표에 가장 가까운 값."""
    tries = []
    for _ in range(max_iter):
        mid = (lo + hi) // 2 if integer else (lo + hi) / 2
        m = f(mid)
        tries.append((mid, m))
        if abs(m - target) <= TOL * target or (integer and hi - lo <= 1):
            break
        lo, hi = (mid, hi) if m < target else (lo, mid)
    best = min(tries, key=lambda x: abs(x[1] - target))
    return best, tries


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "allganize"
    ds = load(name)
    docs = ds.docs
    count = make_token_counter()
    encode = C.memo_encode(make_encode(load_embedder()))
    L = [f"# 크기 맞추기 가능성: {name} ({len(docs)}편, {ds.lang})", ""]

    def mean_of(chunks_fn):
        cs = [c for d in sorted(docs) for c in chunks_fn(d)]
        return cs, count(cs)

    # semantic 대조
    t0 = time.time()
    sc = SemanticCache(docs, ds.lang, encode)
    t_sem = time.time() - t0
    same = {}
    for p in (95, 80):
        same[p] = all(sc.chunks(d, p) == semantic.chunk(docs[d], encode, ds.lang, "percentile", p) for d in sorted(docs)[:10])
    L += [f"semantic 문장 거리 계산 {t_sem:.0f}s(한 번) / 저장한 거리로 자른 결과 = semantic.chunk(문서 10편): "
          f"백분위 95 {same[95]}, 80 {same[80]}", ""]

    sem_cache, lum_cache = {}, {}

    def sem_mean(p):
        if p not in sem_cache:
            sem_cache[p] = mean_of(lambda d: sc.chunks(d, p))[1]
        return st.mean(sem_cache[p])

    def lum_mean(th):
        if th not in lum_cache:
            lum_cache[th] = mean_of(lambda d: semantic_lumber.chunk(docs[d], encode, count, ds.lang, th))[1]
        return st.mean(lum_cache[th])

    fx_cache, rc_cache = {}, {}

    def fx_mean(cs):
        if cs not in fx_cache:
            fx_cache[cs] = mean_of(lambda d: fixed.chunk(docs[d], cs))[1]
        return st.mean(fx_cache[cs])

    def rc_mean(cs):
        if cs not in rc_cache:
            rc_cache[cs] = mean_of(lambda d: recursive.chunk(docs[d], cs))[1]
        return st.mean(rc_cache[cs])

    # ① 격자
    t0 = time.time()
    grid = {"semantic 백분위": (sem_mean, [50, 60, 70, 80, 85, 90, 92, 94, 95, 96, 97, 98, 99]),
            "lumber θ": (lum_mean, [300, 400, 500, 600, 700, 800, 1000, 1200, 1400, 1600]),
            "recursive 글자": (rc_mean, [600, 900, 1200, 1500, 1800, 2400])}
    L += ["## ① 손잡이 → 평균 토큰(격자)", ""]
    for k, (f, vals) in grid.items():
        ms = [f(v) for v in vals]
        mono = all(b >= a for a, b in zip(ms, ms[1:]))
        L += [f"- {k}: " + ", ".join(f"{v}→{m:.0f}" for v, m in zip(vals, ms)) + f"  (단조 증가 {mono})"]
        print(L[-1], flush=True)
    L += ["", f"격자 시간 {time.time() - t0:.0f}s", ""]

    # ② 목표 맞추기
    L += ["## ② 목표 ±2% 이분 탐색", "", "| 목표 | 청커 | 값 | 평균 | 시도 수 | 중앙 | 하위10%~상위10% | 최대 | 20토큰 미만 비율 | 청크 수 |", "|" + "---|" * 10]
    tpc = sum(count(list(docs.values()))) / sum(len(t) for t in docs.values())
    for tg in TARGETS:
        base = tg / tpc
        for k, f, lo, hi, integer, cache in (("fixed", fx_mean, int(base * .5), int(base * 2), True, fx_cache),
                                             ("recursive", rc_mean, int(base * .5), int(base * 3), True, rc_cache),
                                             ("semantic", sem_mean, 0.0, 100.0, False, sem_cache),
                                             ("lumber", lum_mean, tg // 2, tg * 4, True, lum_cache)):
            t0 = time.time()
            (v, m), tries = bisect(f, lo, hi, tg, integer)
            s = stats(cache[v])
            ok = "" if abs(m - tg) <= TOL * tg else " (±2% 밖)"
            L.append(f"| {tg} | {k} | {v:.2f} | {m:.0f}{ok} | {len(tries)} | {s['median']:.0f} | {s['p10']}~{s['p90']} | {s['max']} | "
                     f"{s['tiny']:.1%} | {s['n']} |")
            print(L[-1], f"{time.time() - t0:.0f}s", flush=True)
    L += ["", f"lumber 단위 임베딩 메모 {len(encode.store):,}개(θ를 바꿔도 다시 계산하지 않음)"]
    out = HERE / "out" / f"size_match_{name}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:4]), "\n저장", out)


if __name__ == "__main__":
    main()
