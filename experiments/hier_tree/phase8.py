"""8단계(2026-11-19): 가장 단순한 형태(코사인 kNN 그래프 + 순서 제약 구조 엔트로피 재귀, 제목 없음)의 위쪽 층 개선 시험.
  base     지금 형태(모든 층 이웃 10개)
  prop     덩어리 크기에 맞춘 그래프: 크기 m인 덩어리를 나눌 때 이웃 수 k = max(10, ⌈m/10⌉) (위쪽일수록 먼 문단까지 연결, MinCut 근거)
  dense    극단: 모든 층에서 양수 코사인 전부 연결
  medoid   base 트리 그대로, 부모 칸 대표 벡터 = 칸 안에서 다른 문단들과 평균 유사도가 가장 높은 '중심 문단'의 벡터(HAPS 근거)
  prop+medoid  둘 다
공통: 잎 평균 220 맞춤, 우리 올라가기(δ 0.01), 공식 ERec, 제목 지운 HiCBench. 결과 out/p8.json
"""
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments/candidates")); sys.path.insert(0, str(HERE))
sys.setrecursionlimit(50000)
import cands as K  # noqa: E402
import phase2 as P2  # noqa: E402
import quick as Qk  # noqa: E402

OUT, CACHE = P2.OUT, P2.CACHE
log = K.log


def graph_fast(S, k):
    """quick.graph와 같은 그래프(kNN 양수 코사인, 대칭 최대, 이웃 간선 +1e-3)의 벡터화 판."""
    n = len(S)
    if n == 1:
        return np.zeros_like(S)
    X = S.copy(); np.fill_diagonal(X, -np.inf); kk = min(k, n - 1)
    nb = np.argpartition(-X, kk - 1, axis=1)[:, :kk]
    W = np.zeros_like(S); rows = np.repeat(np.arange(n), kk)
    W[rows, nb.ravel()] = np.maximum(S[rows, nb.ravel()], 0.0)
    W = np.maximum(W, W.T)
    i = np.arange(n - 1); adj = np.maximum(W[i, i + 1], np.maximum(S[i, i + 1], 0.0)) + 1e-3
    W[i, i + 1] = adj; W[i + 1, i] = adj
    return W


def tree_scaled(S, rule):
    n = len(S); nodes = []
    def rec(a, b):
        if b - a == 1:
            nodes.append({"lo": a, "hi": a, "kids": []}); return len(nodes) - 1
        m = b - a
        k = 10 if rule == "base" else (m - 1 if rule == "dense" else max(10, math.ceil(m / 10)))
        parts = Qk.se_split(graph_fast(S[a:b, a:b], k))
        if len(parts) == 1:
            h = m // 2; parts = [(0, h), (h, m)]
        kids = [rec(a + s, a + e) for s, e in parts]
        nodes.append({"lo": a, "hi": b - 1, "kids": kids}); return len(nodes) - 1
    return nodes, rec(0, n)


def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode, make_token_counter
    from rag import chunks as C
    from bench import data as D, retrieval as BR
    variants = sys.argv[1].split(",") if len(sys.argv) > 1 else ["base", "prop", "dense", "medoid", "prop+medoid"]
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    enc = make_encode(load_embedder()); count = make_token_counter(); memo = C.memo_encode(enc)
    ds = "hicbench"; docs0, qas = D.load(ds)
    texts_all, gold, units = pickle.loads((CACHE / f"p2_{ds}_nohead.pkl").read_bytes())
    Q = memo([q["input"].lower() for q in qas])
    T = {cl: np.array([cl in (q.get("all_classes") or []) for q in qas]) for cl in ("T1", "T2")}
    rp = OUT / ("p8_" + "_".join(variants).replace("+", "") + ".json"); res = json.loads(rp.read_text()) if rp.exists() else {}
    for var in variants:
        if "climb@1024" in res.get(var, {}):
            continue
        t0 = time.time(); rule = var.split("+")[0] if var != "medoid" else "base"
        trees = {}
        for d in sorted(units):
            us, V, hl = units[d]
            if not us:
                continue
            S = Qk.sims(V.astype(np.float64), "raw"); tk = np.array([u["tok"] for u in us])
            trees[d] = (us, *(tree_fixed(S, int(rule[3:])) if rule.startswith("fix") else tree_adapt(S) if rule == "adapt" else tree_scaled(S, rule)), tk, S)
        th, _ = K.match_theta([(n_, r_, t_) for _, n_, r_, t_, _ in trees.values()], P2.TARGET)
        per = {d: (us, *K.cut(nodes, root, tk, th)) for d, (us, nodes, root, tk, S) in trees.items()}
        f, texts = K.make_forest(texts_all, per, memo, llama)
        assert K.check_forest(f) == 0
        if "medoid" in var:                                # 부모 칸 벡터를 중심 문단 벡터로 교체(사용 가능 칸 범위는 그대로)
            ustart = {d: {u["main"][0]: i for i, u in enumerate(trees[d][0])} for d in trees}
            uend = {d: {u["main"][1]: i for i, u in enumerate(trees[d][0])} for d in trees}
            reps, idx = [], []
            for v in range(f.n, len(f.nodes)):
                if not f.ok[v]:
                    continue
                nd = f.nodes[v]; d = nd["doc"]; a = ustart[d][f.starts[nd["lo"]]]; b = uend[d][f.ends[nd["hi"]]]
                S = trees[d][4][a:b + 1, a:b + 1]; j = a + int(np.argmax(S.mean(1)))
                reps.append(trees[d][0][j]["text"].lower()); idx.append(v)
            X = np.asarray(memo(reps), np.float32); X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
            f.E[idx] = X
        r = {"cut": int(th), "leaves": f.n, "inner": len(f.nodes) - f.n, "build_s": time.time() - t0}
        log(f"{var}: 잎 {f.n:,}, 위 칸 {r['inner']:,}, {r['build_s']:.0f}s")
        for B in P2.BUDGETS:
            er = np.array(BR.erec(ds, qas, BR.climb_contexts(f, texts, texts_all, qas, Q, P2.DELTA, None, llama, B)[0]))
            r[f"climb@{B}"] = 100 * float(er.mean()); np.save(OUT / f"erec8_{var}_{B}.npy", er)
            if B == 4096:
                for cl, m in T.items():
                    r[f"climb@4096_{cl}"] = 100 * float(er[m].mean())
        res[var] = r; rp.write_text(json.dumps(res, ensure_ascii=False, indent=1))
        log(f"{var}: " + ", ".join(f"{k} {v:.1f}" for k, v in r.items() if "@" in k))
    log("ALLDONE")



# ---- 자식 수 고정 판(2026-11-19 추가) ----

def se_split_k(W, k):
    """연속 구간 정확히 k개로 나누는 구조 엔트로피 최소 분할(동적계획)."""
    m = len(W); k = min(k, m); d = W.sum(1); vol = d.sum()
    if vol <= 0 or k <= 1:
        return [(i * m // k, (i + 1) * m // k) for i in range(k)] if k > 1 else [(0, m)]
    P = Qk.pref2(W); D = np.concatenate([[0], np.cumsum(d)])
    dl = np.where(d > 0, d * np.log2(np.maximum(d, 1e-300)), 0.0); DL = np.concatenate([[0], np.cumsum(dl)])
    def cost(s, e):
        V = D[e] - D[s]; inn = Qk.block(P, s, e, s, e); g = np.maximum(V - inn, 0.0); Vs = np.maximum(V, 1e-300)
        return np.where(V > 0, -(g / vol) * np.log2(Vs / vol) - ((DL[e] - DL[s]) - V * np.log2(Vs)) / vol, 0.0)
    best = np.full((k + 1, m + 1), np.inf); best[0, 0] = 0.0; arg = np.zeros((k + 1, m + 1), np.int32)
    for j in range(1, k + 1):
        for e in range(j, m - (k - j) + 1):
            s = np.arange(j - 1, e); vals = best[j - 1, s] + cost(s, e)
            t = int(np.argmin(vals)); best[j, e] = vals[t]; arg[j, e] = s[t]
    out, e = [], m
    for j in range(k, 0, -1):
        s = int(arg[j, e]); out.append((s, e)); e = s
    return out[::-1]


def tree_fixed(S, kfix):
    n = len(S); nodes = []
    def rec(a, b):
        if b - a == 1:
            nodes.append({"lo": a, "hi": a, "kids": []}); return len(nodes) - 1
        parts = se_split_k(graph_fast(S[a:b, a:b], 10), kfix)
        kids = [rec(a + s, a + e) for s, e in parts]
        nodes.append({"lo": a, "hi": b - 1, "kids": kids}); return len(nodes) - 1
    return nodes, rec(0, n)


def se_split_adapt(W, kmax=12):
    """가장 큰 단위 먼저: k = 1..kmax 각각의 최소 구조 엔트로피 H_k를 구하고, (1,H_1)–(kmax,H_kmax) 직선에서 가장 먼 k(꺾이는 점)를 고름."""
    m = len(W); kmax = min(kmax, m); d = W.sum(1); vol = d.sum()
    if vol <= 0 or m < 2:
        return [(0, m // 2), (m // 2, m)] if m >= 2 else [(0, m)]
    P = Qk.pref2(W); D = np.concatenate([[0], np.cumsum(d)])
    dl = np.where(d > 0, d * np.log2(np.maximum(d, 1e-300)), 0.0); DL = np.concatenate([[0], np.cumsum(dl)])
    def cost(s, e):
        V = D[e] - D[s]; inn = Qk.block(P, s, e, s, e); g = np.maximum(V - inn, 0.0); Vs = np.maximum(V, 1e-300)
        return np.where(V > 0, -(g / vol) * np.log2(Vs / vol) - ((DL[e] - DL[s]) - V * np.log2(Vs)) / vol, 0.0)
    best = np.full((kmax + 1, m + 1), np.inf); best[0, 0] = 0.0; arg = np.zeros((kmax + 1, m + 1), np.int32)
    for j in range(1, kmax + 1):
        for e in range(j, m + 1):
            s = np.arange(j - 1, e); vals = best[j - 1, s] + cost(s, e)
            t = int(np.argmin(vals)); best[j, e] = vals[t]; arg[j, e] = s[t]
    H = best[1:, m]
    if kmax <= 2:
        k = 2
    else:
        x = np.arange(1, kmax + 1, dtype=float); x0, y0, x1, y1 = 1.0, H[0], float(kmax), H[-1]
        dist = np.abs((y1 - y0) * x - (x1 - x0) * H + x1 * y0 - y1 * x0) / max(np.hypot(y1 - y0, x1 - x0), 1e-12)
        k = int(np.argmax(dist[1:])) + 2                      # 최소 2갈래
    out, e = [], m
    for j in range(k, 0, -1):
        s0 = int(arg[j, e]); out.append((s0, e)); e = s0
    return out[::-1]


def tree_adapt(S):
    n = len(S); nodes = []
    def rec(a, b):
        if b - a == 1:
            nodes.append({"lo": a, "hi": a, "kids": []}); return len(nodes) - 1
        parts = se_split_adapt(graph_fast(S[a:b, a:b], 10))
        kids = [rec(a + s, a + e) for s, e in parts]
        nodes.append({"lo": a, "hi": b - 1, "kids": kids}); return len(nodes) - 1
    return nodes, rec(0, n)


if __name__ == "__main__":
    main()
