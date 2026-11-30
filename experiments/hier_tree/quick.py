"""LLM 없는 계층 트리 후보 빠른 판별(2026-11-18, experiments 전용).

조건: 제목 지운 HiCBench(130편·1,200문항, '#'만 지움 = HiChunk 입력 조건), 단위 = 문단(struct_units, 제목 정보 없음),
     잎 평균 ≈ 220 bge 토큰(크기 맞춤), 질문 시점 = rag.climb(δ 0.01, 기회비용 끔, 넘침 켬), 공식 ERec, 예산 4,096·2,048·1,024.
후보(알고리즘 정의는 원래대로, 튜닝 없음 = 기본값):
  persist   기준: 경계 지속성(다중 창 내용 변화 순위) 분할 이진 트리 → 크기 층 여러 갈래(앞 실험 77.6)
  insul     후보4: 인접 구간 단절 강도(구간 안 평균 유사도 − 구간 사이 평균 유사도)가 가장 약한 쌍부터 합침 → 크기 층 여러 갈래
  jointdp   후보1: 예산 척도 3층 공동 동적계획(Eisenstein 2009 다층 점화식, 구간 비용 = 임베딩 SSE, 층 상한 400·2,000·8,000 토큰,
            층 벌점 = λ·(층 상한/400), λ는 잎 평균 크기만 맞추도록 이분 탐색 — 점수로 튜닝하지 않음)
  sentropy  후보3: 순서 제약 2단계 구조 엔트로피 최소 분할(연속 분할 동적계획 = 정확해, 모듈 수 자동) 재귀 → 여러 갈래 트리
유사도(후보2): raw = bge-m3 코사인 / corr = 문서 평균 방향·첫 주성분 제거 후 재정규화 + 거리 기대치(같은 거리 대각선 평균) 빼기
추가 지표: 경계 강도 AUC(지운 제목 자리 경계를 트리가 '큰 경계'로 보는가; 강도 = 그 자리에서 시작하는 가장 큰 칸의 토큰 수)
결과 out/quick.json, out/quick.md, 질문별 ERec out/erec_<설정>.npy
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments/candidates"))
sys.setrecursionlimit(50000)
import cands as K  # noqa: E402
import nohead as N  # noqa: E402

OUT = HERE / "out"; CACHE = HERE / "cache"
TARGET, DELTA, BUDGETS = 220.0, 0.01, [4096, 2048, 1024]
CAPS = [400, 2000, 8000]
log = K.log


# ---------- 유사도 ----------

def sims(V, kind):
    if kind == "raw":
        return V @ V.T
    C = V - V.mean(0)
    if len(C) > 2:
        u = np.linalg.svd(C, full_matrices=False)[2][0]
        C = C - np.outer(C @ u, u)
    C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)
    S = C @ C.T
    n = len(S)
    if n > 2:
        idx = np.arange(n)
        for k in range(1, n):
            d = S[idx[:-k], idx[k:]]; m = d.mean()
            S[idx[:-k], idx[k:]] -= m; S[idx[k:], idx[:-k]] -= m
    return S


def pref2(S):
    P = np.zeros((len(S) + 1, len(S) + 1)); P[1:, 1:] = S.cumsum(0).cumsum(1); return P


def block(P, a, b, c, d):                               # S[a:b, c:d] 합 (a,b,c,d 배열 가능)
    return P[b, d] - P[a, d] - P[b, c] + P[a, c]


# ---------- 후보4: 단절 강도 합치기 ----------

def tree_insul(S):
    n = len(S); P = pref2(S)
    nodes = [{"lo": i, "hi": i, "kids": []} for i in range(n)]
    if n == 1:
        return nodes, 0
    cl = list(range(n))
    def ri(x, y):
        a, b = nodes[x]["lo"], nodes[x]["hi"] + 1; c = nodes[y]["hi"] + 1
        na, nb = b - a, c - b
        win = (block(P, a, b, a, b) - np.trace(S[a:b, a:b]) + block(P, b, c, b, c) - np.trace(S[b:c, b:c]))
        den = na * (na - 1) + nb * (nb - 1)
        cross = block(P, a, b, b, c) / (na * nb)
        return (win / den if den else 0.0) - cross if den else -cross
    r = [ri(cl[k], cl[k + 1]) for k in range(n - 1)]
    while len(cl) > 1:
        k = int(np.argmin(r)); x, y = cl[k], cl[k + 1]
        nodes.append({"lo": nodes[x]["lo"], "hi": nodes[y]["hi"], "kids": [x, y]}); v = len(nodes) - 1
        cl[k:k + 2] = [v]; del r[k]
        if k > 0:
            r[k - 1] = ri(cl[k - 1], cl[k])
        if k < len(cl) - 1:
            r[k] = ri(cl[k], cl[k + 1])
    return nodes, cl[0]


# ---------- 후보1: 예산 척도 3층 공동 동적계획 ----------

def jointdp(S, tok, lam):
    """층 1(잎) ⊂ 층 2 ⊂ 층 3 ⊂ 문서. G_ℓ(a,b) = SSE(a,b) + β_ℓ + P_{ℓ-1}(a,b), P = 아래 층 구간들로 나누는 최소 비용(정확해)."""
    n = len(S); P = pref2(S); dg = np.concatenate([[0], np.cumsum(np.diag(S))]); tp = np.concatenate([[0], np.cumsum(tok)])
    INF = 1e18
    def maxlen(cap):
        return np.maximum(np.searchsorted(tp, tp[:-1] + cap, side="right") - 1 - np.arange(n), 1)   # tok(a, a+len) ≤ cap(최소 1)
    def sse(a, bs):
        nn = bs - a
        return (dg[bs] - dg[a]) - block(P, a, bs, a, bs) / nn
    G, BP, ML = [], [], []
    for li, cap in enumerate(CAPS):
        ml = maxlen(cap); L = int(ml.max()); beta = lam * cap / CAPS[0]
        g = np.full((n, L), INF); bp = np.zeros((n, L), np.int32)
        for a in range(n):
            m = int(min(ml[a], n - a)); bs = np.arange(a + 1, a + m + 1)
            if li == 0:
                g[a, :m] = sse(a, bs) + beta
                continue
            gp, mlp = G[-1], ML[-1]
            best = np.full(m + 1, INF); best[0] = 0.0; arg = np.zeros(m + 1, np.int32)
            for off in range(1, m + 1):
                e = a + off; cs = np.arange(max(a, e - int(mlp.max())), e)
                ln = e - cs; ok = ln <= mlp[cs]
                if not ok.any():
                    continue
                cs, ln = cs[ok], ln[ok]
                vals = best[cs - a] + gp[cs, ln - 1]
                j = int(np.argmin(vals)); best[off] = vals[j]; arg[off] = cs[j]
            g[a, :m] = sse(a, bs) + beta + best[1:]
            bp[a, :m] = arg[1:]
        G.append(g); BP.append(bp); ML.append(ml)
    # 문서 = 층 3 구간들의 최소 분할
    g3, ml3 = G[-1], ML[-1]
    best = np.full(n + 1, INF); best[0] = 0.0; arg = np.zeros(n + 1, np.int32)
    for e in range(1, n + 1):
        cs = np.arange(max(0, e - int(ml3.max())), e); ln = e - cs; ok = ln <= ml3[cs]
        cs, ln = cs[ok], ln[ok]; vals = best[cs] + g3[cs, ln - 1]
        j = int(np.argmin(vals)); best[e] = vals[j]; arg[e] = cs[j]
    # 되짚기 → 트리
    nodes = []
    def segs(level, a, b):                               # [a,b)를 층 level 구간들로 나눈 것(층 level+1 구간 안)
        out, e = [], b
        while e > a:
            c = int(BP[level + 1][a, e - a - 1]) if level + 1 < len(CAPS) else None
            out.append(c); e = c
        return out
    def build(level, a, b):                              # 층 level 구간 [a,b) 노드
        if level == 0:
            nodes.append({"lo": a, "hi": b - 1, "kids": []}); return len(nodes) - 1
        cuts, e = [], b
        while e > a:
            c = int(BP[level][a, e - a - 1]); cuts.append((c, e)); e = c
        kids = [build(level - 1, c, e) for c, e in reversed(cuts)]
        if len(kids) == 1:
            return kids[0]
        nodes.append({"lo": a, "hi": b - 1, "kids": kids}); return len(nodes) - 1
    tops, e = [], n
    while e > 0:
        c = int(arg[e]); tops.append((c, e)); e = c
    kids = [build(len(CAPS) - 1, c, e) for c, e in reversed(tops)]
    if len(kids) == 1:
        return nodes, kids[0]
    nodes.append({"lo": 0, "hi": n - 1, "kids": kids}); return nodes, len(nodes) - 1


# ---------- 후보3: 순서 제약 구조 엔트로피 ----------

def graph(S, k=10):
    n = len(S); W = np.zeros_like(S)
    if n == 1:
        return W
    X = S.copy(); np.fill_diagonal(X, -np.inf)
    kk = min(k, n - 1); nb = np.argpartition(-X, kk - 1, axis=1)[:, :kk]
    for i in range(n):
        for j in nb[i]:
            w = max(S[i, j], 0.0)
            W[i, j] = W[j, i] = max(W[i, j], w)
    for i in range(n - 1):                               # 이웃 문단 간선(연결 보장)
        W[i, i + 1] = W[i + 1, i] = max(W[i, i + 1], max(S[i, i + 1], 0.0)) + 1e-3
    return W


def se_split(W):
    """부분 그래프 W를 연속 모듈로 나누는 2단계 구조 엔트로피 최소 분할(동적계획 정확해) → 모듈 경계 목록."""
    m = len(W); d = W.sum(1); vol = d.sum()
    if vol <= 0 or m < 2:
        return [(0, m)]
    P = pref2(W); D = np.concatenate([[0], np.cumsum(d)])
    dl = np.where(d > 0, d * np.log2(np.maximum(d, 1e-300)), 0.0); DL = np.concatenate([[0], np.cumsum(dl)])
    best = np.full(m + 1, np.inf); best[0] = 0.0; arg = np.zeros(m + 1, np.int32)
    for e in range(1, m + 1):
        s = np.arange(0, e); V = D[e] - D[s]; inn = block(P, s, e, s, e); g = np.maximum(V - inn, 0.0)
        Vs = np.maximum(V, 1e-300)
        cost = np.where(V > 0, -(g / vol) * np.log2(Vs / vol) - ((DL[e] - DL[s]) - V * np.log2(Vs)) / vol, 0.0)
        vals = best[s] + cost; j = int(np.argmin(vals)); best[e] = vals[j]; arg[e] = s[j]
    out, e = [], m
    while e > 0:
        s = int(arg[e]); out.append((s, e)); e = s
    out = out[::-1]
    if len(out) == 1:                                    # 나누지 않는 것이 최소 → 가장 덜 손해인 두 갈래로 강제(잎 크기 보장용)
        c = []
        for t in range(1, m):
            c.append(sum(se_cost(W, P, D, DL, vol, a, b) for a, b in ((0, t), (t, m))))
        t = int(np.argmin(c)) + 1; out = [(0, t), (t, m)]
    return out


def se_cost(W, P, D, DL, vol, s, e):
    V = D[e] - D[s]
    if V <= 0:
        return 0.0
    g = max(V - block(P, s, e, s, e), 0.0)
    return -(g / vol) * np.log2(V / vol) - ((DL[e] - DL[s]) - V * np.log2(V)) / vol


def tree_sentropy(S):
    W = graph(S); n = len(S); nodes = []
    def rec(a, b):
        if b - a == 1:
            nodes.append({"lo": a, "hi": a, "kids": []}); return len(nodes) - 1
        parts = se_split(W[a:b, a:b])
        kids = [rec(a + s, a + e) for s, e in parts]
        nodes.append({"lo": a, "hi": b - 1, "kids": kids}); return len(nodes) - 1
    return nodes, rec(0, n)


# ---------- 공통 ----------

def strength_auc(trees, gold):
    from sklearn.metrics import roc_auc_score
    ys, ss = [], []
    for d, (us, nodes, root, tk) in trees.items():
        c = np.concatenate([[0], np.cumsum(tk)]); st = np.zeros(len(us))
        for v, nd in enumerate(nodes):
            if v != root and nd["lo"] > 0:
                st[nd["lo"]] = max(st[nd["lo"]], c[nd["hi"] + 1] - c[nd["lo"]])
        g = gold[d]
        for j in range(1, len(us)):
            ys.append(int(us[j]["main"][0] in g)); ss.append(st[j])
    return 100 * roc_auc_score(ys, ss)


def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode, make_token_counter
    from rag import chunks as C
    from bench import data as D, retrieval as BR
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)   # 메모리 규칙(카드당 22GB 이하)
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    enc = make_encode(load_embedder()); count = make_token_counter(); memo = C.memo_encode(enc)
    OUT.mkdir(parents=True, exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True)
    docs0, qas = D.load("hicbench")
    cp = CACHE / "hicbench_nohead.pkl"
    if cp.exists():
        nh, gold, units = pickle.loads(cp.read_bytes())
    else:
        nh, gold, units = {}, {}, {}
        for d, t in docs0.items():
            nh[d], g = N.strip_heads(t); gold[d] = {a for a, _, _ in g}
            us, _ = K.doc_units(nh[d], {"headings": [], "tables": []}, count)
            V = K.unit_vecs(us, memo)
            units[d] = (us, V)
        cp.write_bytes(pickle.dumps((nh, gold, units)))
    cover = np.mean([len({u["main"][0] for u in units[d][0]} & gold[d]) / max(len(gold[d]), 1) for d in gold])
    log(f"캐시 준비: 문서 {len(nh)}, 단위 {sum(len(u[0]) for u in units.values()):,}, 정답 제목이 단위 시작과 맞는 비율 {100 * cover:.1f}%")
    rp = OUT / "quick.json"
    res = json.loads(rp.read_text()) if rp.exists() else {}
    Q = memo([q["input"].lower() for q in qas])
    configs = [("persist", "raw"), ("insul", "raw"), ("insul", "corr"), ("sentropy", "raw"), ("sentropy", "corr"), ("jointdp", "raw"), ("jointdp", "corr")]
    if len(sys.argv) > 1:
        configs = [tuple(x.split(":")) for x in sys.argv[1].split(",")]
    for algo, sk in configs:
        name = f"{algo}:{sk}"
        if "climb@1024" in res.get(name, {}):
            log(f"{name} 있음, 건너뜀"); continue
        t0 = time.time(); trees = {}
        Ss = {d: sims(units[d][1].astype(np.float64), sk) for d in sorted(units) if units[d][0]}
        if algo == "jointdp":
            sub = sorted(Ss, key=lambda d: len(Ss[d]))[::9][:14]       # 크기만 맞추는 λ 이분 탐색(점수 미사용)
            lo, hi = 1e-3, 50.0
            for _ in range(12):
                lam = (lo * hi) ** 0.5; sz = []
                for d in sub:
                    tk = np.array([u["tok"] for u in units[d][0]]); nodes, root = jointdp(Ss[d], tk, lam)
                    c = np.concatenate([[0], np.cumsum(tk)]); sz += [c[nd["hi"] + 1] - c[nd["lo"]] for nd in nodes if not nd["kids"]]
                m = float(np.mean(sz))
                if abs(m - TARGET) / TARGET < 0.03:
                    break
                lo, hi = (lam, hi) if m < TARGET else (lo, lam)
            log(f"{name}: λ {lam:.4g}(부분 문서 잎 평균 {m:.0f})")
        for d, S in Ss.items():
            us = units[d][0]; tk = np.array([u["tok"] for u in us])
            if algo == "persist":
                nodes, root = K.tree_divisive(K.strength_persist(units[d][1].astype(np.float64), np.zeros(len(us), int), True), len(us))
            elif algo == "insul":
                nodes, root = tree_insul(S)
            elif algo == "sentropy":
                nodes, root = tree_sentropy(S)
            else:
                nodes, root = jointdp(S, tk, lam)
            trees[d] = (us, nodes, root, tk)
        per = {}
        if algo == "jointdp":
            th = 0
            for d, (us, nodes, root, tk) in trees.items():
                lv, inner = K.cut(nodes, root, tk, 0); per[d] = (us, lv, inner)
        else:
            th, _ = K.match_theta([(n_, r_, t_) for _, n_, r_, t_ in trees.values()], TARGET)
            for d, (us, nodes, root, tk) in list(trees.items()):
                if algo in ("persist", "insul"):
                    nodes, root = N.layer_tree(nodes, root, tk, th); trees[d] = (us, nodes, root, tk)
                lv, inner = K.cut(nodes, root, tk, th); per[d] = (us, lv, inner)
        auc = strength_auc(trees, gold)
        f, texts = K.make_forest(nh, per, memo, llama)
        bad = K.check_forest(f); assert bad == 0, f"{name}: 트리 문제 {bad}"
        lt = np.array(count(texts))
        r = {"cut": int(th), "leaves": f.n, "inner": len(f.nodes) - f.n, "leaf_tok_mean": float(lt.mean()), "leaf_tok_median": float(np.median(lt)),
             "boundary_auc": auc, "build_s": time.time() - t0}
        log(f"{name}: 잎 {f.n:,}(평균 {lt.mean():.0f}·중앙 {np.median(lt):.0f}), 위 칸 {r['inner']:,}, 경계 AUC {auc:.1f}, {r['build_s']:.0f}s")
        chunks = {}
        for i in range(f.n):
            chunks.setdefault(f.docs[i], []).append({"text": texts[i]})
        for B in BUDGETS:
            r[f"flat@{B}"] = 100 * float(np.mean(BR.erec("hicbench", qas, BR.flat_contexts(chunks, qas, Q, memo, llama, B))))
            er = np.array(BR.erec("hicbench", qas, BR.climb_contexts(f, texts, nh, qas, Q, DELTA, None, llama, B)[0]))
            r[f"climb@{B}"] = 100 * float(er.mean())
            np.save(OUT / f"erec_{algo}_{sk}_{B}.npy", er)
            if B == 4096:
                for cl in ("T1", "T2"):
                    r[f"climb@4096_{cl}"] = 100 * float(np.mean([e for e, q in zip(er, qas) if cl in (q.get("all_classes") or [])]))
        res[name] = r; rp.write_text(json.dumps(res, ensure_ascii=False, indent=1))
        log(f"{name}: " + ", ".join(f"{k} {v:.1f}" for k, v in r.items() if "@" in k and "_" not in k))
    report(res)
    log("ALLDONE")


def report(res):
    base = np.load(OUT / "erec_persist_raw_4096.npy") if (OUT / "erec_persist_raw_4096.npy").exists() else None
    rng = np.random.default_rng(0)
    L = ["# LLM 없는 계층 트리 후보 빠른 판별(제목 지운 HiCBench 1,200문항, ERec ×100)\n",
         "참고: 형식 규칙 제목 복원 + 지금 방식 79.4 / HiChunk(LLM)+AM 80.5 / 제목 있음 지금 방식 81.6, struct 82.5 (올라가기 @4k)\n",
         "| 설정 | 잎 평균/중앙 | 위 칸 | 경계 AUC | 평면 4k/2k/1k | **올라가기 4k**/2k/1k | T1/T2 @4k | persist 대비 @4k (95% 구간) |",
         "|---|---|---|---|---|---|---|---|"]
    for k, r in res.items():
        if "climb@1024" not in r:
            continue
        a, s = k.split(":"); ci = ""
        p = OUT / f"erec_{a}_{s}_4096.npy"
        if base is not None and p.exists() and k != "persist:raw":
            dlt = np.load(p) - base; bs = dlt[rng.integers(0, len(dlt), (5000, len(dlt)))].mean(1)
            lo, hi = np.percentile(bs, [2.5, 97.5]); ci = f"{100 * dlt.mean():+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"
        L.append(f"| {k} | {r['leaf_tok_mean']:.0f}/{r['leaf_tok_median']:.0f} | {r['inner']:,} | {r['boundary_auc']:.1f} | "
                 f"{r['flat@4096']:.1f}/{r['flat@2048']:.1f}/{r['flat@1024']:.1f} | **{r['climb@4096']:.1f}**/{r['climb@2048']:.1f}/{r['climb@1024']:.1f} | "
                 f"{r['climb@4096_T1']:.1f}/{r['climb@4096_T2']:.1f} | {ci} |")
    (OUT / "quick.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
