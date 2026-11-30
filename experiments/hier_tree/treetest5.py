"""트리 후보 1~5 레퍼런스 10편 트리 모양 비교(2026-11-23, 검색 없음).
공통: 단락 bge-m3 벡터, 구조 엔트로피 연속 분할 DP(k=1..12), 다듬기, θ300 멈춤, 최소 조각 50. 후보가 바꾸는 부분만 바꿈.
  기준   kNN(10) 그래프 + 꺾이는 점
  후보1  분할 경로 지속성: k=2..12 최적 분할에서 경계별 등장 횟수 → 내림차순, 가장 가파른 하락(로그)까지 = 이 단계 경계
  후보2  균형 그래프(McFee & Ellis 2014): A = μ·kNN + (1−μ)·옆 단락 연결, μ = ⟨d(옆), d(kNN)+d(옆)⟩/‖d(kNN)+d(옆)‖²
  후보3  전역 후보 제약(HiTAD식 간이판): 문서 전체에서 k=2..30 최적 분할에 나온 경계만 후보, 재귀는 후보에서만 자름
  후보4  2차 유사도: 같은 거리 평균을 뺀 유사도 행렬의 행끼리 상관 → kNN
  후보5  개수 = 구조 엔트로피 최소 k(꺾이는 점 없음, deDoc2식)
  후보1+2 조합
지표: 실제 절 IoU≥0.8, 제목 줄=잎 시작, 섞인 잎, 계층 일치, 자식 수 맞음, 자른 위치(정확/절 한가운데), ±1줄 허용 경계 F1(모든 칸 시작 vs 모든 실제 제목)
"""
import sys, collections
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree"): sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)
import cands as K, improve as IM, phase12 as P12, sandbox as SB, reftest as RT, quick as Qk, toc_clean as TC

def knn(S, k=10):
    n = len(S)
    if n == 1: return np.zeros_like(S)
    X = S.copy(); np.fill_diagonal(X, -np.inf); kk = min(k, n - 1)
    nb = np.argpartition(-X, kk - 1, axis=1)[:, :kk]; W = np.zeros_like(S); rows = np.repeat(np.arange(n), kk)
    W[rows, nb.ravel()] = np.maximum(S[rows, nb.ravel()], 0.0); return np.maximum(W, W.T)

def graph(S, kind):
    R = knn(S); n = len(S); i = np.arange(n - 1)
    if kind == "bal":
        D = np.zeros_like(S); D[i, i + 1] = D[i + 1, i] = np.maximum(S[i, i + 1], 0.0)
        dR, dD = R.sum(1), D.sum(1); mu = float(dD @ (dR + dD) / max((dR + dD) @ (dR + dD), 1e-12))
        return mu * R + (1 - mu) * D
    R[i, i + 1] = R[i + 1, i] = np.maximum(R[i, i + 1], np.maximum(S[i, i + 1], 0.0)) + 1e-3   # 지금 방식(phase8.graph_fast와 같음)
    return R

def sim2(S):
    n = len(S); D = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    m = np.array([S[D == t].mean() for t in range(n)]); X = S - m[D]
    X = X - X.mean(1, keepdims=True); X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    return X @ X.T

def all_parts(W, tk, kmax=12, mn=50, allow=None):
    """toc_clean.knee_split_min과 같은 DP, k별 최적 분할 전부 + H(k)."""
    m = len(W); d = W.sum(1); vol = d.sum(); c = np.concatenate([[0], np.cumsum(tk)])
    if vol <= 0: return {}, {}
    P = Qk.pref2(W); D = np.concatenate([[0], np.cumsum(d)])
    dl = np.where(d > 0, d * np.log2(np.maximum(d, 1e-300)), 0.0); DL = np.concatenate([[0], np.cumsum(dl)])
    kmax = min(kmax, m); best = np.full((kmax + 1, m + 1), np.inf); best[0, 0] = 0.0; arg = np.zeros((kmax + 1, m + 1), np.int32)
    for j in range(1, kmax + 1):
        for e in range(j, m + 1):
            s = np.arange(j - 1, e); s = s[c[e] - c[s] >= mn]
            if allow is not None: s = s[allow[s]]
            if len(s) == 0: continue
            V = D[e] - D[s]; inn = Qk.block(P, s, e, s, e); g = np.maximum(V - inn, 0.0); Vs = np.maximum(V, 1e-300)
            cost = np.where(V > 0, -(g / vol) * np.log2(Vs / vol) - ((DL[e] - DL[s]) - V * np.log2(Vs)) / vol, 0.0)
            vals = best[j - 1, s] + cost; t = int(np.argmin(vals)); best[j, e] = vals[t]; arg[j, e] = s[t]
    parts, H = {}, {}
    for k in range(1, kmax + 1):
        if not np.isfinite(best[k, m]): continue
        out, e = [], m
        for j in range(k, 0, -1):
            s0 = int(arg[j, e]); out.append((s0, e)); e = s0
        parts[k] = out[::-1]; H[k] = best[k, m]
    return parts, H

def knee_pick(H):
    ks = sorted(k for k in H if k >= 2)
    if not ks: return None
    xs = np.array([1] + ks, float); ys = np.array([H.get(1, H[ks[0]])] + [H[k] for k in ks])
    if len(xs) <= 2: return ks[-1]
    x0, y0, x1, y1 = xs[0], ys[0], xs[-1], ys[-1]
    dist = np.abs((y1 - y0) * xs - (x1 - x0) * ys + x1 * y0 - y1 * x0) / max(np.hypot(y1 - y0, x1 - x0), 1e-12)
    return int(xs[1 + int(np.argmax(dist[1:]))])

def persist_cuts(parts, tk, mn=50):
    cnt = collections.Counter(s for k, p in parts.items() if k >= 2 for s, e in p[1:])
    if not cnt: return None
    items = sorted(cnt.items(), key=lambda x: -x[1]); vals = np.log([v for _, v in items])
    cut_n = len(items) if len(items) == 1 else 1 + int(np.argmax(-np.diff(vals))) if np.any(np.diff(vals) < 0) else len(items)
    c = np.concatenate([[0], np.cumsum(tk)]); keep = []
    for s, _ in items[:cut_n]:
        bd = sorted(keep + [s]); seg = [0] + bd + [len(tk)]
        if all(c[seg[i + 1]] - c[seg[i]] >= mn for i in range(len(seg) - 1)): keep.append(s)
    if not keep: keep = [items[0][0]]
    bd = [0] + sorted(keep) + [len(tk)]
    return [(bd[i], bd[i + 1]) for i in range(len(bd) - 1)]

def build(V, tk, cfg, theta=300, H=None, hd=None, diag=None):
    S0 = V @ V.T; S = sim2(S0) if cfg.get("sim2") else S0; cs = np.concatenate([[0], np.cumsum(tk)])
    allow_g = None
    if cfg.get("cand"):
        parts, _ = all_parts(graph(S, cfg.get("graph", "knn")), tk, kmax=30)
        allow_g = np.zeros(len(tk) + 1, bool); allow_g[0] = True
        for p in parts.values():
            for s, e in p: allow_g[s] = True
    nodes = []
    def rec(a, b):
        if b - a == 1 or cs[b] - cs[a] <= theta:
            nodes.append({"lo": a, "hi": b - 1, "kids": []}); return len(nodes) - 1
        al = None
        if allow_g is not None: al = allow_g[a:b + 1].copy(); al[0] = True
        parts, Hk = all_parts(graph(S[a:b, a:b], cfg.get("graph", "knn")), tk[a:b], allow=al)
        if not parts and al is not None: parts, Hk = all_parts(graph(S[a:b, a:b], cfg.get("graph", "knn")), tk[a:b])
        p = None
        if parts:
            rule = cfg.get("rule", "knee")
            if rule == "persist": p = persist_cuts(parts, tk[a:b])
            elif rule == "min":
                k = min(Hk, key=Hk.get); p = parts[k if k >= 2 else min((x for x in Hk if x >= 2), key=Hk.get, default=None)] if (k >= 2 or any(x >= 2 for x in Hk)) else None
            else:
                k = knee_pick(Hk); p = parts[k] if k else None
        if p is None or len(p) < 2:
            h = (a + b) // 2; p = [(0, h - a), (h - a, b - a)]
        p = [(s, e) for s, e in TC.refine_min(p, V[a:b], tk[a:b]) if e > s]
        if diag is not None and H:
            inner = [h for h in H if a < h < b]
            if inner and b - a >= 4:
                top = min(hd[h] for h in inner); gold = [h for h in inner if hd[h] == top]
                kc, kg = len(p), len(gold) + 1
                diag["k"]["같음" if kc == kg else ("적음" if kc < kg else "많음")] += 1
                for c_ in [a + s for s, e in p][1:]:
                    dd = min(abs(c_ - g) for g in gold); da = min(abs(c_ - g) for g in H)
                    diag["cut"]["정확" if dd == 0 else ("깊은 제목" if da == 0 else ("1단락" if da == 1 else ("2~3" if da <= 3 else "한가운데")))] += 1
        kids = [rec(a + s, a + e) for s, e in p]
        nodes.append({"lo": a, "hi": b - 1, "kids": kids}); return len(nodes) - 1
    return nodes, rec(0, len(tk))

CFGS = {"기준(지금)": {}, "후보1 분할 경로 지속성": {"rule": "persist"}, "후보2 균형 그래프": {"graph": "bal"},
        "후보3 전역 후보 제약": {"cand": True}, "후보4 2차 유사도": {"sim2": True}, "후보5 엔트로피 최소 개수": {"rule": "min"},
        "후보1+2": {"rule": "persist", "graph": "bal"}}

def main():
    docs0, texts, units, _ = SB.load()
    docs = [next(d for d in units if d.startswith(w) and units[d][0]) for w in RT.REF]
    print("| 후보 | 잎 평균 | 위 칸 수 | 실제 절 IoU≥0.8 | 제목 줄=잎 시작 | 섞인 잎 | 계층 일치 | 자식 수 맞음 | 자른 위치 정확 | 절 한가운데 | ±1줄 경계 F1 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for name, cfg in CFGS.items():
        acc = []; diag = {"k": collections.Counter(), "cut": collections.Counter()}; rng = np.random.default_rng(0); P = R = 0; NP = NR = 0
        od = HERE / "out/treetest5" / name; od.mkdir(parents=True, exist_ok=True)
        for d in docs:
            us = units[d][0]; V = units[d][1].astype(np.float64); tk = np.array([u["tok"] for u in us]); hd = SB.heads_of(docs0[d], us)
            H = {h for h in hd if h > 0}
            nodes, root = build(V, tk, cfg, H=H, hd=hd, diag=diag); lv, inner = K.cut(nodes, root, tk, 0)
            at, ious, lm, sz = IM.proxies(us, tk, lv, inner, P12.gold_info(docs0[d], us), rng)
            tn, r = IM.to_tree(lv, inner, len(us)); pred = {nd["lo"] for nd in tn if nd["lo"] > 0}
            P += sum(any(abs(x - h) <= 1 for h in H) for x in pred); NP += len(pred); R += sum(any(abs(x - h) <= 1 for x in pred) for h in H); NR += len(H)
            acc.append((np.mean(sz), len(inner), 100 * at, 100 * np.mean(np.array(ious) >= .8), 100 * np.mean([any(lo < h <= hi for h in hd) for lo, hi in lv]), lm))
            (od / f"{d[:40]}.txt").write_text("\n".join(["== 실제 목차 ==", *SB.gold_toc(texts[d], us, tk, hd), "", f"== 트리({name}) ==", *SB.draw(texts[d], us, tk, tn, r, hd)]), encoding="utf-8")
        m = np.mean(acc, 0); kt = sum(diag["k"].values()); ct = sum(diag["cut"].values())
        pr, rc = P / max(NP, 1), R / max(NR, 1); f1 = 200 * pr * rc / max(pr + rc, 1e-9)
        print(f"| {name} | {m[0]:.0f} | {m[1]:.0f} | {m[3]:.0f}% | {m[2]:.0f}% | {m[4]:.0f}% | {m[5]:.1f} | {100*diag['k']['같음']/max(kt,1):.0f}% | {100*diag['cut']['정확']/max(ct,1):.0f}% | {100*diag['cut']['한가운데']/max(ct,1):.0f}% | {f1:.0f} (정밀 {100*pr:.0f}·재현 {100*rc:.0f}) |", flush=True)

if __name__ == "__main__":
    main()
