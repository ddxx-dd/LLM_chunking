"""의미 목차 개선 반복(2026-11-19): 참고 문서(개발 20편)의 실제 목차(지운 '#' 제목)에 맞게 자르는 규칙을 찾는다.
목차를 문단 단위에서 먼저 만든다(제목 줄도 한 문단이라 경계가 정확히 제목 자리에 올 수 있음). 잎은 나중에 항목 안에서 자른다.
변형 손잡이:
  feat   raw(문단 벡터) / cent(문서 평균 빼고 재정규화)
  k      sil(실루엣) / gap(계층 군집 병합 거리의 가장 큰 도약 = 가장 뚜렷한 굵은 단위)
  smooth 1(한 문단 끼어듦 흡수) / tok(토큰 m 미만 짧은 항목 흡수, m = 문서 평균 문단 토큰 × 3)
  rec    flat(2단계를 전역 군집에서) / rec(각 1단계 항목 안에서 다시 군집 = 그 안에서 가장 큰 단위)
평가(개발 20편): 1단계 항목 경계 vs 실제 최상위 제목 경계, 모든 항목 경계 vs 모든 제목 경계 — 정밀도·재현율·F1(정확히 같은 문단, ±1 문단 허용 둘 다)
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments/candidates")); sys.path.insert(0, str(HERE))


LEX = {}


def _n(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def feats(V, kind, tk=None, lex=None):
    """raw / cent / ctx(cent + 앞뒤 문단 토큰 가중 평균) / lex(sparse 어휘 → SVD 128차원, 문서 평균 빼기) / ctxlex(ctx와 lex를 이어 붙임)"""
    if kind == "raw":
        return _n(V.copy())
    C = _n(V - V.mean(0))
    if kind == "cent":
        return C
    def ctx(X):
        w = (tk if tk is not None else np.ones(len(X))).astype(float); n = len(X); out = np.zeros_like(X)
        for i in range(n):
            a, b = max(0, i - 1), min(n, i + 2); out[i] = (X[a:b] * w[a:b, None]).sum(0)
        return _n(out)
    def lexf():
        from sklearn.decomposition import TruncatedSVD
        k = max(2, min(128, lex.shape[0] - 1, lex.shape[1] - 1))
        Y = TruncatedSVD(n_components=k, random_state=0).fit_transform(lex) if lex.shape[0] > 2 else lex.toarray()
        return _n(Y - Y.mean(0))
    if kind == "ctx":
        return ctx(C)
    if kind == "lex":
        return lexf()
    return _n(np.hstack([ctx(C), ctx(lexf())]))


def choose_k(Z, X, kind, kmin, kmax):
    from scipy.cluster.hierarchy import fcluster
    n = len(X); kmax = min(kmax, n - 1)
    if kmax < kmin:
        return None
    if kind == "gap":
        h = Z[:, 2]                                   # 병합 거리(오름차순) — 위에서 k개 남기는 자리의 도약 = h[n-k] - h[n-k-1]
        best = max(range(kmin, kmax + 1), key=lambda k: h[n - k] - h[n - k - 1])
        return best, fcluster(Z, best, criterion="maxclust")
    from sklearn.metrics import silhouette_score
    best = None
    for k in range(kmin, kmax + 1):
        lab = fcluster(Z, k, criterion="maxclust")
        if 1 < len(set(lab)) < n:
            s = silhouette_score(X, lab, metric="cosine")
            if best is None or s > best[0]:
                best = (s, k, lab)
    return (best[1], best[2]) if best else None


def runs(lab, X, tk, mode):
    lab = list(lab); n = len(lab); mtok = 3 * float(np.mean(tk))
    while True:
        seg, s = [], 0
        for i in range(1, n + 1):
            if i == n or lab[i] != lab[s]:
                seg.append((s, i)); s = i
        small = [j for j, (a, b) in enumerate(seg) if (b - a == 1 if mode == "1" else tk[a:b].sum() < mtok) and len(seg) > 1]
        if not small:
            return [a for a, _ in seg]
        j = min(small, key=lambda j: tk[seg[j][0]:seg[j][1]].sum()); a, b = seg[j]
        c = X[a:b].mean(0)
        nb = [k for k in (j - 1, j + 1) if 0 <= k < len(seg)]
        k = max(nb, key=lambda k: c @ X[seg[k][0]:seg[k][1]].mean(0))
        for i in range(a, b):
            lab[i] = lab[seg[k][0]]


def toc(V, tk, cfg):
    """→ (1단계 시작 목록, 모든 항목 시작 목록) — 문단 번호."""
    from scipy.cluster.hierarchy import linkage
    X = feats(V, cfg["feat"], tk, cfg.get("lexm")); n = len(X)
    if n < 6:
        return [0], [0]
    Z = linkage(X, method="ward")
    r1 = choose_k(Z, X, cfg["k"], 2, 12)
    if not r1:
        return [0], [0]
    s1 = runs(r1[1], X, tk, cfg["smooth"])
    s2 = set(s1)
    if cfg["rec"] == "rec":
        for i, a in enumerate(s1):
            b = s1[i + 1] if i + 1 < len(s1) else n
            if b - a < 6:
                continue
            Zi = linkage(X[a:b], method="ward"); ri = choose_k(Zi, X[a:b], cfg["k"], 2, 12)
            if ri:
                s2 |= {a + s for s in runs(ri[1], X[a:b], tk[a:b], cfg["smooth"])}
    else:
        r2 = choose_k(Z, X, cfg["k"], r1[0] + 1, 3 * r1[0])
        if r2:
            s2 |= set(runs(r2[1], X, tk, cfg["smooth"]))
    return s1, sorted(s2)


def prf(pred, gold, tol):
    pred = [p for p in pred if p > 0]; gold = [g for g in gold if g > 0]
    if not pred or not gold:
        return 0, len(pred), len(gold), 0
    tp_p = sum(any(abs(p - g) <= tol for g in gold) for p in pred)
    tp_g = sum(any(abs(p - g) <= tol for p in pred) for g in gold)
    return tp_p, len(pred), len(gold), tp_g


def main():
    _, gold, units = pickle.loads((HERE / "cache/p2_hicbench_nohead.pkl").read_bytes())
    from bench import data as D
    import nohead as N
    docs0, _ = D.load("hicbench")
    dev = sorted(units)[::6][:20]
    G = {}
    for d in dev:
        _, g = N.strip_heads(docs0[d]); us = units[d][0]; st = {u["main"][0]: i for i, u in enumerate(us)}
        gl = [(st[a], l) for a, _, l in g if a in st]
        top = min([l for _, l in gl], default=1)
        G[d] = ([i for i, l in gl if l == top], [i for i, l in gl])
    lexs = pickle.loads((HERE / "cache/p2_hicbench_nohead_lex.pkl").read_bytes())
    grid = [dict(feat=f, k=k, smooth=s, rec="flat") for f in ("cent", "ctx", "lex", "ctxlex") for k in ("sil",) for s in ("1", "tok")]
    rows = []
    for cfg in grid:
        acc = {t: np.zeros(4) for t in ("top0", "top1", "all0", "all1")}
        n1 = n2 = 0
        for d in dev:
            us, V, _ = units[d]; tk = np.array([u["tok"] for u in us], float)
            cfg["lexm"] = lexs.get(d); s1, s2 = toc(V.astype(np.float64), tk, cfg); cfg.pop("lexm"); n1 += len(s1); n2 += len(s2)
            for tol in (0, 1):
                acc[f"top{tol}"] += prf(s1, G[d][0], tol); acc[f"all{tol}"] += prf(s2, G[d][1], tol)
        def f1(a):
            p = a[0] / max(a[1], 1); r = a[3] / max(a[2], 1); return 100 * p, 100 * r, 200 * p * r / max(p + r, 1e-9)
        row = {"cfg": "/".join(cfg.values()), "items1": n1 / len(dev), "items2": n2 / len(dev)}
        for t in acc:
            row[t] = f1(acc[t])
        rows.append(row)
        print(f"{row['cfg']:22s} 항목 {row['items1']:5.1f}/{row['items2']:5.1f} | 최상위 F1 {row['top0'][2]:5.1f} (±1 {row['top1'][2]:5.1f}) | 전체 F1 {row['all0'][2]:5.1f} (±1 {row['all1'][2]:5.1f}) "
              f"| 전체 P/R {row['all0'][0]:4.0f}/{row['all0'][1]:4.0f}", flush=True)
    gt1 = np.mean([len(G[d][0]) for d in dev]); gt2 = np.mean([len(G[d][1]) for d in dev])
    print(f"참고: 실제 최상위 제목 {gt1:.1f}개, 전체 제목 {gt2:.1f}개 (문서당)")
    (HERE / "out/semtoc2_dev.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
