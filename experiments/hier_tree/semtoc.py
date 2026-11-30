"""의미 목차(Semantic TOC) 시범(2026-11-19): "한 주제 = 목차 한 항목, 넓은 주제 ⊃ 좁은 주제 = 목차 계층".
1. 잎: 순서 제약 구조 엔트로피(가장 단순한 형태)로 자른 조각
2. 주제: 문서의 모든 잎을 위치 무관 계층 군집(Ward, 코사인 정규화 벡터) → 넓은 주제 개수 k1, 좁은 주제 개수 k2(> k1)를 실루엣으로 자동 선택
3. 목차 펼치기: 문서 순서대로 같은 주제가 이어지는 구간 = 항목. 잎 하나짜리 짧은 끼어듦은 앞뒤 중 더 비슷한 항목에 흡수.
   좁은 층 경계에는 넓은 층 경계를 포함시켜 포개짐 보장 → 트리(뿌리 ⊃ 1단계 ⊃ 2단계 ⊃ 잎)
"""
import numpy as np


def leaf_vecs(V, tk, leaves):
    X = np.array([(V[a:b + 1] * tk[a:b + 1, None]).sum(0) for a, b in leaves], float)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def best_k(Z, X, ks):
    from scipy.cluster.hierarchy import fcluster
    from sklearn.metrics import silhouette_score
    best = None
    for k in ks:
        lab = fcluster(Z, k, criterion="maxclust")
        if len(set(lab)) < 2 or len(set(lab)) >= len(X):
            continue
        s = silhouette_score(X, lab, metric="cosine")
        if best is None or s > best[0]:
            best = (s, k, lab)
    return best


def runs(lab, X):
    """주제 번호 순서열 → 연속 항목 경계(잎 번호 시작점). 길이 1 끼어듦은 더 비슷한 이웃 항목에 흡수."""
    lab = list(lab); n = len(lab)
    changed = True
    while changed:
        changed = False
        seg, s = [], 0
        for i in range(1, n + 1):
            if i == n or lab[i] != lab[s]:
                seg.append((s, i)); s = i
        for j, (a, b) in enumerate(seg):
            if b - a == 1 and 0 < j < len(seg) - 1:
                L, R = seg[j - 1], seg[j + 1]
                cl = X[L[0]:L[1]].mean(0); cr = X[R[0]:R[1]].mean(0)
                lab[a] = lab[L[0]] if X[a] @ cl >= X[a] @ cr else lab[R[0]]
                changed = True; break
    return sorted({0} | {i for i in range(1, n) if lab[i] != lab[i - 1]})


def semtoc(V, tk, leaves):
    """→ (트리 노드 [{lo,hi,kids}] (단위 번호), 뿌리, 정보)."""
    from scipy.cluster.hierarchy import linkage
    n = len(leaves); X = leaf_vecs(V, tk, leaves)
    nodes = [{"lo": a, "hi": b, "kids": []} for a, b in leaves]
    if n < 4:
        nodes.append({"lo": leaves[0][0], "hi": leaves[-1][1], "kids": list(range(n))}); return nodes, len(nodes) - 1, {"k1": 1, "k2": 1}
    Z = linkage(X, method="ward")
    b1 = best_k(Z, X, range(2, min(10, n - 1) + 1))
    k1, lab1 = (b1[1], b1[2]) if b1 else (1, np.ones(n, int))
    b2 = best_k(Z, X, range(k1 + 1, min(3 * max(k1, 2), n - 1) + 1)) if n > k1 + 2 else None
    k2, lab2 = (b2[1], b2[2]) if b2 else (k1, lab1)
    s1 = runs(lab1, X); s2 = sorted(set(runs(lab2, X)) | set(s1))
    def group(starts, kids_of):                           # 잎 경계 목록 → 그 구간을 덮는 노드들
        out = []
        for i, a in enumerate(starts):
            b = starts[i + 1] if i + 1 < len(starts) else n
            ks = kids_of(a, b)
            if len(ks) == 1:
                out.append(ks[0]); continue
            nodes.append({"lo": nodes[ks[0]]["lo"], "hi": nodes[ks[-1]]["hi"], "kids": ks}); out.append(len(nodes) - 1)
        return out
    lvl2 = group(s2, lambda a, b: list(range(a, b)))
    pos2 = {s: v for s, v in zip(s2, lvl2)}
    lvl1 = group(s1, lambda a, b: [pos2[s] for s in s2 if a <= s < b])
    if len(lvl1) == 1:
        root = lvl1[0]
    else:
        nodes.append({"lo": leaves[0][0], "hi": leaves[-1][1], "kids": lvl1}); root = len(nodes) - 1
    return nodes, root, {"k1": k1, "k2": k2, "items1": len(s1), "items2": len(s2)}
