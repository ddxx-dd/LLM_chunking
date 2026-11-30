"""아래에서 위로 코사인 묶기 변형 탐색(2026-11-23). 레퍼런스 10편, 트리 모양 + 검색(부모 경로 / 크기 기준 경로) + 트리 그림.
규칙: 이웃한 조각 중 가장 닮은 쌍부터 합침(문서 하나가 될 때까지).
  link  cosw: 토큰 가중 평균 벡터 코사인 / cosu: 단순 평균 코사인 / avgw: 단락 쌍 코사인의 (토큰 가중) 평균 = (ΣtᵢVᵢ·ΣtⱼVⱼ)/(TᵢTⱼ)
  flat  none / inv: 자식의 합침 닮음 ≤ 부모 합침 닮음이면 자식을 부모에 펴 넣음(여러 갈래) / d02·d05: 차이 0.02·0.05 이내도 펴기
  leaf  300 / 200 / 0(단락 그대로): '그 크기 이하인 가장 큰 칸'을 잎으로
"""
import sys, heapq
from multiprocessing import get_context
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree"): sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)
import cands as K, improve as IM, phase12 as P12, sandbox as SB, reftest as RT, centertest as CT

def bottomup(V, tk, link="cosw"):
    n = len(tk); w = tk if link != "cosu" else np.ones(n)
    nodes = [{"lo": i, "hi": i, "kids": [], "sim": 1.0} for i in range(n)]
    S = [V[i] * w[i] for i in range(n)]; T = [float(w[i]) for i in range(n)]
    prv = list(range(-1, n - 1)); nxt = list(range(1, n + 1)); alive = [True] * n; ids = list(range(n))
    def sim(i, j):
        if link == "avgw": return float(S[i] @ S[j]) / (T[i] * T[j])
        return float(S[i] @ S[j]) / (np.linalg.norm(S[i]) * np.linalg.norm(S[j]))
    h = [(-sim(i, i + 1), i, i + 1) for i in range(n - 1)]; heapq.heapify(h)
    while h:
        ng, i, j = heapq.heappop(h)
        if not (alive[i] and alive[j]) or nxt[i] != j: continue
        nodes.append({"lo": nodes[ids[i]]["lo"], "hi": nodes[ids[j]]["hi"], "kids": [ids[i], ids[j]], "sim": -ng})
        ids[i] = len(nodes) - 1; S[i] = S[i] + S[j]; T[i] += T[j]; alive[j] = False; nxt[i] = nxt[j]
        if nxt[i] < n: prv[nxt[i]] = i; heapq.heappush(h, (-sim(i, nxt[i]), i, nxt[i]))
        if prv[i] >= 0: heapq.heappush(h, (-sim(prv[i], i), prv[i], i))
    return nodes, ids[0]

def agglom_avg(V, tk, gaps=None, sim_kind="avg", cap=None, floor=None, blocked=None):
    """11-24 ②: 문서 전체에서 가장 닮은 이웃 쌍 하나씩 합치기(평균 연결 = 두 조각 문장 쌍 유사도의 토큰 가중 평균). 약한 연결(경계)은 가장 늦게 합쳐짐. 이진 트리."""
    import heapq
    n = len(tk); nodes = [{"lo": i, "hi": i, "kids": [], "sim": 1.0} for i in range(n)]
    if n == 1: return nodes, 0
    S = [V[i] * tk[i] for i in range(n)]; W = [float(tk[i]) for i in range(n)]
    left = list(range(-1, n - 1)); right = list(range(1, n + 1)); right[-1] = -1; node_of = list(range(n)); alive = [True] * n; ver = [0] * n
    if sim_kind == "cos":                                         # 11-24: 평균 벡터 코사인(현재 라운드와 같은 유사도)
        sim = lambda a, b: float(S[a] @ S[b]) / (np.linalg.norm(S[a]) * np.linalg.norm(S[b]) + 1e-12)  # noqa: E731
    else:
        sim = lambda a, b: float(S[a] @ S[b]) / (W[a] * W[b])  # noqa: E731
    h = [(-sim(i, i + 1), i, i + 1, 0, 0) for i in range(n - 1)]; heapq.heapify(h)
    while h:
        ns, a, b, va, vb = heapq.heappop(h)
        if not (alive[a] and alive[b]) or ver[a] != va or ver[b] != vb or right[a] != b: continue
        if cap is not None and W[a] + W[b] > cap: continue                   # 11-24 후보 1: 합치면 cap을 넘는 쌍은 건너뜀
        if floor is not None and -ns < floor: continue                       # 11-24 방법 1: 기준보다 약한 연결은 경계로 남김
        if blocked is not None and nodes[node_of[a]]["hi"] in blocked: continue   # 11-24 G1·G2: 경계로 남길 틈은 넘지 않음
        if gaps is not None: gaps[nodes[node_of[a]]["hi"]] = -ns          # 틈(a 끝 | b 시작)의 경계 강도
        nodes.append({"lo": nodes[node_of[a]]["lo"], "hi": nodes[node_of[b]]["hi"], "kids": [node_of[a], node_of[b]], "sim": -ns})
        S[a] = S[a] + S[b]; W[a] += W[b]; node_of[a] = len(nodes) - 1; alive[b] = False; ver[a] += 1
        right[a] = right[b]
        if right[a] != -1: left[right[a]] = a
        for x, y in ((left[a], a), (a, right[a])):
            if x != -1 and y != -1: heapq.heappush(h, (-sim(x, y), x, y, ver[x], ver[y]))
    return nodes, len(nodes) - 1


def gap_strength(V, tk):
    """11-24 경계 강도: ②(강한 연결부터 하나씩, 평균 연결)를 끝까지 돌리며 틈 j(단위 j | j+1)가 합쳐지는 순간의 유사도. 길이 n-1."""
    G = np.full(len(tk) - 1, np.nan); agglom_avg(V, tk, G); assert not np.isnan(G).any(); return G


def bstr_leaf(V, tk, cap):
    """11-24 경계 강도 수정판: 잎 = 강한 틈부터 붙인 트리(②)에서 cap 이하인 가장 큰 덩어리, 잎 위 = 잎 사이 틈의 경계 강도로 라운드.
    → (잎 단위 구간, 위 칸 자식 참조) = cands.cut과 같은 형식."""
    import cands as K
    n = len(tk)
    if n == 1: return [(0, 0)], []
    G = np.full(n - 1, np.nan); anodes, aroot = agglom_avg(V, tk, G)
    leaves, _ = K.cut(anodes, aroot, np.asarray(tk).astype(int), cap)
    leaves = sorted(leaves); seg = [("L", i) for i in range(len(leaves))]; hi = [b for _, b in leaves]; inner = []
    while len(seg) > 1:
        m = len(seg); adj = np.array([G[hi[i]] for i in range(m - 1)])
        best = []
        for i in range(m):
            l = adj[i - 1] if i > 0 else -9; r = adj[i] if i < m - 1 else -9
            best.append(i - 1 if l > r else i + 1)
        link = [best[i] == i + 1 or best[i + 1] == i for i in range(m - 1)]
        if not any(link): link[int(np.argmax(adj))] = True
        ns, nh, i = [], [], 0
        while i < m:
            j = i
            while j < m - 1 and link[j]: j += 1
            if j == i: ns.append(seg[i]); nh.append(hi[i])
            else: inner.append(seg[i:j + 1]); ns.append(("I", len(inner) - 1)); nh.append(hi[j])
            i = j + 1
        seg, hi = ns, nh
    return leaves, inner


def leaf_then_rounds(V, tk, cap, leaf_sim="cos", orphan=False):
    """11-24 제안: 잎 = 강한 연결부터 하나씩 합친 트리에서 cap 이하 가장 큰 덩어리(전역 순서), 위 = 잎들 위에서 현재 라운드(평균 벡터 코사인).
    → (잎 단위 구간, 위 칸 자식 참조) = cands.cut 형식."""
    import cands as K
    n = len(tk)
    if n == 1: return [(0, 0)], []
    if leaf_sim in ("avg3A", "avg3B"):                                       # 후보 3: 정확한 경계 뒤 작은 잎 정리
        lv, inner = leaf_then_rounds(V, tk, cap, "avg"); return tidy_leaves(lv, inner, V, tk, cap, leaf_sim[3:])
    glob_up = leaf_sim == "g1all"; up_agg = None; up_seq = leaf_sim == "g1seq"
    if up_seq: leaf_sim = "g1"
    if glob_up: leaf_sim = "g1"
    if leaf_sim.startswith("g1agg"):                                         # 11-25 G1 잎 + 위도 강한 연결부터(g1agg_<avg|cos>_<median|kids|all>)
        _, k1, k2 = leaf_sim.split("_"); up_agg = (k1, k2); leaf_sim = "g1"
    deep = leaf_sim == "g1d"
    if deep: leaf_sim = "g1"
    if leaf_sim in ("g1", "g2"):                                             # 11-24 G1·G2: 경계 수 = 골짜기 수(라운드 1이 자르는 자리), 숫자 없음
        adj = np.einsum("ij,ij->i", V[:-1], V[1:]); m = len(adj)
        val = [j for j in range(m) if j > 0 and adj[j - 1] > adj[j] and j < m - 1 and adj[j] <= adj[j + 1]]   # 라운드 1과 같은 판정(양쪽이 바깥을 가리킴)
        if deep:                                                             # 11-25 G1-2: 골짜기 중 양옆 골짜기보다 깊은 것의 개수(라운드 2가 자르는 개수)
            va = [adj[j] for j in val]; val = [val[t] for t in range(len(val)) if t > 0 and va[t - 1] > va[t] and t < len(val) - 1 and va[t] <= va[t + 1]]
        blocked = set(val) if leaf_sim == "g2" else set(np.argsort(adj, kind="stable")[:len(val)].tolist())   # G2 = 골짜기 자리, G1 = 전체에서 가장 약한 같은 개수
        an, _ = agglom_avg(V, tk, None, "avg", cap, None, blocked); used = set(k for nd in an for k in nd["kids"])
        leaves = sorted((nd["lo"], nd["hi"]) for v, nd in enumerate(an) if v not in used)
        if up_agg: return agg_flat_over(leaves, V, tk, up_agg[0], up_agg[1])
        if up_seq: return _seq_over(leaves, V, tk)
        return _rounds_global(leaves, V, tk) if glob_up else _rounds_over(leaves, V, tk)
    if leaf_sim == "avgcap" or leaf_sim.startswith("fill"):                 # 후보 1 / 방법 1(fill<q>): 넘는 합침은 건너뛰고, 남은 덩어리 = 잎
        floor = None
        if leaf_sim.startswith("fill"):
            q = float(leaf_sim[4:]); adj = np.einsum("ij,ij->i", V[:-1], V[1:]); floor = float(np.quantile(adj, q)) if q > 0 else None
        an, _ = agglom_avg(V, tk, None, "avg", cap, floor); used = set(k for nd in an for k in nd["kids"])
        leaves = sorted((nd["lo"], nd["hi"]) for v, nd in enumerate(an) if v not in used)
    else:
        an, ar = agglom_avg(V, tk, None, leaf_sim); leaves, _ = K.cut(an, ar, np.asarray(tk).astype(int), cap); leaves = sorted(leaves)
    return _rounds_over(leaves, V, tk, orphan)


def _rounds_global(leaves, V, tk):
    """11-25 G1을 모든 단계에: 단계마다 조각 사이 평균 벡터 코사인을 다시 계산하고,
    자를 개수 = 라운드가 자를 개수(골짜기 수), 자를 위치 = 그 단계에서 가장 약한 연결. 나머지는 합침."""
    seg = [("L", i) for i in range(len(leaves))]; Ssum = [(V[a:b + 1] * tk[a:b + 1, None]).sum(0) for a, b in leaves]; inner = []
    while len(seg) > 1:
        m = len(seg); U = np.array([x / np.linalg.norm(x) for x in Ssum]); adj = np.einsum("ij,ij->i", U[:-1], U[1:])
        best = []
        for i in range(m):
            l = adj[i - 1] if i > 0 else -9; r = adj[i] if i < m - 1 else -9
            best.append(i - 1 if l > r else i + 1)
        k = sum(1 for i in range(m - 1) if not (best[i] == i + 1 or best[i + 1] == i))   # 라운드가 자를 개수
        cut = set(np.argsort(adj, kind="stable")[:k].tolist()); link = [i not in cut for i in range(m - 1)]
        if not any(link): link[int(np.argmax(adj))] = True
        ns, nS, i = [], [], 0
        while i < m:
            j = i
            while j < m - 1 and link[j]: j += 1
            if j == i: ns.append(seg[i]); nS.append(Ssum[i])
            else: inner.append(seg[i:j + 1]); ns.append(("I", len(inner) - 1)); nS.append(sum(Ssum[i:j + 1]))
            i = j + 1
        seg, Ssum = ns, nS
    return leaves, inner


def _rounds_over(leaves, V, tk, orphan=False):
    """잎들 위에서 현재 라운드(평균 벡터 코사인). orphan = 2-B."""
    seg = [[("L", i)] for i in range(len(leaves))]; Ssum = [(V[a:b + 1] * tk[a:b + 1, None]).sum(0) for a, b in leaves]; inner = []
    if orphan and len(leaves) > 1:                                          # 2-B: 혼자 남은 문장(한 단위 잎)은 더 닮은 이웃 잎과 한 묶음으로 시작
        U0 = np.array([x / np.linalg.norm(x) for x in Ssum]); tgt = {}
        for i, (a, b) in enumerate(leaves):
            if a != b: continue
            l = float(U0[i] @ U0[i - 1]) if i > 0 else -9; r = float(U0[i] @ U0[i + 1]) if i < len(leaves) - 1 else -9
            tgt[i] = i - 1 if l > r else i + 1
        grp = list(range(len(leaves)))
        def root(i):
            while grp[i] != i: i = grp[i]
            return i
        for i, j in tgt.items():
            a_, b_ = root(i), root(j); grp[max(a_, b_)] = min(a_, b_)
        ns, nS = [], []
        for i in range(len(leaves)):
            if ns and root(i) == root(i - 1): ns[-1] = ns[-1] + seg[i]; nS[-1] = nS[-1] + Ssum[i]
            else: ns.append(list(seg[i])); nS.append(Ssum[i])
        seg, Ssum = ns, nS
    while len(seg) > 1:
        m = len(seg); U = np.array([x / np.linalg.norm(x) for x in Ssum]); adj = np.einsum("ij,ij->i", U[:-1], U[1:])
        best = []
        for i in range(m):
            l = adj[i - 1] if i > 0 else -9; r = adj[i] if i < m - 1 else -9
            best.append(i - 1 if l > r else i + 1)
        link = [best[i] == i + 1 or best[i + 1] == i for i in range(m - 1)]
        if not any(link): link[int(np.argmax(adj))] = True
        ns, nS, i = [], [], 0
        while i < m:
            j = i
            while j < m - 1 and link[j]: j += 1
            if j == i: ns.append(seg[i]); nS.append(Ssum[i])
            else:
                kids = [r for g in seg[i:j + 1] for r in g]          # 2-B 묶음은 칸이 아니라 라운드 단위 → 자식으로 펼침
                inner.append(kids); ns.append([("I", len(inner) - 1)]); nS.append(sum(Ssum[i:j + 1]))
            i = j + 1
        seg, Ssum = ns, nS
    if len(seg[0]) > 1: inner.append(seg[0])
    return leaves, inner


def rounds(V, tk, mode="ptr"):
    """라운드 방식: ptr = 각 조각이 더 닮은 이웃을 가리키고 이어진 조각들을 한꺼번에 합침(경계 = 이웃 유사도의 극소점),
    rnn = 서로 가장 닮았다고 고른 쌍만 합침. 라운드 하나 = 트리 한 단계."""
    if mode == "agg_avg":
        return agglom_avg(V, tk)
    n = len(tk); nodes = [{"lo": i, "hi": i, "kids": [], "sim": 1.0} for i in range(n)]
    seg = list(range(n)); Ssum = [V[i] * tk[i] for i in range(n)]; Wsum = [float(tk[i]) for i in range(n)]
    glob = mode == "gstr"
    G = gap_strength(V, tk) if mode in ("bstr", "gstr") and n > 1 else None   # 11-24: 기준 = 경계 강도, 합치는 방식 = 라운드 그대로
    cons = None
    if mode == "rcon" and n > 2:                                         # 11-25 라운드 + 경계 제약: G1과 같은 '가장 약한 골짜기 수만큼' 틈을 먼저 경계로 표시
        a0 = np.einsum("ij,ij->i", V[:-1], V[1:]); mm = len(a0)
        k0 = sum(1 for j in range(1, mm - 1) if a0[j - 1] > a0[j] and a0[j] <= a0[j + 1])
        cons = set(np.argsort(a0, kind="stable")[:k0].tolist())
    if mode == "rcon": mode = "ptr"
    avg = mode == "ptr_avg"; mode = "ptr" if (avg or mode in ("bstr", "gstr")) else mode      # 11-24 ①: 평균 연결(문장 쌍 유사도 평균, 길이 편향 없음)
    while len(seg) > 1:
        m = len(seg)
        if G is not None:                                     # 11-24 경계 강도 라운드: 현재 조각 사이 틈의 경계 강도(고정값)
            adj = np.array([G[nodes[seg[i]]["hi"]] for i in range(m - 1)])
        elif avg:
            adj = np.array([float(Ssum[i] @ Ssum[i + 1]) / (Wsum[i] * Wsum[i + 1]) for i in range(m - 1)])
        else:
            U = np.array([x / np.linalg.norm(x) for x in Ssum])
            adj = np.einsum("ij,ij->i", U[:-1], U[1:])            # adj[i] = 조각 i, i+1 유사도
        best = []
        for i in range(m):
            l = adj[i - 1] if i > 0 else -9; r = adj[i] if i < m - 1 else -9
            best.append(i - 1 if l > r else i + 1)
        link = [False] * (m - 1)                              # link[i]: 조각 i와 i+1을 합침
        for i in range(m - 1):
            if mode == "ptr": link[i] = best[i] == i + 1 or best[i + 1] == i
            else: link[i] = best[i] == i + 1 and best[i + 1] == i
        if glob:                                              # 11-24 전역 라운드: 자르는 개수 = 골짜기 수(라운드 그대로), 자르는 위치 = 전체에서 가장 약한 틈
            k = sum(not x for x in link); cut = set(np.argsort(adj, kind="stable")[:k].tolist())
            link = [i not in cut for i in range(m - 1)]
        if cons:                                                             # 표시한 경계는 넘지 않음 — 넘지 않고 합칠 곳이 하나도 없으면 제약을 풂
            ok = [link[i] and nodes[seg[i]]["hi"] not in cons for i in range(m - 1)]
            if any(ok): link = ok
            else: cons = None
        if not any(link): link[int(np.argmax(adj))] = True
        new_seg, new_sum, new_w, i = [], [], [], 0
        while i < m:
            j = i
            while j < m - 1 and link[j]: j += 1
            if j == i: new_seg.append(seg[i]); new_sum.append(Ssum[i]); new_w.append(Wsum[i])
            else:
                kids = seg[i:j + 1]; sim = float(np.min(adj[i:j]))
                nodes.append({"lo": nodes[kids[0]]["lo"], "hi": nodes[kids[-1]]["hi"], "kids": kids, "sim": sim})
                new_seg.append(len(nodes) - 1); new_sum.append(sum(Ssum[i:j + 1])); new_w.append(sum(Wsum[i:j + 1]))
            i = j + 1
        seg, Ssum, Wsum = new_seg, new_sum, new_w
    return nodes, seg[0]

def pair_then_rounds(V, tk, cap):
    """아래: 한 쌍씩 코사인 묶기로 cap 토큰 이하 덩어리 / 위: 덩어리들을 라운드 방식으로 묶기."""
    bn, br = bottomup(V, tk, "cosw"); pieces, _ = K.cut(bn, br, tk.astype(int), cap)
    Pv = np.array([(V[a:b + 1] * tk[a:b + 1, None]).sum(0) for a, b in pieces]); Pv /= np.linalg.norm(Pv, axis=1, keepdims=True)
    Pt = np.array([tk[a:b + 1].sum() for a, b in pieces])
    rn, rr = rounds(Pv, Pt, "ptr")
    # 덩어리 안의 원래 세부 구조(한 쌍씩 트리)를 잎 아래로 이어 붙임
    out = []; mapping = {}
    def copy_sub(v):
        nd = bn[v]; kids = [copy_sub(k) for k in nd["kids"]]
        out.append({"lo": nd["lo"], "hi": nd["hi"], "kids": kids, "sim": nd["sim"]}); return len(out) - 1
    def find_node(a, b):
        stack = [br]
        while stack:
            v = stack.pop()
            if bn[v]["lo"] == a and bn[v]["hi"] == b: return v
            stack += [k for k in bn[v]["kids"] if bn[k]["lo"] <= a and b <= bn[k]["hi"]]
        return None
    piece_root = []
    for a, b in pieces:
        v = find_node(a, b); piece_root.append(copy_sub(v) if v is not None else (out.append({"lo": a, "hi": b, "kids": [], "sim": 1.0}) or len(out) - 1))
    def conv(v):
        nd = rn[v]
        if not nd["kids"]: return piece_root[nd["lo"]]
        kids = [conv(k) for k in nd["kids"]]
        out.append({"lo": pieces[nd["lo"]][0], "hi": pieces[nd["hi"]][1], "kids": kids, "sim": nd["sim"]}); return len(out) - 1
    return out, conv(rr)

def flatten(nodes, root, delta):
    """자식이 부모와 같은(또는 더 낮은) 수준에서 합쳐졌으면 자식의 자식들을 부모로 올림."""
    def rec(v):
        nd = nodes[v]; out = []
        for k in nd["kids"]:
            rec(k)
            if nodes[k]["kids"] and nodes[k]["sim"] <= nd["sim"] + delta: out += nodes[k]["kids"]
            else: out.append(k)
        nd["kids"] = sorted(out, key=lambda k: nodes[k]["lo"])
    rec(root); return nodes, root

CFG = {"기준(지금)": None,
       "cosw": ("cosw", None, 300), "cosu": ("cosu", None, 300), "avgw": ("avgw", None, 300),
       "cosw_inv": ("cosw", 0.0, 300), "cosw_d02": ("cosw", 0.02, 300), "cosw_d05": ("cosw", 0.05, 300),
       "cosw_L200": ("cosw", None, 200), "cosw_L0": ("cosw", None, 0),
       "avgw_inv": ("avgw", 0.0, 300), "cosw_inv_L200": ("cosw", 0.0, 200),
       "round_ptr": ("ptr", None, 300), "round_rnn": ("rnn", None, 300), "round_ptr_L200": ("ptr", None, 200), "round_ptr_L0": ("ptr", None, 0),
       "pair100_round_L200": ("pr100", None, 200), "pair150_round_L200": ("pr150", None, 200), "pair100_round_L300": ("pr100", None, 300),
       "pair150_round_L300": ("pr150", None, 300), "pair100_round_L0": ("pr100", None, 0)}

def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode
    from rag import chunks as C
    from bench import data as D
    names = sys.argv[1:] or list(CFG)
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct"); memo = C.memo_encode(make_encode(load_embedder()))
    docs0, texts, units, _ = SB.load()
    docs = [next(d for d in units if d.startswith(w) and units[d][0]) for w in RT.REF]
    _, qas_all = D.load("hicbench"); qas = [q for q in qas_all if q["_id"] in set(docs)]
    Q = np.asarray(memo([q["input"].lower() for q in qas]), np.float32)
    RT.SCORES = {"path433": (0.4, 0.3, 0.3), "sz433": (0.4, 0.3, 0.3)}; RT.GATES = ["m05"]
    rows = {}
    for name in names:
        per = {}; acc = []; rng = np.random.default_rng(0); P = R = NP = NR = 0
        od = HERE / "out/bu_lab" / name; od.mkdir(parents=True, exist_ok=True)
        for d in docs:
            us = units[d][0]; V = units[d][1].astype(np.float64); tk = np.array([u["tok"] for u in us]); hd = SB.heads_of(docs0[d], us); H = {h for h in hd if h > 0}
            if CFG[name] is None:
                nodes, root = CT.build(V, tk, False, 300, True); leaf = 300
            else:
                link, delta, leaf = CFG[name]
                if link.startswith("pr"): nodes, root = pair_then_rounds(V, tk.astype(float), int(link[2:]))
                else: nodes, root = rounds(V, tk.astype(float), link) if link in ("ptr", "rnn") else bottomup(V, tk.astype(float), link)
                if delta is not None: nodes, root = flatten(nodes, root, delta)
            lv, inner = K.cut(nodes, root, tk, leaf); per[d] = (us, lv, inner)
            at, ious, lm, sz = IM.proxies(us, tk, lv, inner, P12.gold_info(docs0[d], us), rng)
            tn, r = IM.to_tree(lv, inner, len(us)); pred = {nd["lo"] for nd in tn if nd["lo"] > 0}
            P += sum(any(abs(x - h) <= 1 for h in H) for x in pred); NP += len(pred); R += sum(any(abs(x - h) <= 1 for x in pred) for h in H); NR += len(H)
            depthv = []
            def dep(v, k):
                depthv.append(k)
                for c in tn[v]["kids"]: dep(c, k + 1)
            dep(r, 0)
            acc.append((np.mean(sz), len(inner), 100 * at, 100 * np.mean(np.array(ious) >= .8), 100 * np.mean([any(lo < h <= hi for h in hd) for lo, hi in lv]), lm,
                        np.mean([len(nd["kids"]) for nd in tn if nd["kids"]]), max(depthv)))
            (od / f"{d[:40]}.txt").write_text("\n".join(["== 실제 목차 ==", *SB.gold_toc(texts[d], us, tk, hd), "", f"== 트리({name}) ==", *SB.draw(texts[d], us, tk, tn, r, hd)]), encoding="utf-8")
        f, lt = K.make_forest({d: texts[d] for d in docs}, per, memo, llama)
        RT.W_[name] = {"f": f, "texts": lt, "texts_all": texts, "qas": qas, "Q": Q, "llama": llama, "ltok": np.array([f.nodes[i]["tok"] for i in range(f.n)], float), "gain": {}, "gmed": {d: 0 for d in docs}}
        pr, rc = P / max(NP, 1), R / max(NR, 1); rows[name] = (np.mean(acc, 0), 200 * pr * rc / max(pr + rc, 1e-9))
    res = {}; chunks = [list(range(i, len(qas), 6)) for i in range(6)]
    with get_context("fork").Pool(16) as pool:
        for cfg, out in pool.imap_unordered(RT._work, [(c, ch) for c in RT.W_ for ch in chunks]):
            for key, vals in out.items(): res.setdefault(cfg, {}).setdefault(key, []).extend(vals)
    print("| 변형 | 잎 평균 | 칸당 자식 | 최대 깊이 | 실제 절 IoU≥0.8 | 제목=잎 시작 | 섞인 잎 | 계층 일치 | ±1줄 F1 | 검색 부모 경로 | 검색 크기 기준 경로 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for name, (m, f1) in rows.items():
        e = [100 * np.mean([v for _, v in res[name][f"path433|m05|{B}"]]) for B in (4096, 2048, 1024)]
        z = [100 * np.mean([v for _, v in res[name][f"sz433|m05|{B}"]]) for B in (4096, 2048, 1024)]
        print(f"| {name} | {m[0]:.0f} | {m[6]:.1f} | {m[7]:.0f} | {m[3]:.0f}% | {m[2]:.0f}% | {m[4]:.0f}% | {m[5]:.1f} | {f1:.0f} | {e[0]:.1f}/{e[1]:.1f}/{e[2]:.1f} ({np.mean(e):.1f}) | {z[0]:.1f}/{z[1]:.1f}/{z[2]:.1f} ({np.mean(z):.1f}) |")

if __name__ == "__main__":
    main()


def tidy(nodes, root, tk, V, cap=200, minsz=50):
    """라운드 트리 → 잎(cap 이하 가장 큰 칸) → minsz 미만 잎은 같은 부모 안에서 더 닮은 바로 옆 잎과 합침."""
    lv, inner = K.cut(nodes, root, tk.astype(int), cap)
    tn, r = IM.to_tree(lv, inner, len(tk))
    par = {}
    for v, nd in enumerate(tn):
        for k in nd["kids"]: par[k] = v
    def edge_leaf(v, left):
        while tn[v]["kids"]: v = tn[v]["kids"][0 if left else -1]
        return v
    def vec(v):
        a, b = tn[v]["lo"], tn[v]["hi"] + 1; x = (V[a:b] * tk[a:b, None]).sum(0); return x / max(np.linalg.norm(x), 1e-12)
    cs = np.concatenate([[0], np.cumsum(tk)]); tok = lambda v: cs[tn[v]["hi"] + 1] - cs[tn[v]["lo"]]  # noqa: E731
    changed = True
    while changed:
        changed = False
        for x in sorted([v for v, nd in enumerate(tn) if not nd["kids"] and v in par], key=tok):
            if tok(x) >= minsz or x not in par: continue
            p = par[x]; sib = tn[p]["kids"]; i = sib.index(x); cands = []
            if i > 0: cands.append(edge_leaf(sib[i - 1], left=False))
            if i < len(sib) - 1: cands.append(edge_leaf(sib[i + 1], left=True))
            if not cands: continue
            y = max(cands, key=lambda c: float(vec(c) @ vec(x)))
            tn[y]["lo"] = min(tn[y]["lo"], tn[x]["lo"]); tn[y]["hi"] = max(tn[y]["hi"], tn[x]["hi"])
            u = par.get(y)
            while u is not None:                                     # 조상 범위 갱신
                tn[u]["lo"] = min(tn[u]["lo"], tn[x]["lo"]); tn[u]["hi"] = max(tn[u]["hi"], tn[x]["hi"]); u = par.get(u)
            sib.remove(x); del par[x]; changed = True; break
    return K.cut(tn, r, tk.astype(int), 0)


def rounds_then_se(V, tk, cap):
    """아래: 라운드 묶기로 cap 이하 덩어리(잎) / 위: 덩어리를 단위로 구조 엔트로피 재귀(끝까지)."""
    rn, rr = rounds(V, tk, "ptr"); pieces, _ = K.cut(rn, rr, tk.astype(int), cap)
    Pv = np.array([(V[a:b + 1] * tk[a:b + 1, None]).sum(0) for a, b in pieces]); Pv /= np.linalg.norm(Pv, axis=1, keepdims=True)
    Pt = np.array([tk[a:b + 1].sum() for a, b in pieces])
    pn, pr = CT.build(Pv, Pt.astype(int), False, 0, True)
    return [{"lo": pieces[nd["lo"]][0], "hi": pieces[nd["hi"]][1], "kids": nd["kids"]} for nd in pn], pr


# ---------- 11-24 후보 3: 정확한 경계(강한 연결 잎 + 라운드) 뒤 작은 잎 정리 ----------
def _nest(lv, inner):
    """(잎 구간, 위 칸 참조) → 중첩 구조: ['L', a, b] 또는 ['N', [자식…]]."""
    memo = {}
    def mk(r):
        if r[0] == "L": a, b = lv[r[1]]; return ["L", a, b]
        if r[1] not in memo: memo[r[1]] = ["N", [mk(x) for x in inner[r[1]]]]
        return memo[r[1]]
    return mk(("I", len(inner) - 1)) if inner else ["L", lv[0][0], lv[0][1]]


def _flat(t):
    """중첩 구조 → (잎 구간, 위 칸 참조). 자식이 하나뿐인 칸은 건너뜀."""
    lv, inner = [], []
    def emit(x):
        if x[0] == "L": lv.append((x[1], x[2])); return ("L", len(lv) - 1)
        ch = [emit(c) for c in x[1]]
        if len(ch) == 1: return ch[0]
        inner.append(ch); return ("I", len(inner) - 1)
    emit(t); return lv, inner


def tidy_leaves(lv, inner, V, tk, cap, kind):
    """3A = 같은 부모 안의 이웃 잎끼리 더 닮은 쌍부터 cap 이하로 합침(부모가 다르면 안 합침).
    3B = 한 문장짜리 잎만 양옆 중 더 닮은 이웃 잎에 붙임(cap 이하일 때)."""
    S = lambda a, b: (V[a:b + 1] * tk[a:b + 1, None]).sum(0)  # noqa: E731
    cos = lambda x, y: float(x @ y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12)  # noqa: E731
    T = lambda a, b: float(tk[a:b + 1].sum())  # noqa: E731
    t = _nest(lv, inner)
    if kind == "3A":
        def walk(x):
            if x[0] == "L": return
            ch = x[1]
            while True:
                best = None
                for i in range(len(ch) - 1):
                    a, b = ch[i], ch[i + 1]
                    if a[0] == "L" and b[0] == "L" and T(a[1], b[2]) <= cap:
                        s = cos(S(a[1], a[2]), S(b[1], b[2]))
                        if best is None or s > best[0]: best = (s, i)
                if best is None: break
                i = best[1]; ch[i:i + 2] = [["L", ch[i][1], ch[i + 1][2]]]
            for c in ch: walk(c)
        walk(t)
        if t[0] == "N" and len(t[1]) == 1: t = t[1][0]
    else:
        leaves = []                                                   # (잎 객체, 부모 자식 목록)
        def col(x, par):
            if x[0] == "L": leaves.append((x, par)); return
            for c in x[1]: col(c, x[1])
        col(t, None); leaves.sort(key=lambda z: z[0][1])
        alive = [True] * len(leaves)
        cand = []
        for i, (x, _) in enumerate(leaves):
            if x[1] != x[2]: continue
            nb = [j for j in (i - 1, i + 1) if 0 <= j < len(leaves)]
            j = max(nb, key=lambda j: cos(S(x[1], x[2]), S(leaves[j][0][1], leaves[j][0][2]))) if nb else None
            if j is not None: cand.append((cos(S(x[1], x[2]), S(leaves[j][0][1], leaves[j][0][2])), i, j))
        for _, i, j in sorted(cand, reverse=True):                   # 더 확실한(닮은) 것부터
            if not (alive[i] and alive[j]): continue
            (xi, pi), (xj, pj) = leaves[i], leaves[j]
            if leaves[i][0][1] != leaves[i][0][2] or T(min(xi[1], xj[1]), max(xi[2], xj[2])) > cap: continue
            xj[1], xj[2] = min(xi[1], xj[1]), max(xi[2], xj[2])      # 이웃 잎이 혼자 남은 문장을 품음(이웃의 부모 아래)
            pi.remove(xi); alive[i] = False
        def clean(x):
            if x[0] == "L": return x
            x[1] = [clean(c) for c in x[1]]
            return x[1][0] if len(x[1]) == 1 else x
        t = clean(t)
    return _flat(t)


# ---------- 11-25 agg 트리 펴기: 절 칸은 남기고 사슬 중간 칸만 없앰 ----------
def agg_flat(V, tk, cap, sim_kind="avg", rule="median"):
    """강한 연결부터 하나씩 합친 이진 트리(전역 순서) → 잎 = cap 이하 가장 큰 칸.
    잎 위 칸 중 '버틴 정도 = 자기 합침 강도 − 부모 합침 강도'가 문서 안 중앙값보다 작은 칸은 펴서(자식을 부모에 직접) 없앰.
    → (잎 단위 구간, 위 칸 자식 참조)."""
    import cands as K
    n = len(tk)
    if n == 1: return [(0, 0)], []
    nodes, root = agglom_avg(V, tk, None, sim_kind)
    par = {}
    for v, nd in enumerate(nodes):
        for c in nd["kids"]: par[c] = v
    cs = np.concatenate([[0.0], np.cumsum(tk)]); T = lambda v: cs[nodes[v]["hi"] + 1] - cs[nodes[v]["lo"]]  # noqa: E731
    isleaf = {}
    def mark(v):                                                         # 잎 = cap 이하 가장 큰 칸
        if T(v) <= cap or not nodes[v]["kids"]: isleaf[v] = True; return
        for c in nodes[v]["kids"]: mark(c)
    mark(root)
    above = [v for v in range(len(nodes)) if v not in isleaf and v != root and _is_above(v, par, isleaf)]
    pers = {v: nodes[v]["sim"] - nodes[par[v]]["sim"] for v in above}
    thr = float(np.median(list(pers.values()))) if pers else 0.0
    if rule == "median": keep = {v for v, p in pers.items() if p >= thr}
    elif rule == "parent":                                               # R2: 부모보다 덜 버티면 펴기(부모가 뿌리면 남김)
        keep = {v for v, p in pers.items() if par[v] not in pers or p >= pers[par[v]]}
    elif rule == "kids":                                                 # R4: 자기 하위 칸(잎 위 칸)들보다 더 버텨야 남김
        keep = {v for v, p in pers.items() if all(p >= pers[c] for c in nodes[v]["kids"] if c in pers)}
    else: keep = set(pers)
    lv, inner = [], []
    def emit(v):
        if v in isleaf: lv.append((nodes[v]["lo"], nodes[v]["hi"])); return [("L", len(lv) - 1)]
        refs = [r for c in nodes[v]["kids"] for r in emit(c)]
        if v == root or v in keep:
            inner.append(refs); return [("I", len(inner) - 1)]
        return refs                                                      # 편 칸: 자식들을 그대로 위로 넘김
    out = emit(root)
    if not inner: return lv, []
    return lv, inner


def _is_above(v, par, isleaf):
    """v가 어떤 잎보다 위(잎의 조상)인지 = v 자신이 잎이 아니고 잎 안쪽도 아님."""
    u = v
    while u in par:
        u = par[u]
        if u in isleaf: return False
    return True


def agg_flat_over(leaves, V, tk, sim_kind="avg", rule="median"):
    """11-25 이미 정한 잎들 위에서 강한 연결부터 하나씩 묶고(이진), 버틴 정도로 사슬 중간 칸을 펴서 넓힘."""
    m = len(leaves)
    if m == 1: return leaves, []
    W = np.array([tk[a:b + 1].sum() for a, b in leaves], float); S = np.array([(V[a:b + 1] * tk[a:b + 1, None]).sum(0) for a, b in leaves])
    nodes, root = agglom_avg(S / W[:, None], W, None, sim_kind)          # 잎 하나 = 단위 하나(합 벡터·토큰 무게 그대로)
    par = {c: v for v, nd in enumerate(nodes) for c in nd["kids"]}
    pers = {v: nodes[v]["sim"] - nodes[par[v]]["sim"] for v in range(m, len(nodes)) if v != root}
    thr = float(np.median(list(pers.values()))) if pers else 0.0
    if rule == "median": keep = {v for v, p in pers.items() if p >= thr}
    elif rule == "kids": keep = {v for v, p in pers.items() if all(p >= pers[c] for c in nodes[v]["kids"] if c in pers)}
    else: keep = set(pers)
    inner = []
    def emit(v):
        if v < m: return [("L", v)]
        refs = [r for c in nodes[v]["kids"] for r in emit(c)]
        if v == root or v in keep: inner.append(refs); return [("I", len(inner) - 1)]
        return refs
    emit(root)
    return leaves, inner


# ---------- 11-25 순서대로 읽으며 묶기(LumberChunker의 임베딩판) ----------
def _seq_level(Ssum):
    """한 단계: 앞에서부터, 다음 조각 x가 지금 묶음 중심과 바로 뒤 조각 y 중 더 닮은 쪽을 따름(지금 묶음이면 붙임, y면 새 묶음).
    마지막 조각은 지금 묶음에 붙임. 하나도 안 붙으면 가장 닮은 이웃 쌍을 붙임. → 묶음 경계 목록(link[i] = i와 i+1을 붙임)."""
    m = len(Ssum); U = [x / np.linalg.norm(x) for x in Ssum]; link = [False] * (m - 1); G = Ssum[0].copy()
    for i in range(1, m):
        g = G / np.linalg.norm(G); to_group = float(U[i] @ g); to_next = float(U[i] @ U[i + 1]) if i < m - 1 else -9
        if to_group >= to_next: link[i - 1] = True; G = G + Ssum[i]
        else: G = Ssum[i].copy()
    if not any(link):
        adj = [float(U[i] @ U[i + 1]) for i in range(m - 1)]; link[int(np.argmax(adj))] = True
    return link


def seq_tree(V, tk):
    """문장부터 끝까지 '순서대로 읽으며 묶기'를 반복한 트리 → (nodes, root)(rounds와 같은 형식)."""
    n = len(tk); nodes = [{"lo": i, "hi": i, "kids": [], "sim": 1.0} for i in range(n)]
    seg = list(range(n)); Ssum = [V[i] * tk[i] for i in range(n)]
    while len(seg) > 1:
        link = _seq_level(Ssum); m = len(seg); ns, nS, i = [], [], 0
        while i < m:
            j = i
            while j < m - 1 and link[j]: j += 1
            if j == i: ns.append(seg[i]); nS.append(Ssum[i])
            else:
                kids = seg[i:j + 1]; nodes.append({"lo": nodes[kids[0]]["lo"], "hi": nodes[kids[-1]]["hi"], "kids": kids, "sim": 0.0}); ns.append(len(nodes) - 1); nS.append(sum(Ssum[i:j + 1]))
            i = j + 1
        seg, Ssum = ns, nS
    return nodes, seg[0]


def _seq_over(leaves, V, tk):
    """정한 잎들 위에서 '순서대로 읽으며 묶기' 반복."""
    seg = [("L", i) for i in range(len(leaves))]; Ssum = [(V[a:b + 1] * tk[a:b + 1, None]).sum(0) for a, b in leaves]; inner = []
    while len(seg) > 1:
        link = _seq_level(Ssum); m = len(seg); ns, nS, i = [], [], 0
        while i < m:
            j = i
            while j < m - 1 and link[j]: j += 1
            if j == i: ns.append(seg[i]); nS.append(Ssum[i])
            else: inner.append(seg[i:j + 1]); ns.append(("I", len(inner) - 1)); nS.append(sum(Ssum[i:j + 1]))
            i = j + 1
        seg, Ssum = ns, nS
    return leaves, inner
