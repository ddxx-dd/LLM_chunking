"""제목 트리 Ward 개선 시험판(tests 전용, 2026-11-12): 판단을 크기와 분리(토큰당 기준) + 상한 + 장끼리 안 합침.

  (가) 기존 λ + 상한 θ:            ΔSSE < λ,                 동적 계획법 벌점 λ
  (나) 토큰당 λ′ + 상한 θ:          ΔSSE < λ′ × (m_A + m_B),  동적 계획법 벌점 λ′ × (그 절의 토큰 수)
       = "합치면 토큰 하나당 흩어짐이 λ′ 넘게 늘어나면 나눈다"(크기와 무관하게 내용 차이로만 판단)
  공통 선택: 맨 위(문서) 수준에서는 장(최상위 절)끼리 합치지 않음(top_merge=False).
src/chunking/tree_ward.py는 그대로 두고 그 함수(단위·트리·Seg·dp_ranges)를 재사용한다.
"""
import math

from chunking import tree_ward as TW


def _dp(a, b, tok, V, lam, cap, so, norm):
    if b <= a:
        return []
    pen = lam * float(tok[a:b].sum()) if norm else lam
    return [TW.Seg(a + i, a + j, tok, V) for i, j in TW.dp_ranges(tok[a:b].tolist(), V[a:b], cap, pen, so[a:b])]


def _merge(segs, lam, cap, so, norm, blocked=frozenset()):
    segs = list(segs)
    while len(segs) > 1:
        best, bk = None, None
        for k in range(len(segs) - 1):
            a, b = segs[k], segs[k + 1]
            if so[b.i] or a.m + b.m > cap or b.i in blocked:
                continue
            d = (a.merged(b).sse - a.sse - b.sse) / (lam * (a.m + b.m) if norm else lam)
            if best is None or d < best:
                best, bk = d, k
        if best is None or best >= 1.0:
            break
        segs[bk:bk + 2] = [segs[bk].merged(segs[bk + 1])]
    return segs


def solve(node, tok, V, lam, cap, so, norm=True, top_merge=False, is_root=True):
    if not node["kids"]:
        return _dp(node["a"], node["b"], tok, V, lam, cap, so, norm)
    segs = _dp(node["a"], node["kids"][0]["a"], tok, V, lam, cap, so, norm)
    for k in node["kids"]:
        segs += solve(k, tok, V, lam, cap, so, norm, top_merge, False)
    blocked = frozenset(k["a"] for k in node["kids"]) if (is_root and not top_merge) else frozenset()
    return _merge(segs, lam, cap, so, norm, blocked)


def segment(state, lam, norm=True, top_merge=False):
    segs = solve(state["root"], state["tok"], state["V"], lam, state["theta"], state["so"], norm, top_merge)
    n = len(state["units"])
    assert segs[0].i == 0 and segs[-1].j == n and all(x.j == y.i for x, y in zip(segs, segs[1:]))
    return segs


def per_token_dispersion(state, i, j):
    """단위 [i, j)의 토큰당 흩어짐 = SSE / M = 1 − ‖평균 벡터‖² (0 = 모두 같은 방향)."""
    s = TW.Seg(i, j, state["tok"], state["V"])
    return s.sse / s.m


LAM_GRID = [10 ** (k / 4 - 3) for k in range(13)]          # 0.001 ~ 1 (토큰당 흩어짐 범위)


# ---------- 2026-11-12 개선판: 토큰당 Ward 합치기만(동적 계획법 없음) ----------
# 합치는 조건  ΔSSE / (m_A + m_B) < τ   (ΔSSE = m_A·m_B/(m_A+m_B)·‖μ_A − μ_B‖²)
#   → 같은 크기 두 조각이면 ‖μ_A − μ_B‖²/4 < τ: 크기와 무관하게 "두 조각 평균 벡터의 차이"로만 판단,
#     한쪽이 아주 작으면 m_A·m_B/(m_A+m_B)² 이 작아 이웃에 붙음(하한 없이).
# 순서: 제목 트리 아래쪽 절부터, 가장 작은 쌍부터(Ward 응집 순서), 합친 크기 ≤ θ, 복사 단위는 청크 맨 앞, 장끼리는 안 합침.

def _units(a, b, tok, V):
    return [TW.Seg(i, i + 1, tok, V) for i in range(a, b)]


def solve_pt(node, tok, V, tau, cap, so, is_root=True):
    if not node["kids"]:
        return _merge(_units(node["a"], node["b"], tok, V), tau, cap, so, True)
    segs = _merge(_units(node["a"], node["kids"][0]["a"], tok, V), tau, cap, so, True)
    for k in node["kids"]:
        segs += solve_pt(k, tok, V, tau, cap, so, False)
    blocked = frozenset(k["a"] for k in node["kids"]) if is_root else frozenset()
    return _merge(segs, tau, cap, so, True, blocked)


def segment_pt(state, tau):
    segs = solve_pt(state["root"], state["tok"], state["V"], tau, state["theta"], state["so"])
    n = len(state["units"])
    assert segs[0].i == 0 and segs[-1].j == n and all(x.j == y.i for x, y in zip(segs, segs[1:]))
    return segs


def segment_a(state, lam):
    """(가) 기존 제목 트리 Ward(동적 계획법 + 합치기, ΔSSE < λ) 그대로, 상한만 state['theta']."""
    return TW.segment(state, lam)


def knee(pts):
    return TW.knee(pts)
