"""semantic_ward: 이웃 제약 Ward 병합 청커(2026-11-06, tests/chunking/cosine_merge.py의 ward 판을 옮김).

배경  Ward(1963) 최소 분산 병합 + 이웃한 군집만 합치는 제약(CONISS, Grimm 1987; adjclust, Ambroise et al. 2019).
      문단을 이웃끼리 아래에서 위로 합쳐 글을 나누는 생각은 Yaari(1997). RAG용으로 바꾼 점: 관측 무게 = 토큰 수
      (Murtagh & Legendre 2014가 정리한 질량 mᵢ 일반형), 끝까지 합쳐 트리를 자르는 대신 크기 상한 θ를 넘는 병합을 금지하고 멈춘다.
단위  semantic_lumber.make_units와 같다(문단; θ를 넘는 문단은 줄 → 문장, 표·수식 문단은 한 단위). 단위마다 따로 인코딩(길이 1 벡터).
병합  단위 하나 = 청크 하나에서 시작. 이웃한 두 청크 A, B 중 합치면 늘어나는 흩어짐(오차 제곱합)
        ΔE(A, B) = m_A·m_B / (m_A + m_B) · ‖μ_A − μ_B‖²    (m = 토큰 수, μ = 단위 벡터의 토큰 가중 평균)
      이 가장 작은 쌍부터 합친다(최소 힙, 합친 뒤 양옆 쌍만 다시 계산, 낡은 후보는 버전 번호로 버림).
      합친 토큰이 θ를 넘는 쌍은 영영 합치지 않는다(청크는 커지기만 함). 합칠 쌍이 없으면 끝.
      동점은 왼쪽 위치가 앞인 쌍 먼저(결정적).
성질  끝난 뒤 이웃한 두 청크를 합치면 반드시 θ를 넘는다(check_maximal) → 크기가 대체로 θ/2~θ. θ를 넘는 청크는 단위 하나짜리뿐.
청크 글: 원문을 단위 시작 위치에서 잘라 낸 부분(semantic_lumber와 같음). 매개변수는 θ 하나(겹침·최소 크기·임계값 없음).
"""
import heapq

import numpy as np

from chunking.semantic_lumber import make_units, unit_starts

THETA = 700


def merge_ranges(tokens, emb, theta=THETA):
    """단위 토큰 수·단위 벡터(길이 1) → 청크 범위 [(i, j)] (j 미포함, 순서대로)."""
    n = len(tokens)
    if n == 0:
        return []
    tokens = [int(t) for t in tokens]
    emb = np.asarray(emb, dtype=np.float64)
    seg = {i: {"s": i, "e": i + 1, "tok": tokens[i], "sum": emb[i] * tokens[i], "ver": 0} for i in range(n)}
    right = {i: (i + 1 if i < n - 1 else None) for i in range(n)}
    left = {i: (i - 1 if i > 0 else None) for i in range(n)}
    heap = []

    def cost(a, b):
        na, nb = seg[a]["tok"], seg[b]["tok"]
        d = seg[a]["sum"] / na - seg[b]["sum"] / nb
        return float(na * nb / (na + nb) * (d @ d))

    def push(a, b):
        if a is None or b is None or seg[a]["tok"] + seg[b]["tok"] > theta:
            return
        heapq.heappush(heap, (cost(a, b), seg[a]["s"], a, b, seg[a]["ver"], seg[b]["ver"]))

    for i in range(n - 1):
        push(i, i + 1)
    while heap:
        _, _, a, b, va, vb = heapq.heappop(heap)
        if a not in seg or b not in seg or seg[a]["ver"] != va or seg[b]["ver"] != vb or right[a] != b:
            continue                                     # 낡은 후보
        A, B = seg[a], seg.pop(b)
        A["e"], A["tok"], A["sum"], A["ver"] = B["e"], A["tok"] + B["tok"], A["sum"] + B["sum"], A["ver"] + 1
        right[a] = right.pop(b)
        left.pop(b)
        if right[a] is not None:
            left[right[a]] = a
        push(left[a], a)
        push(a, right[a])
    return sorted((v["s"], v["e"]) for v in seg.values())


def check_maximal(tokens, ranges, theta=THETA):
    """청크가 빈틈없이 이어지고, 이웃한 두 청크는 합치면 θ를 넘는지(더 합칠 수 있는데 멈추지 않았는지) 확인."""
    tok = np.concatenate([[0], np.cumsum(tokens)])
    if ranges and (ranges[0][0] != 0 or ranges[-1][1] != len(tokens)):
        raise AssertionError("청크가 단위 전체를 덮지 않음")
    for (a, b), (c, d) in zip(ranges, ranges[1:]):
        if b != c:
            raise AssertionError("청크가 이어지지 않음")
        if tok[d] - tok[a] <= theta:
            raise AssertionError(f"합칠 수 있는 이웃이 남음 {(a, b)}+{(c, d)}")


def chunk(text, encode, count_tokens, lang="en", theta=THETA, return_ranges=False, protect=True):
    """텍스트 → 청크 문자열 목록. encode: 글 목록 → 길이 1 벡터, count_tokens: 글 목록 → 토큰 수 목록.
    return_ranges면 (청크, 단위 글, 범위)."""
    units = make_units(text, count_tokens, lang, theta, protect)
    if not units:
        return ([], [], []) if return_ranges else []
    us = [u for u, _ in units]
    toks = count_tokens(us)
    ranges = merge_ranges(toks, np.asarray(encode(us), dtype=np.float32), theta)
    check_maximal(toks, ranges, theta)
    st = unit_starts(text, us) + [len(text)]
    chunks = [text[st[i]:st[j]].strip() for i, j in ranges]
    return (chunks, us, ranges) if return_ranges else chunks
