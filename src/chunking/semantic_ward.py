"""semantic_ward: 이웃 제약 Ward 청커. 2026-11-09 본 방식 = **정확한 Ward**(벌점형 최적 분할, lam > 0, 사용자 결정).

정확한 Ward(lam)  Ward 목적(청크 안 흩어짐)을 탐욕 병합 대신 동적 계획법으로 정확히 최소화:
        min Σ_청크 [SSE(C) + λ],  SSE(C) = Σ_{i∈C} m_i‖v_i − μ_C‖² = M_C − ‖S_C‖² / M_C (길이 1 벡터),  단위 둘 이상인 청크는 토큰 ≤ θ.
      벌점형 커널 변화점(Arlot, Celisse & Harchaoui, JMLR 2019)과 같은 목적이고, 코사인 커널 판은 Embed-KCPD(Jia & Diaz-Rodriguez 2026)와 같다.
      adjclust(Ambroise et al. 2019)도 이 이웃 제약 Ward 문제를 동적 계획법으로 정확히 풀 수 있다고 적었다. 단위 무게 = 토큰 수.
      λ(청크 하나의 벌점)는 rag.tune이 데이터셋 평균 크기를 목표에 맞추도록 이분 탐색(최적 청크 수는 λ에 대해 늘지 않음 → 평균은 λ에 대해 줄지 않음),
      θ = CAP_FACTOR × 목표는 안전 상한. 문서마다 청크 수는 내용으로 정해진다(개수로 자르기와 다른 점).
      2026-11-09 tests/chunking/ward_variants.py dp+c2: 개수로 자르기보다 근거 MRR +0.003~0.006, LumberChunker와 세 데이터셋 모두 통계적 차이 없음.
아래는 옛 방식(어블레이션 재현용): size > 0 = 개수로 자르기(2026-11-08), 둘 다 0 = θ 채우기(2026-11-06).

배경  Ward(1963) 최소 분산 병합 + 이웃한 군집만 합치는 제약(CONISS, Grimm 1987; adjclust, Ambroise et al. 2019).
      문단을 이웃끼리 아래에서 위로 합쳐 글을 나누는 생각은 Yaari(1997). 관측 무게 = 토큰 수(Murtagh & Legendre 2014의 질량 mᵢ 일반형).
단위  semantic_lumber.make_units와 같다(문단; θ를 넘는 문단은 줄 → 문장 → 토큰). 단위마다 따로 인코딩(길이 1 벡터).
병합  단위 하나 = 청크 하나에서 시작. 이웃한 두 청크 A, B 중 합치면 늘어나는 흩어짐(오차 제곱합)
        ΔE(A, B) = m_A·m_B / (m_A + m_B) · ‖μ_A − μ_B‖²    (m = 토큰 수, μ = 단위 벡터의 토큰 가중 평균)
      이 가장 작은 쌍부터 합친다(최소 힙, 합친 뒤 양옆 쌍만 다시 계산, 낡은 후보는 버전 번호로 버림). 동점은 왼쪽 위치가 앞인 쌍 먼저.
      길이 1 벡터라 ‖a − b‖² = 2(1 − cos), 청크 흩어짐 = M·(1 − ‖μ‖²)이고 ‖μ‖² = 청크 안 단위 쌍 코사인의 토큰 가중 평균.
멈춤  size가 있으면(본 방식) 청크 수가 k = max(1, round(문서 토큰 / size))가 되면 멈춘다 = Ward 트리를 k개로 자르기
        (CONISS·adjclust의 cutree와 같음. 원래는 k를 broken-stick 등으로 정하는데 여기서는 평균 크기 맞춤을 위해 크기로 정함).
      θ는 안전 상한: 합친 토큰이 θ를 넘는 쌍은 영영 합치지 않는다(θ 때문에 k까지 못 줄이면 그 상태에서 끝).
      size가 없으면(옛 방식, 어블레이션 '크기로 자르기') 합칠 쌍이 없을 때까지 → 청크가 θ 가까이 꽉 참(check_maximal).
      2026-11-08 tests/chunking/ward_variants.py: 옛 방식은 크기가 θ/2~θ에 몰려 같은 길이에서도 내용이 섞인 청크가 생겼고,
      개수로 자르기(θ = 2 × 목표)가 vectara 근거 MRR +0.021(유의), LumberChunker와 차이 없음.
크기  rag.tune이 size를 이분 탐색해 데이터셋 평균을 목표에 맞추고 θ = 2 × 목표로 둔다(질문을 쓰지 않음).
청크 글: 원문을 단위 시작 위치에서 잘라 낸 부분(semantic_lumber와 같음).
"""
import heapq

import numpy as np

from chunking.semantic_lumber import make_units, unit_starts

THETA = 700
CAP_FACTOR = 2.0       # 본 방식의 θ = CAP_FACTOR × 목표 크기(rag.tune이 씀, 512에서 개발 질문으로 1.5·2·3 중 고름)


def merge_ranges(tokens, emb, theta=THETA, k=None):
    """단위 토큰 수·단위 벡터(길이 1) → 청크 범위 [(i, j)] (j 미포함, 순서대로). k가 있으면 청크 수가 k가 되면 멈춤."""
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
    left_n = n
    while heap and (k is None or left_n > k):
        _, _, a, b, va, vb = heapq.heappop(heap)
        if a not in seg or b not in seg or seg[a]["ver"] != va or seg[b]["ver"] != vb or right[a] != b:
            continue                                     # 낡은 후보
        A, B = seg[a], seg.pop(b)
        left_n -= 1
        A["e"], A["tok"], A["sum"], A["ver"] = B["e"], A["tok"] + B["tok"], A["sum"] + B["sum"], A["ver"] + 1
        right[a] = right.pop(b)
        left.pop(b)
        if right[a] is not None:
            left[right[a]] = a
        push(left[a], a)
        push(a, right[a])
    return sorted((v["s"], v["e"]) for v in seg.values())


def dp_ranges(tokens, emb, theta=THETA, lam=1.0):
    """정확한 Ward: min Σ [SSE + λ] (단위 둘 이상인 청크는 토큰 ≤ θ) → 청크 범위 [(i, j)]. 동점이면 가장 앞 시작점(결정적)."""
    n = len(tokens)
    if n == 0:
        return []
    m = np.asarray(tokens, dtype=np.float64)
    V = np.asarray(emb, dtype=np.float64)
    M = np.concatenate([[0.0], np.cumsum(m)])
    S = np.vstack([np.zeros((1, V.shape[1])), np.cumsum(m[:, None] * V, axis=0)])
    SS = np.einsum("ij,ij->i", S, S)
    best = np.full(n + 1, np.inf)
    best[0] = 0.0
    arg = np.zeros(n + 1, dtype=np.int64)
    lo = 0
    for j in range(1, n + 1):
        while M[j] - M[lo] > theta and lo < j - 1:
            lo += 1
        i = np.arange(lo, j)
        mass = M[j] - M[i]
        sse = mass - (SS[j] + SS[i] - 2 * (S[i] @ S[j])) / mass
        cost = best[i] + sse + lam
        k = int(np.argmin(cost))
        best[j], arg[j] = cost[k], i[k]
    out, j = [], n
    while j > 0:
        out.append((int(arg[j]), j))
        j = int(arg[j])
    return out[::-1]


def check_dp(tokens, ranges, theta):
    """정확한 Ward 검사: 빈틈없이 순서대로 덮음, 단위 둘 이상인 청크는 ≤ θ."""
    if ranges and (ranges[0][0] != 0 or ranges[-1][1] != len(tokens)):
        raise AssertionError("청크가 단위 전체를 덮지 않음")
    if any(b != c for (_, b), (c, _) in zip(ranges, ranges[1:])) or any(i >= j for i, j in ranges):
        raise AssertionError("청크가 이어지지 않음")
    if any(j - i > 1 and sum(tokens[i:j]) > theta for i, j in ranges):
        raise AssertionError("θ를 넘는 청크")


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


def check_kcut(tokens, ranges, theta, k):
    """개수로 자르기 검사: 빈틈없이 이어짐, 단위 둘 이상인 청크는 ≤ θ, 청크 수 = k(못 줄였으면 > k이고 그때는 더 합칠 이웃이 없음)."""
    if ranges and (ranges[0][0] != 0 or ranges[-1][1] != len(tokens)):
        raise AssertionError("청크가 단위 전체를 덮지 않음")
    if any(b != c for (_, b), (c, _) in zip(ranges, ranges[1:])):
        raise AssertionError("청크가 이어지지 않음")
    if any(j - i > 1 and sum(tokens[i:j]) > theta for i, j in ranges):
        raise AssertionError("θ를 넘는 청크")
    if len(ranges) < min(k, len(tokens)):
        raise AssertionError(f"청크 수 {len(ranges)} < k {k}")
    if len(ranges) > k:
        check_maximal(tokens, ranges, theta)


def n_chunks(tokens, size):
    return max(1, int(round(sum(tokens) / size)))


def chunk(text, encode, count_tokens, lang="en", theta=THETA, return_ranges=False, protect=True, size=None, lam=None):
    """텍스트 → 청크 문자열 목록. encode: 글 목록 → 길이 1 벡터, count_tokens: 글 목록 → 토큰 수 목록.
    lam: 있으면 정확한 Ward(본 방식). 없고 size가 있으면 개수로 자르기, 둘 다 없으면 θ 채우기. return_ranges면 (청크, 단위 글, 범위)."""
    units = make_units(text, count_tokens, lang, theta, protect)
    if not units:
        return ([], [], []) if return_ranges else []
    us = [u for u, _ in units]
    toks = count_tokens(us)
    emb = np.asarray(encode(us), dtype=np.float32)
    if lam:
        ranges = dp_ranges(toks, emb, theta, lam)
        check_dp(toks, ranges, theta)
    else:
        k = n_chunks(toks, size) if size else None
        ranges = merge_ranges(toks, emb, theta, k)
        if k is None:
            check_maximal(toks, ranges, theta)
        else:
            check_kcut(toks, ranges, theta, k)
    st = unit_starts(text, us) + [len(text)]
    chunks = [text[st[i]:st[j]].strip() for i, j in ranges]
    return (chunks, us, ranges) if return_ranges else chunks
