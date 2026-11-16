"""Ward 개선안 시험(tests 전용, 2026-11-08). src/chunking/semantic_ward.py는 바꾸지 않는다.

  source env.sh && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore experiments/chunking/ward_variants.py --dataset gutenqa --variant ward
  판 이름 = 요소를 '+'로 이음(예: ward+ctx1+a0.5+stop90)

요소
  ward     src와 같은 인접 제약 Ward(ΔE = w(m_A, m_B)·‖μ_A − μ_B‖², w = m_A·m_B/(m_A + m_B)), θ 상한, 합칠 쌍이 없으면 끝
  aX       크기 무게 지수: w^X (X=1이 Ward, 0이면 무게 없는 중심 거리 = centroid linkage). 4단계 진단 A2: Ward는 크기를 고르게 맞추려고
           내용이 다른 작은 조각도 붙인다는 가설
  ctxK     단위 벡터에 이웃 K개(앞뒤)를 섞음: v_i' = normalize(Σ_{|j-i|≤K} v_j) (LangChain semantic buffer_size와 같은 생각, 짧은 문단·대사 잡음 줄이기)
  stopP    문서 안 이웃 단위 거리(1 − cos)의 상위 (100−P)% 경계는 합치지 않음(백분위 P, semantic 청커의 끊기 규칙과 같은 생각) → 큰 내용 전환에서 멈춤
  kcut+cX  (2026-11-08 3차, 사용자 결정 (가)) 기존 Ward 병합을 청크 수가 k = round(문서 토큰 / s)가 되면 멈춤(트리를 k개로 자르기 = CONISS·adjclust 방식,
           k만 broken-stick 대신 크기로 정함). θ = X × 목표는 안전 상한, s를 이분 탐색해 평균 크기를 맞춤
  dp+cX+rank (2026-11-09 6차, 방안 3) C99(Choi 2000) 순위 변환 유사도(11×11 영역에서 작은 값 비율)로 커널 Ward 목적(adjclust 식 (1))을
           동적 계획법으로 정확히 최소화. dp+cX(방안 1) = 코사인 커널(= Ward 목적) 정확 최소화(Embed-KCPD 2026, KCP JMLR 2019와 같은 목적)
  lavg/lcomp (2026-11-08 5차, 방안 B) 연결 방식만 바꿈(이웃 제약·개수로 자르기·θ 그대로): 평균 연결(코사인 거리 가중 평균 = 1 − μ_A·μ_B),
           완전 연결(문단 쌍 최대 코사인 거리). 둘 다 크기 항 없음(Ward와 다른 점)
  km       (2026-11-08 4차, 방안 A) Ward 결과를 순서 k-means(Hartigan 규칙)로 경계 단위를 옮겨 다듬음: 계층 병합이 한 번 합친 걸 되돌리지 못하는 약점 보완
  dp+cX    (2026-11-08 2차, 사용자 결정으로 보류) Ward와 같은 목적(청크 안 흩어짐 SSE = Σ m_k‖v_k − μ‖²)을 탐욕 병합 대신 정확히 최소화:
           min Σ_청크 [SSE(청크) + λ], 청크 토큰 ≤ θ = X × 목표. 동적 계획법(Fisher 1958 최적 1차원 분할, 벌점형 변화점 = Jackson et al. 2005).
           λ(청크 하나의 벌점)를 이분 탐색해 평균 크기를 맞춤 → 탐욕 Ward와 달리 θ까지 꽉 채우지 않고 내용이 바뀌는 곳에서 짧게도 자름
크기: θ를 이분 탐색해 전체 평균 bge-m3 토큰 ±1%(최종 청크를 실제로 세어 확인). 질문은 쓰지 않는다.
평가: rag.experiment.run_config 그대로(인덱스 → 검색 → 채점 → 단순 재계산 대조), 출력은 experiments/chunking/out/wv/ 아래.
"""
import argparse
import heapq
import json
import statistics as st
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from chunking import units as L  # noqa: E402
from rag import chunks as C  # noqa: E402
from rag import experiment as X  # noqa: E402
from rag import index as I  # noqa: E402
from rag import metrics as M  # noqa: E402
from rag.datasets import load  # noqa: E402

OUT = HERE / "out" / "wv"


def parse(variant):
    p = {"a": 1.0, "ctx": 0, "stop": 0, "dp": variant.startswith("dp"), "kcut": variant.startswith("kcut"), "c": 2.0, "lam": 0.0, "s": 0.0, "km": False, "link": "ward", "rank": False}
    for part in variant.split("+")[1:]:
        if part == "km":
            p["km"] = True
            continue
        if part == "rank":
            p["rank"] = True
            continue
        if part in ("lavg", "lcomp"):
            p["link"] = part[1:]
            continue
        for k in ("ctx", "stop", "a", "c"):
            if part.startswith(k):
                p[k] = float(part[len(k):]) if k in ("a", "c") else int(part[len(k):])
                break
        else:
            raise ValueError(part)
    return p


def merge_ranges(tokens, emb, theta, a=1.0, blocked=frozenset(), k=None, link="ward"):
    """k가 있으면 청크 수가 k가 되면 멈춤(kcut: 이웃 제약 Ward 트리를 k개로 자르기, CONISS·adjclust의 cutree와 같음)."""
    n = len(tokens)
    if n == 0:
        return []
    tokens = [int(t) for t in tokens]
    seg = {i: {"s": i, "e": i + 1, "tok": tokens[i], "sum": emb[i] * tokens[i], "ver": 0} for i in range(n)}
    right = {i: (i + 1 if i < n - 1 else None) for i in range(n)}
    left = {i: (i - 1 if i > 0 else None) for i in range(n)}
    heap = []

    def cost(x, y):
        na, nb = seg[x]["tok"], seg[y]["tok"]
        if link == "avg":            # 평균 연결(UPGMA, 토큰 가중): 문단 쌍 코사인 거리의 가중 평균 = 1 − μ_A·μ_B (μ = 토큰 가중 평균 벡터)
            return float(1.0 - (seg[x]["sum"] / na) @ (seg[y]["sum"] / nb))
        if link == "comp":           # 완전 연결: 두 청크 문단 쌍 중 가장 먼 코사인 거리 = 1 − 최소 코사인
            return float(1.0 - (emb[seg[x]["s"]:seg[x]["e"]] @ emb[seg[y]["s"]:seg[y]["e"]].T).min())
        d = seg[x]["sum"] / na - seg[y]["sum"] / nb
        return float((na * nb / (na + nb)) ** a * (d @ d))

    def push(x, y):
        if x is None or y is None or seg[x]["tok"] + seg[y]["tok"] > theta or seg[x]["e"] in blocked:
            return
        heapq.heappush(heap, (cost(x, y), seg[x]["s"], x, y, seg[x]["ver"], seg[y]["ver"]))

    for i in range(n - 1):
        push(i, i + 1)
    left_n = n
    while heap and (k is None or left_n > k):
        _, _, x, y, vx, vy = heapq.heappop(heap)
        if x not in seg or y not in seg or seg[x]["ver"] != vx or seg[y]["ver"] != vy or right[x] != y:
            continue
        A, B = seg[x], seg.pop(y)
        left_n -= 1
        A["e"], A["tok"], A["sum"], A["ver"] = B["e"], A["tok"] + B["tok"], A["sum"] + B["sum"], A["ver"] + 1
        right[x] = right.pop(y)
        left.pop(y)
        if right[x] is not None:
            left[right[x]] = x
        push(left[x], x)
        push(x, right[x])
    return sorted((v["s"], v["e"]) for v in seg.values())


class Units:
    """θ마다 단위(보호 없음)와 토큰 수·벡터를 캐시."""

    def __init__(self, ds, encode, count):
        self.ds, self.encode, self.count, self.mem = ds, encode, count, {}

    def get(self, theta):
        if theta not in self.mem:
            self.mem.clear()            # 마지막 θ 하나만(2026-11-08: θ마다 쌓아 RAM이 한 프로세스 8GB 넘게 커짐). 벡터는 memo_encode가 글마다 한 번 보관
            per = {}
            for d in sorted(self.ds.docs):
                us = [u for u, _ in L.make_units(self.ds.docs[d], self.count, self.ds.lang, theta, protect=False)]
                per[d] = (us, self.count(us) if us else [])
            allu = [u for d in per for u in per[d][0]]
            V = np.asarray(self.encode(allu), dtype=np.float32) if allu else np.zeros((0, 1), dtype=np.float32)
            k, out = 0, {}
            for d, (us, tk) in per.items():
                out[d] = (us, tk, V[k:k + len(us)])
                k += len(us)
            self.mem[theta] = out
        return self.mem[theta]


def ctx_vectors(V, K):
    if K == 0 or len(V) == 0:
        return V
    cs = np.vstack([np.zeros((1, V.shape[1])), np.cumsum(V, axis=0)])
    n = len(V)
    lo = np.clip(np.arange(n) - K, 0, n)
    hi = np.clip(np.arange(n) + K + 1, 0, n)
    W = cs[hi] - cs[lo]
    return W / np.linalg.norm(W, axis=1, keepdims=True)


def blocked_of(V, P):
    """이웃 단위 거리 상위 경계(백분위 P 초과) → 막힌 경계 위치 집합(오른쪽 단위 번호)."""
    if P == 0 or len(V) < 3:
        return frozenset()
    dist = 1 - np.sum(V[:-1] * V[1:], axis=1)
    thr = np.percentile(dist, P)
    return frozenset(int(i) + 1 for i in np.flatnonzero(dist > thr))


def km_refine(ranges, tokens, V, theta, max_iter=50):
    """Ward 결과를 순서 k-means로 다듬기(2026-11-08, 방안 A): 경계에 붙은 단위를 이웃 청크로 옮겨 청크 안 흩어짐(SSE, Ward 목적)이 줄면 옮김.
    옮김 판단은 Hartigan 규칙(무게 w인 점 x를 A → B로 옮기면 SSE가 w·M_A/(M_A−w)·‖x−μ_A‖² 만큼 줄고 w·M_B/(M_B+w)·‖x−μ_B‖² 만큼 늚)
    → 옮길 때마다 SSE가 반드시 줄어 끝남. 청크 수·순서 유지, 청크는 비지 않음, 토큰 ≤ θ(단위 하나짜리 청크는 그대로)."""
    tok = np.asarray(tokens, dtype=np.float64)
    b = [s for s, _ in ranges] + [ranges[-1][1]]                 # 경계 위치(b[c] ~ b[c+1]이 청크 c)
    M = [tok[b[c]:b[c + 1]].sum() for c in range(len(ranges))]
    S = [(tok[b[c]:b[c + 1], None] * V[b[c]:b[c + 1]]).sum(0) for c in range(len(ranges))]
    moves = 0
    for _ in range(max_iter):
        changed = False
        for c in range(len(ranges) - 1):
            for side in (0, 1):                                   # 0: 왼쪽 청크 마지막 → 오른쪽, 1: 오른쪽 청크 첫 → 왼쪽
                A, B = (c, c + 1) if side == 0 else (c + 1, c)
                i = b[c + 1] - 1 if side == 0 else b[c + 1]
                if b[A + 1] - b[A] <= 1:
                    continue
                w, x = tok[i], V[i]
                if M[B] + w > theta:
                    continue
                muA, muB = S[A] / M[A], S[B] / M[B]
                gain = w * M[A] / (M[A] - w) * float((x - muA) @ (x - muA))
                loss = w * M[B] / (M[B] + w) * float((x - muB) @ (x - muB))
                if loss < gain - 1e-12:
                    M[A] -= w; M[B] += w; S[A] = S[A] - w * x; S[B] = S[B] + w * x
                    b[c + 1] += -1 if side == 0 else 1
                    changed = True
                    moves += 1
                    break
        if not changed:
            break
    return [(b[c], b[c + 1]) for c in range(len(ranges))]


def dp_ranges(tokens, V, theta, lam):
    """min Σ [SSE + λ], 청크 토큰 ≤ θ(단위 하나는 예외 없이 ≤ θ). V: 길이 1 벡터(float64). → [(i, j)]."""
    n = len(tokens)
    m = np.asarray(tokens, dtype=np.float64)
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
        sq = SS[j] + SS[i] - 2 * (S[i] @ S[j])
        cost = best[i] + (mass - sq / mass) + lam
        k = int(np.argmin(cost))
        best[j], arg[j] = cost[k], i[k]
    out, j = [], n
    while j > 0:
        out.append((int(arg[j]), j))
        j = int(arg[j])
    return out[::-1]


def band_width(tokens, theta):
    """θ 안에 들어갈 수 있는 최대 단위 수(청크 하나가 담을 수 있는 단위 개수의 최댓값)."""
    M = np.concatenate([[0.0], np.cumsum(tokens)])
    j = np.searchsorted(M, M[:-1] + theta, side="right") - 1
    return int(max(1, (j - np.arange(len(tokens))).max()))


def rank_band(V, W, mask=11):
    """C99(Choi 2000) 순위 변환: 코사인 유사도 행렬의 각 값을 주변 mask×mask 영역 안에서 '자기보다 작은 값의 비율'로 바꿈
    (영역이 행렬 밖으로 나가면 안쪽 원소만 셈, 식 (2)). 대각 띠 |i − j| ≤ W만 계산. → B[i, d] = r(i, i + d), d = 0..W."""
    n, h = len(V), mask // 2
    E = W + 2 * h
    S = np.full((n, 2 * E + 1), np.nan, dtype=np.float32)          # S[i, E + d] = cos(v_i, v_{i+d}), d ∈ [−E, E]
    for d in range(-E, E + 1):
        lo, hi = max(0, -d), min(n, n - d)
        if lo < hi:
            S[lo:hi, E + d] = np.einsum("ij,ij->i", V[lo:hi], V[lo + d:hi + d])
    B = np.zeros((n, W + 1), dtype=np.float64)
    for d in range(0, W + 1):
        cnt = np.zeros(n); low = np.zeros(n)
        cen = S[:, E + d]
        for a in range(-h, h + 1):                                   # 이웃 (i + a, j + b) = 행 i + a, 거리 d + b − a
            rows = np.arange(n) + a
            ok_r = (rows >= 0) & (rows < n)
            rr = np.clip(rows, 0, n - 1)
            for b in range(-h, h + 1):
                if a == 0 and b == 0:
                    continue
                val = S[rr, E + d + b - a]
                ok = ok_r & ~np.isnan(val) & ~np.isnan(cen)
                cnt += ok
                low += ok & (val < cen)
        B[:, d] = np.where(cnt > 0, low / np.maximum(cnt, 1), 0.0)
    return B


def dp_kernel_ranges(tokens, B, theta, lam):
    """커널 Ward 목적의 정확한 최소화(adjclust 식 (1)의 질량 일반형): SSE(C) = Σ_a m_a K_aa − Σ_{a,b∈C} m_a m_b K_ab / M_C,
    min Σ [SSE + λ], 청크 토큰 ≤ θ. B[a, t] = K(a, a + t)(대칭 띠). 동적 계획법(끝점 j마다 시작점 벡터 계산)."""
    n = len(tokens)
    m = np.asarray(tokens, dtype=np.float64)
    W = B.shape[1] - 1
    M = np.concatenate([[0.0], np.cumsum(m)])
    diag = m * B[:, 0]
    Dc = np.concatenate([[0.0], np.cumsum(diag)])
    mB = np.zeros_like(B)                                            # P[a, t] = Σ_{b=a+1}^{a+t} m_b K(a, b)
    for t in range(1, W + 1):
        mB[:n - t, t] = m[t:] * B[:n - t, t]
    P = np.cumsum(mB, axis=1)
    best = np.full(n + 1, np.inf); best[0] = 0.0
    arg = np.zeros(n + 1, dtype=np.int64)
    lo = 0
    for j in range(1, n + 1):
        while M[j] - M[lo] > theta and lo < j - 1:
            lo += 1
        lo = max(lo, j - 1 - W) if j - 1 - W > lo else lo
        a = np.arange(lo, j)
        term = m[a] * m[a] * B[a, 0] + 2 * m[a] * P[a, np.minimum(j - 1 - a, W)]
        A = np.cumsum(term[::-1])[::-1]                              # A[i − lo] = Σ_{a,b∈[i, j)} m_a m_b K_ab
        sse = (Dc[j] - Dc[a]) - A / (M[j] - M[a])
        cost = best[a] + sse + lam
        k = int(np.argmin(cost))
        best[j], arg[j] = cost[k], a[k]
    out, j = [], n
    while j > 0:
        out.append((int(arg[j]), j)); j = int(arg[j])
    return out[::-1]


_RANK = {}


def chunk_all(ds, units, theta, p):
    out = {}
    for d, (us, tk, V) in units.get(theta).items():
        if not us:
            out[d] = []
            continue
        V = V.astype(np.float64)                       # src semantic_ward와 같은 계산 정밀도(문서 하나씩만 float64)
        V0 = V / np.linalg.norm(V, axis=1, keepdims=True)
        Vc = ctx_vectors(V0, p["ctx"])
        if p.get("dp") and p.get("rank"):
            key = (d, theta)
            if key not in _RANK:
                _RANK.clear() if len(_RANK) > 5000 else None
                _RANK[key] = rank_band(Vc.astype(np.float32), band_width(tk, theta))
            rg = dp_kernel_ranges(tk, _RANK[key], theta, p["lam"])
        elif p.get("dp"):
            rg = dp_ranges(tk, Vc, theta, p["lam"])
        else:
            kk = max(1, int(round(sum(tk) / p["s"]))) if p.get("kcut") else None
            rg = merge_ranges(tk, Vc, theta, p["a"], blocked_of(V0, p["stop"]), kk, p["link"])
            if p.get("km") and len(rg) > 1:
                rg = km_refine(rg, tk, Vc, theta)
        stt = L.unit_starts(ds.docs[d], us) + [len(ds.docs[d])]
        out[d] = (rg, tk, [ds.docs[d][stt[i]:stt[j]].strip() for i, j in rg])
    return out


def approx_mean(pieces):
    xs = [sum(tk[i:j]) for rg, tk, _ in (v for v in pieces.values() if v) for i, j in rg]
    return st.mean(xs)


def write_chunks(ds, name, pieces, count, params):
    rows = []
    for d in sorted(pieces):
        ps = pieces[d][2] if pieces[d] else []
        spans, _ = C.align(ds.docs[d], ps, False, d)
        C.check(ds.docs[d], spans, ps, False, d)
        toks = count(ps) if ps else []
        rows += [{"chunk_id": f"{d}#{i}", "doc_id": d, "i": i, "start": s, "end": e, "n_tokens": int(t), "text": c}
                 for i, ((s, e), c, t) in enumerate(zip(spans, ps, toks))]
    out, meta, _ = C.paths(ds.name, name, OUT / "chunks")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    meta.write_text(json.dumps({"dataset": ds.name, "chunker": "ward_variants(tests)", "params": params, "corpus_hash": C.corpus_hash(ds.docs),
                                "chunks_version": C.VERSION, "name": name, "summary": C.summary(rows),
                                "created": datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False, indent=1), encoding="utf-8")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--target", type=int, default=512)
    a = ap.parse_args()
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)
    t0 = time.time()
    ds = load(a.dataset)
    p = parse(a.variant)
    from common.models import load_embedder, make_encode, make_token_counter
    count = make_token_counter()
    base = make_encode(load_embedder())
    encode = C.memo_encode(lambda texts: I.embed(texts, base, log=None)[0])
    units = Units(ds, encode, count)
    tries, best = [], None
    if p["kcut"]:                                 # θ = c × 목표 고정, 문서마다 k = round(토큰 / s), s를 이분 탐색
        th = int(round(p["c"] * a.target))
        lo, hi = a.target * 0.5, a.target * 2.0
        for _ in range(25):
            p["s"] = (lo + hi) / 2
            m = approx_mean(chunk_all(ds, units, th, p))
            tries.append((round(p["s"], 2), round(m, 1)))
            log(f"{a.variant} θ {th} s {p['s']:.1f} → 단위 합 평균 {m:.1f}")
            if best is None or abs(m - a.target) < abs(best[1] - a.target):
                best = (p["s"], m)
            if abs(m - a.target) <= 0.005 * a.target or hi - lo < 0.05:
                break
            lo, hi = (p["s"], hi) if m < a.target else (lo, p["s"])
        p["s"] = best[0]
    elif p["dp"]:                                   # θ = c × 목표 고정, λ를 로그 눈금으로 이분 탐색
        th = int(round(p["c"] * a.target))
        lo, hi = -3.0, 5.0
        for _ in range(30):
            mid = (lo + hi) / 2
            p["lam"] = 10 ** mid
            m = approx_mean(chunk_all(ds, units, th, p))
            tries.append((round(p["lam"], 4), round(m, 1)))
            log(f"{a.variant} θ {th} λ {p['lam']:.3f} → 단위 합 평균 {m:.1f}")
            if best is None or abs(m - a.target) < abs(best[1] - a.target):
                best = (p["lam"], m)
            if abs(m - a.target) <= 0.005 * a.target or hi - lo < 1e-4:
                break
            lo, hi = (mid, hi) if m < a.target else (lo, mid)
        p["lam"] = best[0]
    else:                                         # θ 이분 탐색(단위 토큰 합으로 빠르게, 끝에 실제 청크 토큰으로 확인)
        lo, hi = a.target, a.target * 4
        for _ in range(14):
            th = (lo + hi) // 2
            m = approx_mean(chunk_all(ds, units, th, p))
            tries.append((th, round(m, 1)))
            log(f"{a.variant} θ {th} → 단위 합 평균 {m:.1f}")
            if best is None or abs(m - a.target) < abs(best[1] - a.target):
                best = (th, m)
            if abs(m - a.target) <= 0.005 * a.target or hi - lo <= 1:
                break
            lo, hi = (th, hi) if m < a.target else (lo, th)
        th = best[0]
    pieces = chunk_all(ds, units, th, p)
    name = f"{a.variant.replace('+', '_')}_t{th}" + (f"_l{p['lam']:.4g}" if p["dp"] else "") + (f"_s{p['s']:.1f}" if p["kcut"] else "")
    rows = write_chunks(ds, name, pieces, count, {**p, "theta": th})
    toks = [r["n_tokens"] for r in rows]
    mean = st.mean(toks)
    q = np.percentile(toks, [10, 50, 90])
    log(f"{name}: 청크 {len(rows):,}, 실제 평균 {mean:.1f} ({mean / a.target - 1:+.1%}), 10/50/90% {q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f}")
    rec = {"name": name, "corpus_hash": C.corpus_hash(ds.docs), "target": a.target, "chunker": a.variant}
    starts = M.token_starts(ds)
    res = X.run_config(ds, rec, encode, starts, chunks_root=OUT / "chunks", index_root=OUT / "index", results_root=OUT / "results", log=log)
    rec_out = {"dataset": ds.name, "variant": a.variant, "theta": th, "mean": round(mean, 1), "p10": float(q[0]), "p50": float(q[1]), "p90": float(q[2]),
               "tries": tries, **{f"{sp}_{k}": res[sp][k] for sp in ("tune", "eval", "all") for k in M.KEYS}, "seconds": round(time.time() - t0)}
    with open(OUT / "summary.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
    log("끝 " + json.dumps({k: rec_out[k] for k in ("dataset", "variant", "mean", "tune_ev_mrr10", "tune_doc_hit5", "tune_ev_f1_5")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
