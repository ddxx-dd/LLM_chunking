"""경계 정확도 검증(tests 전용, 2026-11-12): 소제목을 지우고 각 분할 방법이 그 자리를 다시 찾는지(Choi 2000, Malioutov & Barzilay 2006 방식).

과제  하위 절이 2개 이상인 절마다, 첫 하위 절 시작 ~ 절 끝 구간(문단 단위)을 하나의 글로 보고 하위 절 시작 위치를 정답 경계로 둔다.
      제목 글자는 단서가 되므로 제목이 붙은 단위는 제목을 뺀 본문으로 다시 임베딩한다(bge-m3, 다른 단위는 θ 1,024 캐시 그대로).
방법(논문 본문 확인, 2026-11-12)
  ward       지금 식: Σ SSE(토큰 가중) 최소, 개수 K 고정 동적 계획법(ward_fixedk.dp_fixed, 상한 없음)
  texttiling Hearst(1997) 블록 비교를 임베딩으로(Solbiati 외 2021): 틈 i의 점수 = cos(앞 k 단위 합, 뒤 k 단위 합)(토큰 가중),
             평균 평활(폭 s=2, n=1회), 깊이 = (왼쪽 봉우리 − 점수) + (오른쪽 봉우리 − 점수)(봉우리는 값이 더 오르지 않을 때까지 올라감).
             개수 고정: 깊이 상위 K−1개 / 개수 자유: 깊이 > 평균 − 표준편차(원문 liberal), > 평균 − 표준편차/2(conservative)
  mincut     Malioutov & Barzilay(2006): w(u,v) = exp(cos(s̃_u, s̃_v)), s̃_i = Σ_{j=i}^{i+k} e^{−α(j−i)} s_j(이웃 평활),
             Ncut_K = Σ cut(A, V−A)/vol(A), 선형 분할 동적 계획법(식 1~4), K 고정
  even       같은 토큰 수로 K등분(문단 경계에 맞춤, Solbiati 외의 Even 기준선) — struct처럼 크기로 자르는 방식의 개수 고정판
  random     무작위 K−1개
  (struct는 제목 위치를 알고 자르므로 이 과제에서 제외)
지표  Pk(Beeferman 외 1999), WindowDiff(Pevzner & Hearst 2002), k = 정답 평균 조각 길이의 절반(구간마다, Choi 2000),
      경계 F1(정확히 / ±1단위). 낮을수록 좋음: Pk, WD.
"""
import argparse
import collections
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src")); sys.path.insert(0, str(HERE))
import ward_fixedk as F  # noqa: E402
from chunking import section_struct as SS  # noqa: E402
from rag.datasets import load  # noqa: E402

OUT = HERE / "out" / "boundary"


# ---------- 지표 ----------

def seg_ids(n, bnd):
    s, out = 0, []
    b = set(bnd)
    for i in range(n):
        if i in b:
            s += 1
        out.append(s)
    return out


def pk_wd(n, ref, hyp):
    """ref, hyp: 경계 위치 집합(1..n-1, 그 단위 앞에서 자름). → (Pk, WD)"""
    nseg = len(ref) + 1
    k = max(1, int(round(n / nseg / 2)))
    if n - k <= 0:
        return 0.0, 0.0
    r, h = seg_ids(n, ref), seg_ids(n, hyp)
    rb = np.zeros(n + 1); hb = np.zeros(n + 1)
    for b in ref: rb[b] = 1
    for b in hyp: hb[b] = 1
    rc, hc = np.cumsum(rb), np.cumsum(hb)
    pk = wd = 0
    for i in range(n - k):
        pk += (r[i] == r[i + k]) != (h[i] == h[i + k])
        wd += (rc[i + k] - rc[i]) != (hc[i + k] - hc[i])
    return pk / (n - k), wd / (n - k)


def f1(ref, hyp, tol=0):
    if not ref and not hyp:
        return 1.0
    if not ref or not hyp:
        return 0.0
    tp_h = sum(any(abs(h - r) <= tol for r in ref) for h in hyp)
    tp_r = sum(any(abs(h - r) <= tol for h in hyp) for r in ref)
    p, rr = tp_h / len(hyp), tp_r / len(ref)
    return 2 * p * rr / (p + rr) if p + rr else 0.0


# ---------- 방법 ----------

def tt_scores(V, tok, k=2):
    n = len(V); W = V * tok[:, None]
    sc = []
    for i in range(1, n):                          # 틈 i: 단위 i 앞
        a = W[max(0, i - k):i].sum(0); b = W[i:i + k].sum(0)
        sc.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))))
    sc = np.array(sc)
    if len(sc) >= 3:                               # 평균 평활: 폭 s=2(양옆 1개씩), n=1회
        sm = sc.copy()
        for g in range(len(sc)):
            sm[g] = sc[max(0, g - 1):g + 2].mean()
        sc = sm
    depth = np.zeros(len(sc))
    for g in range(len(sc)):
        if (g > 0 and sc[g - 1] < sc[g]) or (g + 1 < len(sc) and sc[g + 1] < sc[g]):
            continue                                # 골짜기(양옆보다 낮거나 같음)에만 깊이(원문 "the depth of the valley (if one occurs)")
        l = g
        while l - 1 >= 0 and sc[l - 1] >= sc[l]:
            l -= 1
        r = g
        while r + 1 < len(sc) and sc[r + 1] >= sc[r]:
            r += 1
        depth[g] = (sc[l] - sc[g]) + (sc[r] - sc[g])
    return depth                                    # depth[g] ↔ 경계 g+1


def texttiling_k(V, tok, K):
    """깊이 상위 K−1개(골짜기가 모자라면 남은 자리는 깊이 0인 틈 중 앞에서부터 — 개수를 맞추기 위함)."""
    d = tt_scores(V, tok)
    return sorted(int(g) + 1 for g in np.argsort(-d, kind="stable")[:K - 1])


def texttiling_free(V, tok, mult):
    d = tt_scores(V, tok)
    if len(d) == 0:
        return []
    cut = d.mean() - mult * d.std()
    return [g + 1 for g in range(len(d)) if d[g] > cut and d[g] > 0]


def mincut_k(V, K, kwin=2, alpha=1.0):
    n = len(V)
    S = np.zeros_like(V)
    for i in range(n):
        for j in range(i, min(n, i + kwin + 1)):
            S[i] += np.exp(-alpha * (j - i)) * V[j]
    S /= np.linalg.norm(S, axis=1, keepdims=True)
    Wm = np.exp(S @ S.T)
    rs = Wm.sum(1)                                  # vol 계산용: 노드마다 전체와의 합
    P = np.zeros((n + 1, n + 1)); P[1:, 1:] = np.cumsum(np.cumsum(Wm, 0), 1)   # 2차원 누적합
    blk = lambda a, b: P[b, b] - P[a, b] - P[b, a] + P[a, a]                    # noqa: E731  Σ_{u,v∈[a,b)} w
    vol = lambda a, b: rs[a:b].sum()                                            # noqa: E731
    C = np.full((K + 1, n + 1), np.inf); C[0, 0] = 0; B = np.zeros((K + 1, n + 1), int)
    for i in range(1, K + 1):
        for b in range(i, n - (K - i) + 1):
            best, arg = np.inf, -1
            for a in range(i - 1, b):
                if not np.isfinite(C[i - 1, a]):
                    continue
                v = vol(a, b); c = C[i - 1, a] + (v - blk(a, b)) / v
                if c < best:
                    best, arg = c, a
            C[i, b], B[i, b] = best, arg
    out, b = [], n
    for i in range(K, 0, -1):
        a = B[i, b]; out.append(a); b = a
    return sorted(x for x in out if x > 0)


def ward_k(V, tok, K):
    rg = F.dp_fixed(list(tok), V, 10 ** 9, K, [False] * len(V))
    return [i for i, _ in rg[1:]]


def even_k(tok, K):
    c = np.cumsum(tok); tot = c[-1]
    out = []
    for q in range(1, K):
        j = int(np.argmin(np.abs(c[:-1] - tot * q / K))) + 1
        if j not in out and 0 < j < len(tok):
            out.append(j)
    return sorted(out)


# ---------- 실행 ----------

def regions(node, out):
    if len(node["kids"]) >= 2:
        a, b = node["kids"][0]["a"], node["b"]
        out.append((a, b, [k["a"] for k in node["kids"][1:]]))
    for k in node["kids"]:
        regions(k, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    ds = load(a.dataset)
    c = pickle.load(open(HERE / "out" / "ws" / "cache" / f"{ds.name}_t1024.pkl", "rb"))
    off, k0 = {}, 0
    for d, (_, us) in c["docs"].items():
        off[d] = (k0, k0 + len(us)); k0 += len(us)
    # 제목이 붙은 단위는 제목을 뺀 본문으로 다시 임베딩
    redo = []
    for d, (srec, us) in c["docs"].items():
        heads = {h["start"]: h["end"] for h in srec["headings"]}
        for i, u in enumerate(us):
            s0, e0 = u["main"]
            if not u["copies"] and s0 in heads and heads[s0] < e0:
                body = ds.docs[d][heads[s0]:e0].strip()
                if body:
                    redo.append((d, i, body))
    from common.models import load_embedder, make_encode
    from rag import index as I
    base = make_encode(load_embedder())
    Vr = I.embed([t for _, _, t in redo], base, log=None)[0]
    V = c["V"].astype(np.float64).copy()
    for (d, i, _), v in zip(redo, Vr):
        V[off[d][0] + i] = v
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    print(f"[{ds.name}] 제목 뺀 단위 {len(redo):,}개 다시 임베딩", flush=True)
    # struct(max 400) 경계: 문단 시작 위치로 대응
    sstart = collections.defaultdict(set)
    for l in open(HERE.parents[1] / "data" / "chunks" / ds.name / "struct.jsonl"):
        r = json.loads(l); sstart[r["doc_id"]].add(r["start"])
    R = collections.defaultdict(list); nreg = 0
    rng = np.random.default_rng(0)
    for d, (srec, us) in c["docs"].items():
        if len(us) < 3:
            continue
        root = SS.build_tree(ds.docs[d], srec, us)
        regs = []
        regions(root, regs)
        Vd = V[off[d][0]:off[d][1]]; tokd = np.array([u["tok"] for u in us], float)
        us0 = [u["main"][0] for u in us]
        for a_, b_, refabs in regs:
            n = b_ - a_; ref = [x - a_ for x in refabs]; K = len(ref) + 1
            if n < 3 or n > 400:
                continue
            nreg += 1
            Vx, tx = Vd[a_:b_], tokd[a_:b_]
            hyps = {"ward": ward_k(Vx, tx, K), "texttiling": texttiling_k(Vx, tx, K), "mincut": mincut_k(Vx, K),
                    "even": even_k(tx, K), "random": sorted(rng.choice(np.arange(1, n), K - 1, replace=False).tolist()),
                    "texttiling_자유(liberal)": texttiling_free(Vx, tx, 1.0), "texttiling_자유(conservative)": texttiling_free(Vx, tx, 0.5)}
            for m, h in hyps.items():
                pk, wd = pk_wd(n, ref, h)
                R[m].append((pk, wd, f1(ref, h, 0), f1(ref, h, 1), len(h), len(ref)))
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"\n## {ds.name}: 구간 {nreg:,}개 (정답 경계 평균 {np.mean([x[5] for x in R['ward']]):.1f}개, 구간 평균 단위 수 계산 생략)")
    print("방법 | Pk↓ | WindowDiff↓ | 경계 F1(정확히) | 경계 F1(±1) | 자른 수 평균")
    rows = []
    for m, v in R.items():
        v = np.array(v); rows.append({"method": m, "pk": v[:, 0].mean(), "wd": v[:, 1].mean(), "f1": v[:, 2].mean(), "f1_tol1": v[:, 3].mean(), "cuts": v[:, 4].mean(), "ref": v[:, 5].mean()})
        print(f"{m} | {v[:,0].mean():.3f} | {v[:,1].mean():.3f} | {v[:,2].mean():.3f} | {v[:,3].mean():.3f} | {v[:,4].mean():.2f}")
    (OUT / f"{ds.name}.json").write_text(json.dumps({"regions": nreg, "rows": rows}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
