"""C 진단(2026-11-28): 놓친 근거 잎이 "조상 칸은 두드러지는데 잎이 낮아 밀린" 경우인가, 그 조상은 동질적인가. 출력만.
- 칸 점수: 임베딩 있는 칸은 코사인, 없으면 잎 점수 토큰 가중 평균(경로 점수와 같은 정의)
- 두드러짐: 같은 문서에서 크기가 비슷한 칸(0.5~2배, 뿌리 제외) 중 백분위
- 동질성 h(칸) = 칸 안 잎 임베딩끼리 평균 쌍별 코사인(Bendersky–Kurland h[interPsg]), 같은 문서·비슷한 크기 칸 중 백분위
비교 묶음: ① 놓친 근거 잎 ② 담지 않은 비근거 잎(끌어올리면 오히려 방해가 될 후보)"""
import json, pickle, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree"): sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)


def run(ds, base, memo, B=4096):
    import improve as IM, grid as GR
    from bench import data as D
    from bench.hichunk_official import normalize_answer as NA
    fx = lambda s: NA(s.replace(". ", "."))  # noqa: E731
    GR.register(base); _, qas_all = D.load(base)
    o = pickle.loads((HERE / f"cache/imp_forest_{ds}_round200e8.pkl").read_bytes()); f, texts = o["f"], o["texts"]; N = f.nodes
    qas = [q for q in qas_all if q["_id"] in set(f.leaves_of)]; lt = np.array([N[i]["tok"] for i in range(f.n)], float)
    Q = np.asarray(memo([q["input"].lower() for q in qas]), np.float32); ft = [fx(t) for t in texts]
    dn = {}
    for v, nd in enumerate(N): dn.setdefault(nd["doc"], []).append(v)
    H = {}                                                                  # 동질성(질문 무관) 미리
    for d, vs in dn.items():
        for v in vs:
            lo, hi = N[v]["lo"], N[v]["hi"]
            if hi > lo and N[v]["parent"] is not None:
                X = f.E[lo:hi + 1]; S = X @ X.T; m = hi - lo + 1; H[v] = (S.sum() - m) / (m * (m - 1))
    out = {"ev": [], "ne": []}
    for k, q in enumerate(qas):
        d = q["_id"]; lv = sorted(f.leaves_of[d]); qv = Q[k]; s = {i: float(f.E[i] @ qv) for i in lv}
        def sc(v):
            if v in s: return s[v]
            if f.ok[v]: return float(f.E[v] @ qv)
            lo, hi = N[v]["lo"], N[v]["hi"]; return float(np.dot([s[i] for i in range(lo, hi + 1)], lt[lo:hi + 1]) / lt[lo:hi + 1].sum())
        cells = [v for v in dn[d] if N[v]["parent"] is not None and v not in s]; csc = {v: sc(v) for v in cells}
        ctk = np.array([N[u]["tok"] for u in cells]); cs = np.array([csc[u] for u in cells]); ch = np.array([H.get(u, np.nan) for u in cells]); memo_p = {}
        def prom(v):
            if v not in memo_p:
                m_ = (ctk >= 0.5 * N[v]["tok"]) & (ctk <= 2 * N[v]["tok"]); hh = ch[m_]; hh = hh[~np.isnan(hh)]
                memo_p[v] = (float(np.mean(cs[m_] <= csc[v])), float(np.mean(hh <= H[v])) if v in H and len(hh) else np.nan)
            return memo_p[v]
        P = IM.path_scores(f, lv, qv, lt); items, _ = IM.select_bestfirst(f, lv, P, B, lt, noroot=True)
        cov = {i for v in items for i in range(N[v]["lo"], N[v]["hi"] + 1)}
        evs = [fx(e.lstrip("# ")) for e in q["evidences"] if e.strip()]
        evl = {i for i in lv if any(e and (e in ft[i] or (len(ft[i]) > 20 and ft[i] in e)) for e in evs)}
        lp = {i: np.mean([s[j] <= s[i] for j in lv]) for i in lv}
        for i in lv:
            if i in cov: continue
            anc = []; v = N[i]["parent"]
            while v is not None and N[v]["parent"] is not None: anc.append(v); v = N[v]["parent"]
            if not anc: continue
            pr = [prom(a) for a in anc[:2]]                                 # 부모·조부모
            best = max(range(len(pr)), key=lambda j: pr[j][0])
            out["ev" if i in evl else "ne"].append((lp[i], pr[best][0], pr[best][1], H.get(anc[best], np.nan)))
    print(f"\n######## {base} 예산 {B}: 담지 않은 잎 — 근거 {len(out['ev'])}개, 비근거 {len(out['ne'])}개")
    print("| 묶음 | 잎 백분위(중앙) | 조상 두드러짐 백분위(중앙) | '조상 상위 20% & 잎 하위 절반' 비율 | 그 조상의 동질성 백분위(중앙) | 동질성 상위 절반 & 위 조건 |")
    print("|---|---|---|---|---|---|")
    for key, nm in (("ev", "놓친 근거 잎"), ("ne", "안 담은 비근거 잎")):
        X = np.array(out[key]); a = (X[:, 1] >= 0.8) & (X[:, 0] < 0.5)
        print(f"| {nm} | {100*np.median(X[:,0]):.0f} | {100*np.median(X[:,1]):.0f} | {100*a.mean():.0f}% | {100*np.nanmedian(X[a,2]) if a.any() else float('nan'):.0f} | {100*np.mean(a & (X[:,2] >= 0.5)):.0f}% |")


def main():
    from common.models import load_embedder, make_encode
    from rag import chunks as C
    memo = C.memo_encode(make_encode(load_embedder()))
    run("hicbenchP", "hicbench", memo)


if __name__ == "__main__":
    main()
