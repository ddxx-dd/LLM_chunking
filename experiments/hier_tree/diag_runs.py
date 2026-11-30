"""근거 덩어리 진단(2026-11-25): 근거 잎이 문서 순서로 이어진 묶음(근거 덩어리)마다
 ① 트리에 그 덩어리와 겹침 ≥ 0.9인 칸이 있나 ② 덩어리 안 잎 중 최고 순위(찍힐 수 있나) ③ 예산 2k에서 통째/일부/못 담음.
현재(round200e8) / G1 / rcon, HiCBench. 출력만."""
import pickle, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree"): sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)

def main():
    import improve as IM, grid as GR
    from bench import data as D
    from bench.hichunk_official import normalize_answer as NA
    from common.models import load_embedder, make_encode
    from rag import chunks as C
    memo = C.memo_encode(make_encode(load_embedder())); fx = lambda s: NA(s.replace(". ", "."))  # noqa: E731
    _, qas_all = D.load("hicbench")
    for nm, tree in (("현재", "round200e8"), ("G1", "g1200e8"), ("rcon", "rcon200e8")):
        o = pickle.loads((HERE / f"cache/imp_forest_hicbenchP_{tree}.pkl").read_bytes()); f, texts = o["f"], o["texts"]; N = f.nodes
        qas = [q for q in qas_all if q["_id"] in set(f.leaves_of)]; Q = np.asarray(memo([q["input"].lower() for q in qas]), np.float32)
        lt = np.array([N[i]["tok"] for i in range(f.n)], float); ft = [fx(t) for t in texts]
        docn = {}
        for v, nd in enumerate(N): docn.setdefault(nd["doc"], []).append(v)
        R = {"runs": 0, "multi": 0, "cell": [], "rank": [], "B": {2048: [], 1024: []}, "run_tok": []}
        for k, q in enumerate(qas):
            d = q["_id"]; lv = sorted(f.leaves_of[d]); qv = Q[k]; s = {i: float(f.E[i] @ qv) for i in lv}; cache = {}
            def nsc(v):
                if v in s: return s[v]
                if v not in cache:
                    if f.ok[v]: cache[v] = float(f.E[v] @ qv)
                    else:
                        lo, hi = N[v]["lo"], N[v]["hi"]; w = lt[lo:hi + 1]; cache[v] = float(np.dot([s[i] for i in range(lo, hi + 1)], w) / w.sum())
                return cache[v]
            def ps(i):
                p1 = N[i]["parent"]; p2 = N[p1]["parent"] if p1 is not None else None
                if p2 is not None and N[p2]["parent"] is None: p2 = None
                if p1 is not None and N[p1]["parent"] is None: p1 = None
                xs = [s[i]] + [nsc(u) for u in (p1, p2) if u is not None]; return sum(xs) / len(xs)
            P = {i: ps(i) for i in lv}; order = sorted(lv, key=lambda i: -P[i]); rk = {i: j for j, i in enumerate(order)}
            evs = [fx(e.lstrip("# ")) for e in q["evidences"] if e.strip()]
            ev = sorted(i for i in lv if any(e and (e in ft[i] or (len(ft[i]) > 20 and ft[i] in e)) for e in evs))
            if not ev: continue
            runs, cur = [], [ev[0]]
            for i in ev[1:]:
                if i == cur[-1] + 1: cur.append(i)
                else: runs.append(cur); cur = [i]
            runs.append(cur); R["runs"] += len(runs); R["multi"] += len(runs) > 1
            covs = {}
            for B in (2048, 1024):
                items, _ = IM.select_bestfirst(f, lv, P, B, lt, noroot=True); cov = set()
                for v in items: cov |= set(range(N[v]["lo"], N[v]["hi"] + 1))
                covs[B] = cov
            for r in runs:
                a, b = r[0], r[-1]; rt = lt[a:b + 1].sum(); R["run_tok"].append(rt)
                if len(r) >= 2:
                    best = 0.0
                    for v in docn[d]:
                        lo, hi = N[v]["lo"], N[v]["hi"]; inter = lt[max(a, lo):min(b, hi) + 1].sum() if min(b, hi) >= max(a, lo) else 0
                        best = max(best, inter / lt[min(a, lo):max(b, hi) + 1].sum())
                    R["cell"].append(best >= 0.9)
                R["rank"].append(min(rk[i] for i in r))
                for B in (2048, 1024):
                    got = sum(i in covs[B] for i in r); R["B"][B].append("통째" if got == len(r) else ("일부" if got else "못 담음"))
        rk_ = np.array(R["rank"]); print(f"\n[{nm}] 질문 {len(qas)}개, 근거 덩어리 {R['runs']}개(질문당 {R['runs']/len(qas):.1f}개, 덩어리 2개 이상인 질문 {100*R['multi']/len(qas):.0f}%), 덩어리 크기 중앙 {np.median(R['run_tok']):.0f}토큰")
        print(f"   ① 잎 2개 이상 덩어리가 칸으로 존재(≥0.9): {100*np.mean(R['cell']):.0f}%")
        print(f"   ② 덩어리 안 최고 순위: 1~3등 {100*np.mean(rk_<3):.0f}%, 4~10등 {100*np.mean((rk_>=3)&(rk_<10)):.0f}%, 11등 밖 {100*np.mean(rk_>=10):.0f}%")
        for B in (2048, 1024):
            x = R["B"][B]; print(f"   ③ 예산 {B}: 통째 {100*x.count('통째')/len(x):.0f}%, 일부 {100*x.count('일부')/len(x):.0f}%, 못 담음 {100*x.count('못 담음')/len(x):.0f}%")

if __name__ == "__main__":
    main()
