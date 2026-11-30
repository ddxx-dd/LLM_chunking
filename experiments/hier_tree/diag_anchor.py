"""출발점(찍기) 진단(2026-11-23): 최종안 4k에서 실제 출발점이 된 잎들 중 근거가 아닌 잎은 어떤 잎인가(정답 기준)."""
import json, pickle, sys, collections
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree"): sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)

def main(Bud=4096):
    from bench import data as D
    from bench.hichunk_official import normalize_answer as NA
    from common.models import load_embedder, make_encode
    from rag import chunks as C
    import nohead as N, phase2 as P2
    o = pickle.loads((HERE / "cache/imp_forest_hicbench_round200.pkl").read_bytes()); f, texts = o["f"], o["texts"]; nodes = f.nodes
    docs0, qas_all = D.load("hicbench"); qas = [q for q in qas_all if q["_id"] in set(f.leaves_of)]
    texts_all = pickle.loads((P2.CACHE / "p2_hicbench_nohead.pkl").read_bytes())[0]
    memo = C.memo_encode(make_encode(load_embedder())); Q = np.asarray(memo([q["input"].lower() for q in qas]), np.float32)
    ltok = np.array([nodes[i]["tok"] for i in range(f.n)], float); fx = lambda s: NA(s.replace(". ", "."))  # noqa: E731
    sec_of = {}
    for d in f.leaves_of:
        t = texts_all[d]; _, g = N.strip_heads(docs0[d]); g = sorted(g); L = len(t); secs = []
        for i, (a, _, l) in enumerate(g):
            e = next((g[j][0] for j in range(i + 1, len(g)) if g[j][2] <= l), L); secs.append((a, e, l))
        leafs = [x for x in secs if not any(y != x and x[0] <= y[0] < x[1] for y in secs)] or [(0, L, 1)]   # 가장 작은(하위) 절
        sec_of[d] = lambda pos, leafs=leafs: next((k for k, (a, e, l) in enumerate(leafs) if a <= pos < e), -1)
    cat = collections.Counter(); tok = collections.Counter(); per_q = []; rank_stats = []
    for k, q in enumerate(qas):
        d = q["_id"]; lv = f.leaves_of[d]; pos = {l: i for i, l in enumerate(lv)}; qv = Q[k]; s = np.full(len(nodes), -9.0); s[lv] = f.E[lv] @ qv; cache = {}
        def nsc(v):
            if v not in cache:
                if v < f.n: cache[v] = s[v]
                elif f.ok[v]: cache[v] = float(f.E[v] @ qv)
                else:
                    lo, hi = nodes[v]["lo"], nodes[v]["hi"]; w = ltok[lo:hi + 1]; cache[v] = float((s[lo:hi + 1] * w).sum() / w.sum())
            return cache[v]
        def ps(v):
            p1 = nodes[v]["parent"]; p2 = nodes[p1]["parent"] if p1 is not None else None; ws, val = .4, .4 * nsc(v)
            if p1 is not None: ws += .3; val += .3 * nsc(p1)
            if p2 is not None: ws += .3; val += .3 * nsc(p2)
            return val / ws
        evs = [fx(e.lstrip("# ")) for e in q["evidences"] if e.strip()]
        evl = {i for i in lv if any(e and e in fx(texts[i]) for e in evs)}
        if not evl: continue
        evsec = {sec_of[d](f.starts[i]) for i in evl}
        order = sorted(lv, key=lambda i: -ps(i))[:128]; rk = {l: r for r, l in enumerate(order)}
        rank_stats.append((len(evl), sum(rk.get(i, 999) < 10 for i in evl), sum(rk.get(i, 999) < 20 for i in evl)))
        used, covered, n_an, n_non = 0.0, set(), 0, 0
        for leaf in order:
            if used >= Bud: break
            if leaf in covered: continue
            cur = leaf
            while nodes[cur]["parent"] is not None:
                P = nodes[cur]["parent"]; lo, hi = nodes[P]["lo"], nodes[P]["hi"]; w = ltok[lo:hi + 1]
                if float((s[lo:hi + 1] * w).sum() / w.sum()) < s[leaf] - 0.05: break
                if used + sum(ltok[i] for i in range(lo, hi + 1) if i not in covered) > Bud: break
                cur = P
            take = [i for i in range(nodes[cur]["lo"], nodes[cur]["hi"] + 1) if i not in covered]; t = 0.0
            for c in take:
                if used + ltok[c] > Bud: break
                used += ltok[c]; t += ltok[c]; covered.add(c)
            covered.add(leaf); n_an += 1
            if leaf in evl: c_ = "근거 잎"
            else:
                n_non += 1; dist = min(abs(pos[leaf] - pos[e]) for e in evl)
                insec = sec_of[d](f.starts[leaf]) in evsec
                c_ = ("근거 아님: 근거 절 안" if insec else ("근거 아님: 근거 바로 옆(1~3잎)" if dist <= 3 else "근거 아님: 떨어진 곳(다른 절)"))
            cat[c_] += 1; tok[c_] += t
        per_q.append((n_an, n_non))
    tc = sum(tok.values()); cc = sum(cat.values())
    print(f"질문 {len(per_q)}개, 출발점 수 중앙 {np.median([a for a, _ in per_q]):.0f}, 그중 근거 아닌 출발점 중앙 {np.median([b for _, b in per_q]):.0f}")
    print("| 출발점 종류 | 출발점 비율 | 쓴 예산 비율 |")
    for c_ in sorted(cat): print(f"| {c_} | {100*cat[c_]/cc:.0f}% | {100*tok[c_]/tc:.0f}% |")
    r = np.array(rank_stats); print(f"근거 잎 수 중앙 {np.median(r[:,0]):.0f}, 그중 상위 10등 안 중앙 {np.median(r[:,1]):.0f}, 상위 20등 안 중앙 {np.median(r[:,2]):.0f}")

if __name__ == "__main__":
    main()
