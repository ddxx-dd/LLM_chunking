"""오라클 분해(2026-11-23): 최종안(round200 + 경로 p433 + m05)에서 결정 A(넓힐지)·B(얼마나)·찍기를 각각 완벽하게 하면 근거 회수가 얼마나 오르나.
근거 회수 = 근거 문장 중 담은 잎 안에 통째로 든 비율(잎 기준 계산, 모든 판에 같은 계산). HiCBench 평가 110편, 예산 4k·2k. 결과 표는 B 절반·전체.
"""
import json, pickle, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree"): sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)

def main(tree="round200"):
    from bench import data as D
    from bench.hichunk_official import normalize_answer as NA
    from common.models import load_embedder, make_encode
    from rag import chunks as C
    import score as SC
    o = pickle.loads((HERE / f"cache/imp_forest_hicbench_{tree}.pkl").read_bytes()); f, texts = o["f"], o["texts"]; nodes = f.nodes
    _, qas_all = D.load("hicbench"); qas = [q for q in qas_all if q["_id"] in set(f.leaves_of)]
    memo = C.memo_encode(make_encode(load_embedder())); Q = np.asarray(memo([q["input"].lower() for q in qas]), np.float32)
    ltok = np.array([nodes[i]["tok"] for i in range(f.n)], float); fx = lambda s: NA(s.replace(". ", "."))  # noqa: E731
    H = SC.halves([q["_id"] for q in qas]); MODES = ["현재", "오라클 A(넓힐지)", "오라클 B(얼마나)", "오라클 A+B", "오라클 찍기"]
    res = {B: {m: [] for m in MODES} for B in (4096, 2048)}
    for k, q in enumerate(qas):
        d = q["_id"]; lv = f.leaves_of[d]; qv = Q[k]; s = np.full(len(nodes), -9.0); s[lv] = f.E[lv] @ qv; cache = {}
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
        evm = {j: {i for i in lv if e and e in fx(texts[i])} for j, e in enumerate(evs)}
        evl = set().union(*evm.values()) if evm else set()
        lca = None
        if evl:
            lca = min(evl)
            while not (nodes[lca]["lo"] <= min(evl) and max(evl) <= nodes[lca]["hi"]): lca = nodes[lca]["parent"]
        order_all = sorted(lv, key=lambda i: -ps(i))[:128]
        for Bud in (4096, 2048):
            for mode in MODES:
                order = [i for i in order_all if i in evl] if mode == "오라클 찍기" else order_all
                items, used, covered, seen = [], 0.0, set(), set()     # covered = 실제로 담은 잎, seen = 이미 출발점으로 쓴 잎
                def add(cands):
                    nonlocal used
                    for c in cands:
                        if c in covered: continue
                        if used + ltok[c] > Bud: return
                        items.append(c); used += ltok[c]; covered.add(c)
                for leaf in order:
                    if used >= Bud: break
                    if leaf in covered or leaf in seen: continue
                    is_ev = leaf in evl
                    if mode in ("오라클 B(얼마나)", "오라클 A+B") and is_ev:      # 근거면 근거를 모두 담는 칸, 넘치면 그 안에서 가까운 순서
                        lo, hi = nodes[lca]["lo"], nodes[lca]["hi"]; p0 = leaf
                        seq = sorted(range(lo, hi + 1), key=lambda i: abs(i - p0)); add(seq); seen.add(leaf); continue
                    if mode in ("오라클 A(넓힐지)", "오라클 A+B") and not is_ev:
                        add([leaf]); seen.add(leaf); continue
                    cur = leaf                                                        # 현재 규칙
                    while nodes[cur]["parent"] is not None:
                        P = nodes[cur]["parent"]; lo, hi = nodes[P]["lo"], nodes[P]["hi"]; w = ltok[lo:hi + 1]
                        if float((s[lo:hi + 1] * w).sum() / w.sum()) < s[leaf] - 0.05: break
                        if used + sum(ltok[i] for i in range(lo, hi + 1) if i not in covered) > Bud: break
                        cur = P
                    add(range(nodes[cur]["lo"], nodes[cur]["hi"] + 1)); seen.add(leaf)
                rec = sum(any(i in covered for i in evm[j]) for j in evm) / max(len(evs), 1)
                res[Bud][mode].append(rec)
    for Bud in (4096, 2048):
        print(f"\n### 예산 {Bud}: 근거 회수(잎 기준) — B 절반 / 전체")
        base = np.array(res[Bud]["현재"])
        for m in MODES:
            x = np.array(res[Bud][m]); print(f"| {m} | {100*x[H['B']].mean():.1f} / {100*x.mean():.1f} | 현재 대비 {100*(x-base).mean():+.1f} |")

if __name__ == "__main__":
    main()
