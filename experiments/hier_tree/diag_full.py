"""전체 원인 진단(2026-11-25): 현재(round200e8) vs G1(g1200e8), HiCBench·GutenQA(문장 단위), 예산 4k/2k/1k.
최종 규칙(p333_bfnr) 그대로 재현. 근거 단위 = 근거 잎(근거 문장을 통째로 담거나 근거 문장 안에 통째로 들어가는 잎).
 1) 질문별 실패 유형   2) 예산 사용처   3) 상한 분해(잎 오라클 / 트리 오라클 / 실제)   4) 넓히기 부족 질문의 원인
출력만(보고서 파일 없음).
"""
import heapq, json, pickle, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree"): sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)
BUD = (4096, 2048, 1024)


def run(ds, base, tree, memo):
    import improve as IM, grid as GR
    from bench import data as D
    from bench.hichunk_official import normalize_answer as NA
    GR.register(base); fx = lambda s: NA(s.replace(". ", "."))  # noqa: E731
    o = pickle.loads((HERE / f"cache/imp_forest_{ds}_{tree}.pkl").read_bytes()); f, texts = o["f"], o["texts"]; N = f.nodes
    _, qas_all = D.load(base); qas = [q for q in qas_all if q["_id"] in set(f.leaves_of)]
    Q = np.asarray(memo([q["input"].lower() for q in qas]), np.float32); lt = np.array([N[i]["tok"] for i in range(f.n)], float)
    er = json.loads((HERE / f"out/improve/full_{ds}_{tree}.json").read_text())["p333_bfnr"]
    ft = [fx(t) for t in texts]; kids = {}
    for v, nd in enumerate(N):
        if nd["parent"] is not None: kids.setdefault(nd["parent"], []).append(v)
    docnodes = {}
    for v, nd in enumerate(N): docnodes.setdefault(nd["doc"], []).append(v)
    out = {B: [] for B in BUD}
    for k, q in enumerate(qas):
        d = q["_id"]; lv = f.leaves_of[d]; qv = Q[k]; s = {i: float(f.E[i] @ qv) for i in lv}; cache = {}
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
        P = {i: ps(i) for i in lv}
        evs = [fx(e.lstrip("# ")) for e in q["evidences"] if e.strip()]
        evl = {i for i in lv if any(e and (e in ft[i] or (len(ft[i]) > 20 and ft[i] in e)) for e in evs)}
        if not evl: continue
        ev_tok = lt[list(evl)].sum(); order = sorted(lv, key=lambda i: -P[i]); rk = {i: j for j, i in enumerate(order)}
        mean = lambda v: float(np.dot([P[i] for i in range(N[v]["lo"], N[v]["hi"] + 1)], lt[N[v]["lo"]:N[v]["hi"] + 1]) / lt[N[v]["lo"]:N[v]["hi"] + 1].sum())  # noqa: E731
        root = next(v for v in docnodes[d] if N[v]["parent"] is None)
        for B in BUD:
            items, _ = IM.select_bestfirst(f, lv, P, B, lt, noroot=True)
            cov = set()
            for v in items: cov |= set(range(N[v]["lo"], N[v]["hi"] + 1))
            got = evl & cov; used = sum(N[v]["tok"] for v in items)
            ev_in = lt[list(got)].sum() if got else 0.0
            side = sum(N[v]["tok"] for v in items if any(N[v]["lo"] <= i <= N[v]["hi"] for i in evl)) - ev_in
            waste = sum(N[v]["tok"] for v in items if not any(N[v]["lo"] <= i <= N[v]["hi"] for i in evl))
            # 잎 오라클: 근거 잎만(작은 것부터) 예산까지
            lo_, acc = 0.0, 0
            for i in sorted(evl, key=lambda i: lt[i]):
                if acc + lt[i] <= B: acc += lt[i]; lo_ += 1
            leaf_or = lo_ / len(evl)
            # 트리 오라클(탐욕 근사): 문서의 모든 칸(뿌리 제외) 중 '새로 얻는 근거 잎 수 / 새로 쓰는 토큰'이 큰 것부터, 겹치지 않게
            tcov, tused = set(), 0.0
            cand = [v for v in docnodes[d] if v != root and any(N[v]["lo"] <= i <= N[v]["hi"] for i in evl)]
            while True:
                best = None
                for v in cand:
                    rng = set(range(N[v]["lo"], N[v]["hi"] + 1)); new = rng - tcov
                    if not new: continue
                    add = lt[list(new)].sum(); gain = len((rng & evl) - tcov)
                    if gain == 0 or tused + add > B: continue
                    r = gain / add
                    if best is None or r > best[0]: best = (r, v, add, rng)
                if best is None: break
                tcov |= best[3]; tused += best[2]
            tree_or = len(evl & tcov) / len(evl)
            r = {"erec": er[str(B)][k]["erec"], "cov": len(got) / len(evl), "leaf_or": leaf_or, "tree_or": tree_or,
                 "ev": ev_in / used if used else 0, "side": side / used if used else 0, "waste": waste / used if used else 0,
                 "n_items": len(items), "first_rank": min(rk[i] for i in evl), "ev_tok": ev_tok}
            if not got: r["type"] = "찍기 실패"
            elif got == evl: r["type"] = "완전 회수"
            elif ev_tok > B: r["type"] = "예산 부족"
            else: r["type"] = "넓히기 부족"
            if r["type"] == "넓히기 부족":                                    # 근거 잎을 담고도 왜 덜 올라갔나
                stop = []
                for v in items:
                    if not any(N[v]["lo"] <= i <= N[v]["hi"] for i in evl): continue
                    p = N[v]["parent"]
                    if p is None or N[p]["parent"] is None: stop.append("뿌리 바로 아래"); continue
                    newtok = sum(lt[i] for i in range(N[p]["lo"], N[p]["hi"] + 1) if i not in cov)
                    newev = len({i for i in range(N[p]["lo"], N[p]["hi"] + 1) if i in evl} - cov)
                    if newev == 0: stop.append("부모에 더 얻을 근거 없음")
                    elif newtok > B - used + 1e-9: stop.append("부모가 남은 예산보다 큼")
                    else: stop.append("부모 점수가 다른 후보보다 낮음")
                r["stop"] = stop
            out[B].append(r)
    return out


def main():
    from common.models import load_embedder, make_encode
    from rag import chunks as C
    memo = C.memo_encode(make_encode(load_embedder()))
    for ds, base in (("hicbenchP", "hicbench"), ("gutenqa25P", "gutenqa25")):
        R = {nm: run(ds, base, t, memo) for nm, t in (("현재", "round200e8"), ("G1", "g1200e8"))}
        print(f"\n################ {base}")
        for B in BUD:
            print(f"\n=== 예산 {B} ===")
            print("| 트리 | ERec | 근거 잎 회수 | 잎 오라클 | 트리 오라클 | 실제−트리 오라클 | 트리 오라클−잎 오라클 | 완전 / 찍기 실패 / 예산 부족 / 넓히기 부족 | 예산: 근거 / 곁가지 / 낭비 | 첫 근거 순위(중앙) |")
            print("|---|---|---|---|---|---|---|---|---|---|")
            for nm, out in R.items():
                X = out[B]; m = lambda k: 100 * np.mean([x[k] for x in X])  # noqa: E731
                ty = [x["type"] for x in X]; c = lambda t: 100 * ty.count(t) / len(ty)  # noqa: E731
                print(f"| {nm} | {m('erec'):.1f} | {m('cov'):.1f} | {m('leaf_or'):.1f} | {m('tree_or'):.1f} | {m('cov') - m('tree_or'):+.1f} | {m('tree_or') - m('leaf_or'):+.1f} | "
                      f"{c('완전 회수'):.0f} / {c('찍기 실패'):.0f} / {c('예산 부족'):.0f} / {c('넓히기 부족'):.0f}% | {m('ev'):.0f} / {m('side'):.0f} / {m('waste'):.0f}% | {np.median([x['first_rank'] for x in X]):.0f} |")
            for nm, out in R.items():
                st = [s for x in out[B] if x["type"] == "넓히기 부족" for s in x["stop"]]
                if st:
                    u = {k: 100 * st.count(k) / len(st) for k in ("부모 점수가 다른 후보보다 낮음", "부모가 남은 예산보다 큼", "부모에 더 얻을 근거 없음", "뿌리 바로 아래")}
                    print(f"   [{nm}] 넓히기 부족 질문에서 근거 칸이 멈춘 이유: " + ", ".join(f"{k} {v:.0f}%" for k, v in u.items()))
                for ty in ("찍기 실패", "예산 부족", "넓히기 부족"):
                    X = [x for x in out[B] if x["type"] == ty]
                    if X: print(f"   [{nm}] {ty} {len(X)}개: 근거 토큰 중앙 {np.median([x['ev_tok'] for x in X]):.0f}, 첫 근거 순위 중앙 {np.median([x['first_rank'] for x in X]):.0f}, 근거 잎 회수 {100*np.mean([x['cov'] for x in X]):.0f}%, 트리 오라클 {100*np.mean([x['tree_or'] for x in X]):.0f}%")


if __name__ == "__main__":
    main()
