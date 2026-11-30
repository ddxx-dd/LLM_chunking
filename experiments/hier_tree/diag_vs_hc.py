"""4k에서 HiChunk+AM이 우리(현재 최종안)보다 나은 질문 진단(2026-11-28). 출력만.
질문별: ERec(우리/HC), Fact-Cov(표본 400), 우리 문맥의 칸 수·이어진 덩어리 수·건드린 정답 절 수·근거 절에 쓴 예산 비율, HC 묶음 수·크기."""
import bisect, json, pickle, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree", "experiments/gen_eval"): sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)


def main():
    import improve as IM, grid as GR, tree_eval as TE, vs_hc as VH
    from bench import data as D
    from bench.hichunk_official import normalize_answer as NA
    from common.models import load_embedder, make_encode
    from rag import chunks as C
    memo = C.memo_encode(make_encode(load_embedder())); fx = lambda s: NA(s.replace(". ", "."))  # noqa: E731
    GR.register("hicbench"); docs0, qas_all = D.load("hicbench")
    texts_all = pickle.loads((HERE / "cache/hicbenchP_units.pkl").read_bytes())[0]
    o = pickle.loads((HERE / "cache/imp_forest_hicbenchP_round200e8.pkl").read_bytes()); f, texts = o["f"], o["texts"]; N = f.nodes
    qas = [q for q in qas_all if q["_id"] in set(f.leaves_of)]; lt = np.array([N[i]["tok"] for i in range(f.n)], float)
    Q = np.asarray(memo([q["input"].lower() for q in qas]), np.float32)
    ours = [x["erec"] for x in json.loads((HERE / "out/improve/full_hicbenchP_round200e8.json").read_text())["p333_bfnr"]["4096"]]
    hc = np.array(VH.hc_erec("hicbenchP", [q["_id"] for q in qas])["4096"]); ours = np.array(ours)
    hcctx = [json.loads(l)["context"] for l in open(ROOT / "experiments/hichunk/out/ctx_HC200AM_hicbench_4096.jsonl")]
    pos = {(q["_id"], q["input"]): k for k, q in enumerate(qas_all)}
    fc = {}
    for nm in ("round", "hc"):
        for l in open(ROOT / f"experiments/gen_eval/out/fc_hicbench_{nm}.jsonl"):
            r = json.loads(l)
            if r["attributed"] is not None: fc.setdefault(r["k"], {})[nm] = sum(r["attributed"]) / r["n_facts"]
    heads = {}; ft = [fx(t) for t in texts]; rows = []
    for k, q in enumerate(qas):
        d = q["_id"]; lv = sorted(f.leaves_of[d])
        if d not in heads: heads[d] = sorted(p for p, _ in TE.gold(docs0[d], texts_all[d], "#"))
        hs = heads[d]; sec = lambda i: bisect.bisect_right(hs, f.starts[i]) if hs else 0  # noqa: E731
        P = IM.path_scores(f, lv, Q[k], lt); items, _ = IM.select_bestfirst(f, lv, P, 4096, lt, noroot=True)
        cov = sorted({i for v in items for i in range(N[v]["lo"], N[v]["hi"] + 1)})
        blocks = 1 + sum(1 for a, b in zip(cov, cov[1:]) if b != a + 1) if cov else 0
        evs = [fx(e.lstrip("# ")) for e in q["evidences"] if e.strip()]
        evl = {i for i in lv if any(e and (e in ft[i] or (len(ft[i]) > 20 and ft[i] in e)) for e in evs)}
        evsec = {sec(i) for i in evl}; used = lt[cov].sum()
        hcx = hcctx[pos[(d, q["input"])]]; hp = [p for p in hcx.split("\n\n") if p.strip()]
        rows.append({"d": ours[k] - hc[k], "erec": ours[k], "hc": hc[k], "items": len(items), "blocks": blocks, "secs": len({sec(i) for i in cov}),
                     "evsecs": len(evsec), "ev_secs_hit": len(evsec & {sec(i) for i in cov}) / max(len(evsec), 1),
                     "in_evsec": lt[[i for i in cov if sec(i) in evsec]].sum() / max(used, 1), "ev_tok": lt[list(evl)].sum(), "nsec_doc": len(hs) + 1,
                     "hc_n": len(hp), "fc": fc.get(k, {})})
    R = rows; m = lambda xs, key: np.mean([x[key] for x in xs])  # noqa: E731
    groups = (("HC가 이김(ERec 차 ≤ −0.2)", [x for x in R if x["d"] <= -0.2]), ("비김", [x for x in R if abs(x["d"]) < 0.2]), ("우리가 이김(≥ 0.2)", [x for x in R if x["d"] >= 0.2]), ("전체", R))
    print("| 묶음 | 질문 | ERec 우리/HC | 우리 칸 수 | 이어진 덩어리 | 건드린 절 | 근거 절 수 | 근거 절 적중 | 예산 중 근거 절 | 근거 토큰 | HC 묶음 수 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for nm, X in groups:
        print(f"| {nm} | {len(X)} | {100*m(X,'erec'):.1f}/{100*m(X,'hc'):.1f} | {m(X,'items'):.1f} | {m(X,'blocks'):.1f} | {m(X,'secs'):.1f} | {m(X,'evsecs'):.1f} | {100*m(X,'ev_secs_hit'):.0f}% | {100*m(X,'in_evsec'):.0f}% | {np.median([x['ev_tok'] for x in X]):.0f} | {m(X,'hc_n'):.1f} |")
    F = [x for x in R if "round" in x["fc"] and "hc" in x["fc"]]
    for nm, X in (("Fact-Cov HC가 이김(≥0.2)", [x for x in F if x["fc"]["hc"] - x["fc"]["round"] >= 0.2]), ("Fact-Cov 우리가 이김", [x for x in F if x["fc"]["round"] - x["fc"]["hc"] >= 0.2])):
        print(f"{nm}: {len(X)}개, ERec 우리/HC {100*m(X,'erec'):.1f}/{100*m(X,'hc'):.1f}, 이어진 덩어리 {m(X,'blocks'):.1f}, 건드린 절 {m(X,'secs'):.1f}, 근거 절 수 {m(X,'evsecs'):.1f}, 근거 절 적중 {100*m(X,'ev_secs_hit'):.0f}%")
    print("ERec 차와 상관: " + ", ".join(f"{k} {np.corrcoef([x['d'] for x in R], [x[k] for x in R])[0,1]:+.2f}" for k in ("blocks", "secs", "evsecs", "ev_secs_hit", "in_evsec", "ev_tok", "nsec_doc")))


if __name__ == "__main__":
    main()
