"""1단계(2026-11-28): 우리가 이기는/지는 질문에서 양쪽 문맥 비교. HC 문맥은 잎 글이 문맥에 통째로 들어 있는지로 잎 단위 덮개를 복원.
지표: 근거 절 적중률, 예산 중 근거 절 비율, 건드린 절 수, 가장 큰 연속 덩어리(토큰), 덩어리 수. 출력만."""
import bisect, json, pickle, re, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree"): sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)


def SQ(s): return re.sub(r"[^0-9a-z]", "", s.lower())


def blocks(cov, lt):
    cov = sorted(cov)
    if not cov: return 0, 0.0
    bl, cur, best = 1, lt[cov[0]], lt[cov[0]]
    for a, b in zip(cov, cov[1:]):
        if b == a + 1: cur += lt[b]
        else: bl += 1; cur = lt[b]
        best = max(best, cur)
    return bl, best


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
    ours = np.array([x["erec"] for x in json.loads((HERE / "out/improve/full_hicbenchP_round200e8.json").read_text())["p333_bfnr"]["4096"]])
    hc = np.array(VH.hc_erec("hicbenchP", [q["_id"] for q in qas])["4096"])
    hcctx = [json.loads(l)["context"] for l in open(ROOT / "experiments/hichunk/out/ctx_HC200AM_hicbench_4096.jsonl")]
    pos = {(q["_id"], q["input"]): k for k, q in enumerate(qas_all)}
    ft = [fx(t) for t in texts]; heads = {}; rows = []
    for k, q in enumerate(qas):
        d = q["_id"]; lv = sorted(f.leaves_of[d])
        if d not in heads: heads[d] = sorted(p for p, _ in TE.gold(docs0[d], texts_all[d], "#"))
        hs = heads[d]; sec = lambda i: bisect.bisect_right(hs, f.starts[i])  # noqa: E731
        P = IM.path_scores(f, lv, Q[k], lt); items, _ = IM.select_bestfirst(f, lv, P, 4096, lt, noroot=True)
        cov_o = {i for v in items for i in range(N[v]["lo"], N[v]["hi"] + 1)}
        H = SQ(hcctx[pos[(d, q["input"])]]); cov_h = set()            # 잎을 줄·문장 조각으로 나눠, 글자 기준 절반 이상이 HC 문맥에 있으면 덮인 잎
        for i in lv:
            ps = [SQ(x) for x in re.split(r"\n+|(?<=[.!?])\s+", texts[i])]; ps = [x for x in ps if len(x) > 8]
            if ps and sum(len(x) for x in ps if x in H) >= 0.5 * sum(len(x) for x in ps): cov_h.add(i)
        evs = [fx(e.lstrip("# ")) for e in q["evidences"] if e.strip()]
        evl = {i for i in lv if any(e and (e in ft[i] or (len(ft[i]) > 20 and ft[i] in e)) for e in evs)}
        evsec = {sec(i) for i in evl}; r = {"d": ours[k] - hc[k], "o": ours[k], "h": hc[k], "evsec": len(evsec), "nsec": len(hs) + 1}
        for tag, cov in (("o", cov_o), ("h", cov_h)):
            used = lt[list(cov)].sum() if cov else 1
            r[tag + "_hit"] = len(evsec & {sec(i) for i in cov}) / max(len(evsec), 1)
            r[tag + "_inev"] = lt[[i for i in cov if sec(i) in evsec]].sum() / used
            r[tag + "_evleaf"] = len(evl & cov) / max(len(evl), 1)
            r[tag + "_secs"] = len({sec(i) for i in cov}); r[tag + "_bl"], r[tag + "_big"] = blocks(cov, lt); r[tag + "_tok"] = used
            # 근거 절을 일부만 담음: 건드린 근거 절 중 그 절 근거 잎을 다 담지 못한 비율
            part = [c for c in evsec if any(sec(i) == c for i in cov)]
            r[tag + "_partial"] = np.mean([not all(i in cov for i in evl if sec(i) == c) for c in part]) if part else np.nan
        rows.append(r)
    X = rows; m = lambda xs, key: np.nanmean([x[key] for x in xs])  # noqa: E731
    G = (("HC가 이김", [x for x in X if x["d"] <= -0.2]), ("비김", [x for x in X if abs(x["d"]) < 0.2]), ("우리가 이김", [x for x in X if x["d"] >= 0.2]))
    print("| 묶음 | 질문 | ERec 우리/HC | 근거 절 수 | 근거 절 적중 우리/HC | 근거 잎 회수 우리/HC | 예산 중 근거 절 우리/HC | 건드린 절 우리/HC | 덩어리 수 우리/HC | 가장 큰 덩어리 우리/HC | 근거 절 일부만 담음 우리/HC | 덮개 토큰 우리/HC |")
    print("|" + "---|" * 12)
    for nm, Y in G:
        print(f"| {nm} | {len(Y)} | {100*m(Y,'o'):.0f}/{100*m(Y,'h'):.0f} | {m(Y,'evsec'):.1f} | {100*m(Y,'o_hit'):.0f}/{100*m(Y,'h_hit'):.0f}% | {100*m(Y,'o_evleaf'):.0f}/{100*m(Y,'h_evleaf'):.0f}% | {100*m(Y,'o_inev'):.0f}/{100*m(Y,'h_inev'):.0f}% | {m(Y,'o_secs'):.0f}/{m(Y,'h_secs'):.0f} | {m(Y,'o_bl'):.1f}/{m(Y,'h_bl'):.1f} | {m(Y,'o_big'):.0f}/{m(Y,'h_big'):.0f} | {100*m(Y,'o_partial'):.0f}/{100*m(Y,'h_partial'):.0f}% | {m(Y,'o_tok'):.0f}/{m(Y,'h_tok'):.0f} |")
    print("\n점검: 전체 근거 잎 회수 우리 %.1f / HC %.1f (ERec 우리 %.1f / HC %.1f)" % (100*m(X,'o_evleaf'), 100*m(X,'h_evleaf'), 100*m(X,'o'), 100*m(X,'h')))
    pickle.dump(rows, open(HERE / "out/diag_win_rows.pkl", "wb"))


if __name__ == "__main__":
    main()
