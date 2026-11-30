"""최종안 파이프라인 진단(2026-11-23): 트리 형성 → 경로 점수 찍기 → 올라가기, 단계별 손실 위치. HiCBench 평가 110편.
트리: base(이전 목차 트리) vs round200(최종안). 찍기 p433, 올라가기 m05, 예산 4k·2k.
"""
import json, pickle, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree"): sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)
import score as SC

def run(tree, Bud):
    from bench import data as D
    from bench.hichunk_official import normalize_answer as NA
    from common.models import load_embedder, make_encode
    from rag import chunks as C
    o = pickle.loads((HERE / f"cache/imp_forest_hicbench_{tree}.pkl").read_bytes()); f, texts = o["f"], o["texts"]
    _, qas_all = D.load("hicbench"); qas = [q for q in qas_all if q["_id"] in set(f.leaves_of)]
    memo = C.memo_encode(make_encode(load_embedder())); Q = np.asarray(memo([q["input"].lower() for q in qas]), np.float32)
    g = json.loads((HERE / f"out/improve/gates_hicbench_{tree}.json").read_text())
    er = np.array(g["p433_m05"][str(Bud)]); nodes = f.nodes; ltok = np.array([nodes[i]["tok"] for i in range(f.n)], float)
    fx = lambda s: NA(s.replace(". ", "."))  # noqa: E731
    R = []
    for k, q in enumerate(qas):
        qv = Q[k]; d = q["_id"]; lv = f.leaves_of[d]; s = np.full(len(nodes), -9.0); s[lv] = f.E[lv] @ qv; cache = {}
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
        order = sorted(lv, key=lambda i: -ps(i))[:128]; rank = {l: r for r, l in enumerate(order)}
        evs = [fx(e.lstrip("# ")) for e in q["evidences"] if e.strip()]
        evl = [i for i in lv if any(e and e in fx(texts[i]) for e in evs)]
        # 올라가기 추적(improve.select_gen + m05와 같은 규칙)
        items, used, covered, log = [], 0, set(), []
        for leaf in order:
            if used >= Bud: break
            if leaf in covered: continue
            cur, why, ups = leaf, "뿌리", 0
            while nodes[cur]["parent"] is not None:
                P = nodes[cur]["parent"]; lo, hi = nodes[P]["lo"], nodes[P]["hi"]; w = ltok[lo:hi + 1]
                if float((s[lo:hi + 1] * w).sum() / w.sum()) < s[leaf] - 0.05: why = "기준"; break
                ins = [it for it in items if lo <= nodes[it]["lo"] and nodes[it]["hi"] <= hi]
                if used + nodes[P]["tok"] - sum(nodes[it]["tok"] for it in ins) > Bud: why = "예산"; break
                cur = P; ups += 1
            N = nodes[cur]; ins = [it for it in items if N["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= N["hi"]]
            items = [it for it in items if it not in ins] + [cur]; used += N["tok"] - sum(nodes[it]["tok"] for it in ins)
            covered |= set(range(N["lo"], N["hi"] + 1)); log.append((leaf in evl, why, ups, N["tok"]))
        sel = covered; ev_in = [i for i in evl if i in sel]
        lca = None
        if evl:
            lca = evl[0]
            while not (nodes[lca]["lo"] <= min(evl) and max(evl) <= nodes[lca]["hi"]): lca = nodes[lca]["parent"]
        waste = sum(nodes[it]["tok"] for it in items if not any(nodes[it]["lo"] <= i <= nodes[it]["hi"] for i in evl)) / max(used, 1)
        R.append({"erec": er[k], "n_evl": len(evl), "ev_tok": float(sum(ltok[evl])) if evl else 0, "lca_tok": nodes[lca]["tok"] if lca is not None else np.nan,
                  "best": min(rank.get(i, 999) for i in evl) if evl else 999, "frac_in": len(ev_in) / len(evl) if evl else np.nan,
                  "anchors": len(log), "ev_anchor_up": [u for e, w_, u, t in log if e], "ev_anchor_stop": [w_ for e, w_, u, t in log if e],
                  "up_rate": np.mean([u > 0 for e, w_, u, t in log]), "waste": waste, "leaf_mean": float(np.mean(ltok[lv]))})
    return R, g["_q_doc"]

def summarize(R, name):
    a = lambda k: np.array([r[k] for r in R], float)  # noqa: E731
    ok = ~np.isnan(a("frac_in"))
    ups = [u for r in R for u in r["ev_anchor_up"]]; stops = [w for r in R for w in r["ev_anchor_stop"]]
    return {"트리": name, "ERec": 100 * a("erec").mean(), "완전 회수": 100 * np.mean(a("erec") >= .999),
            "근거 잎 수(중앙)": np.median(a("n_evl")[ok]), "근거 잎 1개 크기(평균)": np.nanmean(a("ev_tok")[ok] / a("n_evl")[ok]),
            "근거 모두 담는 칸(중앙 토큰)": np.nanmedian(a("lca_tok")), "근거 잎 최고 순위(중앙)": np.median(a("best")[ok]),
            "근거 잎 중 담은 비율": 100 * np.nanmean(a("frac_in")), "찍은 잎 수(중앙)": np.median(a("anchors")),
            "근거 잎에서 출발해 올라간 비율": 100 * np.mean([u > 0 for u in ups]) if ups else np.nan,
            "근거 잎 출발 평균 올라간 단계": np.mean(ups) if ups else np.nan,
            "근거 잎에서 기준 때문에 멈춤": 100 * np.mean([w == "기준" for w in stops]), "근거 잎에서 예산 때문에 멈춤": 100 * np.mean([w == "예산" for w in stops]),
            "근거 없는 칸이 쓴 예산": 100 * a("waste").mean()}

if __name__ == "__main__":
    for Bud in (4096, 2048):
        rows = []
        for t, nm in (("base", "이전 목차 트리"), ("round200", "최종안 라운드")):
            R, _ = run(t, Bud); rows.append(summarize(R, nm)); json.dump(R, open(HERE / f"out/diag_{t}_{Bud}.json", "w"), default=float)
        print(f"\n### 예산 {Bud}")
        for k in rows[0]:
            print(f"| {k} | " + " | ".join(f"{r[k]:.1f}" if isinstance(r[k], (float, np.floating)) else str(r[k]) for r in rows) + " |")
