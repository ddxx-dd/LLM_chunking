"""여러 지표 표(2026-11-24): python metrics_table.py 데이터:트리 규칙1,규칙2,... [기준규칙]
지표(×100): ERec(근거 회수, 4k/2k/1k), 완전 회수(근거 100% 담은 질문, 4k), F1(4k, ERec·근거 밀도의 조화평균), 근거 밀도(4k),
           MRR@10(잎 순위에서 첫 근거 잎, 담기 전 단계), R@10(근거 잎 중 상위 10개 안 비율).
근거 잎 = 근거 문장을 통째로 담은 잎 또는 근거 문장 안에 통째로 들어가는 잎(문장 단위 잎이 긴 근거의 일부인 경우).
잎 순위 = 규칙의 잎 점수(경로 점수; 규칙 이름에 'node'가 있으면 잎 자체 유사도). * = 기준 규칙 대비 유의(문서 단위 부트스트랩 95%).
"""
import json, pickle, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree"): sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)
BUD = ["4096", "2048", "1024"]

def leaf_ranks(ds, tree, rules, memo):
    from bench import data as D
    from bench.hichunk_official import normalize_answer as NA
    base = ds[:-1] if ds[-1] in "SNP" else ds
    import grid as GR; GR.register(base)
    if base == "gutenqa25" and "gutenqa25" not in D.NAMES:
        D.NAMES = tuple(D.NAMES) + ("gutenqa25",); D.ERE_BRANCH["gutenqa25"] = "HiCBench"
    o = pickle.loads((HERE / f"cache/imp_forest_{ds}_{tree}.pkl").read_bytes()); f, texts = o["f"], o["texts"]; nodes = f.nodes
    _, qas_all = D.load(base); qas = [q for q in qas_all if q["_id"] in set(f.leaves_of)]
    Q = np.asarray(memo([q["input"].lower() for q in qas]), np.float32); ltok = np.array([nodes[i]["tok"] for i in range(f.n)], float)
    fx = lambda s: NA(s.replace(". ", "."))  # noqa: E731
    ftx = [fx(t) for t in texts]; out = {r: {"mrr": [], "r10": []} for r in rules}
    for k, q in enumerate(qas):
        lv = f.leaves_of[q["_id"]]; s = {i: float(f.E[i] @ Q[k]) for i in lv}; cache = {}
        def nsc(v):
            if v in s: return s[v]
            if v not in cache:
                if f.ok[v]: cache[v] = float(f.E[v] @ Q[k])
                else:
                    lo, hi = nodes[v]["lo"], nodes[v]["hi"]; w = ltok[lo:hi + 1]; cache[v] = float(np.dot([s[i] for i in range(lo, hi + 1)], w) / w.sum())
            return cache[v]
        def path(i, w, noroot):
            p1 = nodes[i]["parent"]; p2 = nodes[p1]["parent"] if p1 is not None else None
            if noroot:
                if p2 is not None and nodes[p2]["parent"] is None: p2 = None
                if p1 is not None and nodes[p1]["parent"] is None: p1 = None
            ws, val = w[0], w[0] * s[i]
            for wt, u in ((w[1], p1), (w[2], p2)):
                if u is not None: ws += wt; val += wt * nsc(u)
            return val / ws
        evs = [fx(e.lstrip("# ")) for e in q["evidences"] if e.strip()]
        evl = {i for i in lv if any(e and (e in ftx[i] or (len(ftx[i]) > 20 and ftx[i] in e)) for e in evs)}
        for r in rules:
            if "node" in r: sc = s
            else:
                w = [int(c) / 10 for c in r[1:4]]; sc = {i: path(i, w, "nr" in r) for i in lv}
            order = sorted(lv, key=lambda i: -sc[i])
            first = next((j for j, i in enumerate(order[:10]) if i in evl), None)
            out[r]["mrr"].append(1.0 / (first + 1) if first is not None else 0.0)
            out[r]["r10"].append(len(evl & set(order[:10])) / len(evl) if evl else 0.0)
    return out, [q["_id"] for q in qas]

def main(spec, rules, ref=None):
    import vs_hc as VH
    from common.models import load_embedder, make_encode
    from rag import chunks as C
    ds, tree = spec.split(":"); rules = rules.split(","); ref = ref or rules[0]
    r = json.loads((HERE / f"out/improve/full_{ds}_{tree}.json").read_text()); docs = np.array(r["_q_doc"]); rng = np.random.default_rng(0)
    rk, qd = leaf_ranks(ds, tree, rules, C.memo_encode(make_encode(load_embedder()))); assert qd == r["_q_doc"]
    def col(g, key, B=None):
        return np.array([v[key] for v in r[g][B]]) if B else np.array(rk[g][key])
    cells = [("ERec 4k", "erec", "4096"), ("ERec 2k", "erec", "2048"), ("ERec 1k", "erec", "1024"), ("완전 회수 4k", "full", "4096"),
             ("F1 4k", "f1", "4096"), ("근거 밀도 4k", "dens", "4096"), ("MRR@10", "mrr", None), ("R@10", "r10", None)]
    print(f"\n### {ds} / {tree}  (×100, * = {ref} 대비 유의)\n")
    print("| 규칙 | " + " | ".join(c[0] for c in cells) + " |"); print("|---" * (len(cells) + 1) + "|")
    for g in rules:
        row = []
        for _, key, B in cells:
            x = col(g, key, B)
            if g == ref: row.append(f"{100*x.mean():.1f}"); continue
            d = x - col(ref, key, B); lo, hi = VH.boot(d, docs, rng)
            row.append(f"{100*x.mean():.1f} ({100*d.mean():+.1f}{'*' if lo > 0 or hi < 0 else ''})")
        print(f"| {g} | " + " | ".join(row) + " |")

if __name__ == "__main__":
    main(*sys.argv[1:])
