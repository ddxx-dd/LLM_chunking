"""찍기 점수 진단(2026-11-24): 최종안 트리(round200)에서 ① 부모·조부모 칸 크기와 칸 크기별 유사도 흐려짐 ② 점수 방식별 근거 잎 순위 품질(AUC: 근거 잎이 근거 아닌 잎보다 높을 확률)."""
import json, pickle, sys, collections
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree"): sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)

def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg): return np.nan
    order = np.argsort(np.concatenate([pos, neg])); ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))

def main():
    from bench import data as D
    from bench.hichunk_official import normalize_answer as NA
    from common.models import load_embedder, make_encode
    from rag import chunks as C
    D.NAMES = tuple(D.NAMES) + ("gutenqa25",); D.ERE_BRANCH["gutenqa25"] = "HiCBench"
    memo = C.memo_encode(make_encode(load_embedder())); fx = lambda s: NA(s.replace(". ", "."))  # noqa: E731
    for ds, base in (("hicbenchS", "hicbench"), ("gutenqa25", "gutenqa25")):
        o = pickle.loads((HERE / f"cache/imp_forest_{ds}_round200.pkl").read_bytes()); f, texts = o["f"], o["texts"]; nodes = f.nodes
        _, qas_all = D.load(base); qas = [q for q in qas_all if q["_id"] in set(f.leaves_of)]
        Q = np.asarray(memo([q["input"].lower() for q in qas]), np.float32); ltok = np.array([nodes[i]["tok"] for i in range(f.n)], float)
        p_tok, g_tok = [], []
        for i in range(f.n):
            p = nodes[i]["parent"]
            if p is not None:
                p_tok.append(nodes[p]["tok"]); g = nodes[p]["parent"]
                if g is not None: g_tok.append(nodes[g]["tok"])
        print(f"\n### {ds}: 잎 {f.n:,}개, 부모 칸 크기 중앙 {np.median(p_tok):.0f}토큰, 조부모 중앙 {np.median(g_tok):.0f}토큰(90% {np.percentile(g_tok,90):.0f})")
        bins = [0, 100, 300, 1000, 3000, 1e9]; simb = collections.defaultdict(list); A = collections.defaultdict(list)
        for k, q in enumerate(qas[:400] if ds == "hicbenchS" else qas):
            d = q["_id"]; lv = f.leaves_of[d]; qv = Q[k]; s = {}
            dn = [v for v in range(len(nodes)) if nodes[v]["doc"] == d and f.ok[v]] if k < 60 else []
            for v in dn:                                              # 칸 크기별 질문 유사도(흐려짐)
                simb[np.digitize(nodes[v]["tok"], bins)].append(float(f.E[v] @ qv))
            sl = {i: float(f.E[i] @ qv) for i in lv}
            def ns(v):
                if v is None: return None
                if f.ok[v]: return float(f.E[v] @ qv)
                lo, hi = nodes[v]["lo"], nodes[v]["hi"]; w = ltok[lo:hi + 1]; return float(np.dot([sl[i] for i in range(lo, hi + 1)], w) / w.sum())
            par = {i: nodes[i]["parent"] for i in lv}; gp = {i: (nodes[par[i]]["parent"] if par[i] is not None else None) for i in lv}
            sp = {i: ns(par[i]) for i in lv}; sg = {i: ns(gp[i]) for i in lv}
            def z(dct):
                vals = np.array([v for v in dct.values() if v is not None]); m, sd = vals.mean(), vals.std() + 1e-9
                return {i: ((v - m) / sd if v is not None else 0.0) for i, v in dct.items()}
            zl, zp, zg = z(sl), z(sp), z(sg)
            def path(i, a, b, c, L, P, G):
                ws, val = a, a * L[i]
                if P[i] is not None: ws += b; val += b * P[i]
                if G[i] is not None: ws += c; val += c * G[i]
                return val / ws
            evs = [fx(e.lstrip("# ")) for e in q["evidences"] if e.strip()]
            ev = {i for i in lv if any(e and e in fx(texts[i]) for e in evs)}
            if not ev or len(ev) == len(lv): continue
            variants = {"잎만": sl, "경로 0.4·0.3·0.3(현재)": {i: path(i, .4, .3, .3, sl, sp, sg) for i in lv},
                        "부모만": {i: (sp[i] if sp[i] is not None else sl[i]) for i in lv},
                        "경로, 단계별 표준화": {i: (zl[i] + zp[i] + zg[i]) / 3 for i in lv},
                        "잎 + 부모(조부모 빼기)": {i: path(i, .5, .5, 0, sl, sp, sg) for i in lv}}
            for nm, sc in variants.items():
                A[nm].append(auc([sc[i] for i in ev], [sc[i] for i in lv if i not in ev]))
        print("칸 크기별 질문 유사도 평균(흐려짐 확인): " + ", ".join(f"{int(bins[b-1])}~{int(bins[b]) if bins[b] < 1e8 else '∞'}토큰 {np.mean(v):.3f}" for b, v in sorted(simb.items())))
        print("근거 잎 순위 품질(AUC, 1에 가까울수록 근거 잎이 위에): " + " | ".join(f"{nm} {np.nanmean(v):.3f}" for nm, v in A.items()))

if __name__ == "__main__":
    main()
