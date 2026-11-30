"""14단계(2026-11-19): 목차 트리 / 혼합 트리 최종 비교 — HiCBench 전체(제목 지운 입력, HiChunk와 같은 조건).
A. 균형점: 개발 20편에서 혼합 트리 전환 크기 ∈ {512, 768, 1024, 1536, 2048}, 기준 = 세 예산(4k·2k·1k) ERec 평균 최대(미리 정한 규칙)
B. 평가 110편(개발 20편 제외), 같은 질문에서:
   toc       목차 트리(구조 엔트로피, 꺾이는 점, 모든 층 경계 다듬기)
   hyb1024   혼합(큰 칸 꺾이는 점, 1,024토큰 이하 엔트로피 최소)
   hyb_best  혼합(A에서 고른 전환 크기)
   flat      참고: 평평한 트리(현재 최선, 엔트로피 최소)
   HiChunk   HC200 + Auto-Merge(재현, 공식 틀)
   공통: 잎 평균 180토큰, 50토큰 미만 잎 합치기, 잎에서 올라가기(δ 0.01), 공식 ERec, 예산 4k·2k·1k, T1·T2
   지표: ERec(+ HiChunk 대비 짝지은 부트스트랩 95% 구간), 트리 품질(실제 목차 대비 1단계·전체 경계 F1(정확·±1), L-measure, 깊이, 첫 분할 수), 트리 만들기 시간
결과 out/p14.json, out/p14.md
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments/candidates")); sys.path.insert(0, str(HERE))
sys.setrecursionlimit(50000)
import cands as K  # noqa: E402
import phase10 as P10  # noqa: E402
import phase12 as P12  # noqa: E402
import phase2 as P2  # noqa: E402
import phase8 as P8  # noqa: E402
import phase9 as P9  # noqa: E402
import quick as Qk  # noqa: E402
import semtoc2 as S2  # noqa: E402

OUT = P2.OUT
log = K.log
SWITCHES = [512, 768, 1024, 1536, 2048]


def build_hybrid(S, V, tk, switch):
    """switch=None → 목차 트리(전부 꺾이는 점), 0 → 평평(전부 엔트로피 최소, 모든 층 다듬기)."""
    n = len(S); nodes = []; c = np.concatenate([[0], np.cumsum(tk)])
    def rec(a, b):
        if b - a == 1:
            nodes.append({"lo": a, "hi": a, "kids": []}); return len(nodes) - 1
        W = P8.graph_fast(S[a:b, a:b], 10)
        knee = switch is None or (switch > 0 and c[b] - c[a] > switch)
        parts = [(a + s, a + e) for s, e in (P8.se_split_adapt(W) if knee else Qk.se_split(W))]
        if len(parts) > 1:
            lv = P9.refine([(s, e - 1) for s, e in parts], V, tk, 10 ** 9); parts = [(s, e + 1) for s, e in lv if e >= s]
        kids = [rec(s, e) for s, e in parts]
        nodes.append({"lo": a, "hi": b - 1, "kids": kids}); return len(nodes) - 1
    return nodes, rec(0, n)


def make(U, docs, kind, memo, llama, texts_all):
    t0 = time.time(); trees = {}
    for d in docs:
        us, V, tk = U[d]; S = Qk.sims(V, "raw")
        if kind == "flat":
            nodes, root = P8.tree_scaled(S, "base")
        elif kind == "toc":
            nodes, root = build_hybrid(S, V, tk, None)
        else:
            nodes, root = build_hybrid(S, V, tk, int(kind[3:]))
        trees[d] = (us, nodes, root, tk)
    th, _ = K.match_theta([(n, r, t) for _, n, r, t in trees.values()], P10.TARGET)
    per, struct = {}, {}
    for d, (us, nodes, root, tk) in trees.items():
        lv = P10.leaves_of(nodes, root, tk, th, U[d][1], {"refine", "min"}); inner = P10.parents_for(nodes, root, lv); per[d] = (us, lv, inner)
        tn = [{"lo": a, "hi": b, "kids": []} for a, b in lv]
        for ch in inner:
            ks = [r[1] if r[0] == "L" else len(lv) + r[1] for r in ch]
            tn.append({"lo": tn[ks[0]]["lo"], "hi": tn[ks[-1]]["hi"], "kids": ks})
        struct[d] = (tn, len(tn) - 1 if inner else 0)
    build_s = (time.time() - t0) / len(docs)
    f, texts = K.make_forest({d: texts_all[d] for d in docs}, per, memo, llama)
    assert K.check_forest(f) == 0
    return f, texts, struct, build_s


def quality(struct, U, G, rng):
    acc = {k: np.zeros(4) for k in ("top0", "top1", "all0", "all1")}; lm, dep, nch = [], [], []
    for d, (tn, root) in struct.items():
        n = len(U[d][0]); bounds = sorted({nd["lo"] for nd in tn if nd["lo"] > 0})
        tops = [tn[k]["lo"] for k in tn[root]["kids"] if tn[k]["lo"] > 0] if tn[root]["kids"] else []
        ga, gt, anc_g = G[d]
        for tol in (0, 1):
            acc[f"top{tol}"] += S2.prf(tops, gt, tol); acc[f"all{tol}"] += S2.prf(bounds, ga, tol)
        anc = P12.tree_anc(tn, root, n); lm.append(P12.lmeasure(anc, anc_g, rng)); dep.append(max(len(x) for x in anc)); nch.append(len(tn[root]["kids"]))
    f1 = lambda a: 200 * (a[0] / max(a[1], 1)) * (a[3] / max(a[2], 1)) / max(a[0] / max(a[1], 1) + a[3] / max(a[2], 1), 1e-9)  # noqa: E731
    return {"F1_top": f1(acc["top0"]), "F1_top_pm1": f1(acc["top1"]), "F1_all": f1(acc["all0"]), "F1_all_pm1": f1(acc["all1"]),
            "Lmeasure": float(np.nanmean(lm)), "depth": float(np.mean(dep)), "root_children": float(np.mean(nch))}


def hichunk_struct(docs, U, texts_all):
    recs = {json.loads(l)["doc"]: json.loads(l) for l in open(ROOT / "experiments/hichunk/out/splits_hicbench.jsonl")}
    out = {}
    for d in docs:
        us = U[d][0]; t = texts_all[d]; starts = np.array([u["main"][0] for u in us]); pos, hb = 0, []
        for txt, lvl in recs[d]["splits"]:
            key = txt.strip()[:40]
            if not key:
                continue
            k = t.find(key, max(0, pos - 5))
            if k < 0:
                continue
            pos = k + 1; hb.append((int(np.searchsorted(starts, k, side="right") - 1), int(lvl)))
        hb = sorted({u: l for u, l in hb}.items())
        # 단계 시작점 → 포개진 트리(단위 구간)
        n = len(us); tn = []; bnd = [u for u, _ in hb if u > 0]
        lvls = sorted({l for _, l in hb})
        prev = [(0, n - 1)]
        layers = []
        for L in lvls:
            cut = sorted({0} | {u for u, l in hb if l <= L and u > 0})
            layers.append([(cut[i], (cut[i + 1] - 1) if i + 1 < len(cut) else n - 1) for i in range(len(cut))])
        idx = {}
        for lay in reversed(layers):                      # 가장 고운 층부터
            for a, b in lay:
                if (a, b) in idx:
                    continue
                kids = [idx[x] for x in idx if a <= x[0] and x[1] <= b and x != (a, b)]
                kids = [k for k in kids if not any(tn[o]["lo"] <= tn[k]["lo"] and tn[k]["hi"] <= tn[o]["hi"] and o != k for o in kids)]
                tn.append({"lo": a, "hi": b, "kids": sorted(kids, key=lambda k: tn[k]["lo"])}); idx[(a, b)] = len(tn) - 1
        tops = [v for v in idx.values() if not any(tn[o]["lo"] <= tn[v]["lo"] and tn[v]["hi"] <= tn[o]["hi"] and o != v for o in idx.values())]
        tn.append({"lo": 0, "hi": n - 1, "kids": sorted(tops, key=lambda k: tn[k]["lo"])})
        out[d] = (tn, len(tn) - 1)
    return out


def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode, make_token_counter
    from rag import chunks as C
    from bench import data as D, retrieval as BR
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    enc = make_encode(load_embedder()); count = make_token_counter(); memo = C.memo_encode(enc)
    docs0, qas_all = D.load("hicbench")
    texts_all, gold, units = pickle.loads((P2.CACHE / "p2_hicbench_nohead.pkl").read_bytes())
    alld = sorted(d for d in units if units[d][0]); dev = sorted(units)[::6][:20]; ev = [d for d in alld if d not in dev]
    U = {d: (units[d][0], units[d][1].astype(np.float64), np.array([u["tok"] for u in units[d][0]])) for d in alld}
    G = {d: P12.gold_info(docs0[d], U[d][0]) for d in alld}
    rng = np.random.default_rng(0); res = {}
    def evaluate(docs, f, texts, tag):
        qi = [i for i, q in enumerate(qas_all) if q["_id"] in set(docs)]; qas = [qas_all[i] for i in qi]
        Q = memo([q["input"].lower() for q in qas]); T = {cl: np.array([cl in (q.get("all_classes") or []) for q in qas]) for cl in ("T1", "T2")}
        r = {}
        for B in P2.BUDGETS:
            ctx = BR.climb_contexts(f, texts, texts_all, qas, Q, 0.01, None, llama, B)[0]
            er_off = np.array(BR.erec("hicbench", qas, ctx))
            er = np.array(BR.erec("hicbench", qas, [c.replace(". ", ".") for c in ctx]))      # 공정 채점: 모든 방법 문맥에 같은 규칙
            hcl = [json.loads(l) for l in open(ROOT / f"experiments/hichunk/out/ctx_HC200AM_hicbench_{B}.jsonl")]
            hcl = [hcl[i] for i in qi]
            hc_off = np.array([x["erec"] for x in hcl])
            hc = np.array(BR.erec("hicbench", qas, [x["context"].replace(". ", ".") for x in hcl]))
            r[f"official@{B}"] = 100 * float(er_off.mean()); r[f"HC_official@{B}"] = 100 * float(hc_off.mean())
            np.save(OUT / f"erec14f_{tag}_{B}.npy", er)
            d_ = er - hc; bs = d_[rng.integers(0, len(d_), (5000, len(d_)))].mean(1)
            r[f"@{B}"] = 100 * float(er.mean()); r[f"HC@{B}"] = 100 * float(hc.mean())
            r[f"diff@{B}"] = [100 * float(d_.mean()), 100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))]
            for cl, m in T.items():
                r[f"@{B}_{cl}"] = 100 * float(er[m].mean()); r[f"HC@{B}_{cl}"] = 100 * float(hc[m].mean())
        r["n_q"] = len(qas)
        return r
    # A. 균형점(개발 20편)
    sweep = {}
    for sw in SWITCHES:
        f, texts, struct, _ = make(U, dev, f"hyb{sw}", memo, llama, texts_all)
        r = evaluate(dev, f, texts, f"dev_hyb{sw}"); sweep[sw] = r
        log(f"[균형점] 전환 {sw}: 4k {r['@4096']:.1f} (T1 {r['@4096_T1']:.1f} T2 {r['@4096_T2']:.1f}) 2k {r['@2048']:.1f} 1k {r['@1024']:.1f}")
    best = max(SWITCHES, key=lambda s: np.mean([sweep[s][f"@{B}"] for B in P2.BUDGETS]))
    res["sweep"] = {str(k): v for k, v in sweep.items()}; res["best_switch"] = best
    log(f"[균형점] 선택 = {best}")
    (OUT / "p14_fair.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    # B. 평가 110편
    kinds = ["toc", "hyb1024"] + ([f"hyb{best}"] if best != 1024 else []) + ["flat"]
    for kind in kinds:
        f, texts, struct, bs = make(U, ev, kind, memo, llama, texts_all)
        r = evaluate(ev, f, texts, kind); r.update(quality(struct, U, G, rng)); r["build_s_per_doc"] = bs; r["leaves"] = f.n
        res[kind] = r; (OUT / "p14_fair.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        log(f"[평가] {kind}: " + ", ".join(f"{k} {v:.1f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items() if not k.startswith("HC")))
    hq = quality(hichunk_struct(ev, U, texts_all), U, G, rng); res["HiChunk_quality"] = hq
    (OUT / "p14_fair.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    log(f"[평가] HiChunk 품질: {hq}")
    log("ALLDONE")


if __name__ == "__main__":
    main()
