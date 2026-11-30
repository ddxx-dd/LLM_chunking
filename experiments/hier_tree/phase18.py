"""18단계(2026-11-19): 목차 트리 고정, 올라가기 규칙 후보 비교 — HiCBench 평가 110편 / GutenQA 25권, 공정 채점, 예산 4k·2k·1k.
공통: 잎을 질문 코사인 순으로 꺼냄, 이미 담은 범위 건너뜀, 예산 넘으면 넘침(잎 중심 창)으로 끝(지금 규칙과 같음). 바뀌는 것은 '부모 P로 올라갈 조건' 하나.
  leaf      올라가지 않음(잎만)
  cos       지금: cos(P) ≥ cos(잎) − 0.01
  dens50    P 안 잎들 중(토큰 가중) cos ≥ cos(처음 잎) − 0.05 인 비율 ≥ 50%
  dens30    같은 기준 비율 ≥ 30%
  cos+dens50  cos 조건과 dens50 둘 다
  mean      P 안 잎들의 토큰 가중 평균 cos ≥ cos(처음 잎) − 0.05 (부모 벡터 대신 잎 벡터로 판단)
  hit2      P 안 잎 중 검색 상위 10위 안에 든 잎이 2개 이상이고 그 잎들 토큰이 P의 1/3 이상(Auto-Merge 원리를 순위로)
결과 out/p18_<데이터셋>.json
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments/candidates")); sys.path.insert(0, str(HERE))
sys.setrecursionlimit(100000)
import cands as K  # noqa: E402
import phase14 as P14  # noqa: E402
import phase2 as P2  # noqa: E402

OUT = P2.OUT
log = K.log
RULES = ["leaf", "cos", "dens50", "dens30", "cos+dens50", "mean", "hit2"]
if len(sys.argv) > 2:
    RULES = sys.argv[2].split(",")


def select_rule(f, order, qv, budget, rule, s_leaf, ltok):
    nodes = f.nodes; cosv = {}
    c = lambda v: cosv.setdefault(v, float(f.E[v] @ qv) if f.ok[v] else -9.0)  # noqa: E731
    top10 = set(order[:10])
    def gate(P, anchor):
        lo, hi = nodes[P]["lo"], nodes[P]["hi"]; s = s_leaf[lo:hi + 1]; w = ltok[lo:hi + 1]; sa = s_leaf[anchor]
        if rule == "cos":
            return c(P) >= c(anchor) - 0.01
        dens = float(w[s >= sa - 0.05].sum() / max(w.sum(), 1))
        if rule == "dens50":
            return dens >= 0.5
        if rule == "dens30":
            return dens >= 0.3
        if rule == "cos+dens50":
            return c(P) >= c(anchor) - 0.01 and dens >= 0.5
        if rule.startswith("mean"):                         # mean / mean0.03 / mean_or_hit2 / mean_and_hit2 / mean0.03_or_hit2 …
            base = rule.split("_")[0]; tau = float(base[4:]) if len(base) > 4 else 0.05
            ok_m = float((s * w).sum() / max(w.sum(), 1)) >= sa - tau
            if "_or_hit2" in rule or "_and_hit2" in rule:
                hits = [i for i in range(lo, hi + 1) if i in top10]
                ok_h = len(hits) >= 2 and ltok[hits].sum() >= w.sum() / 3
                return (ok_m or ok_h) if "_or_" in rule else (ok_m and ok_h)
            return ok_m
        if rule == "hit2":
            hits = [i for i in range(lo, hi + 1) if i in top10]
            return len(hits) >= 2 and ltok[hits].sum() >= w.sum() / 3
        return False
    items, used, covered, over = [], 0, set(), None
    for leaf in order:
        if used >= budget:
            break
        if leaf in covered:
            continue
        cur, is_over = leaf, False
        while rule != "leaf" and nodes[cur]["parent"] is not None:
            P = nodes[cur]["parent"]; NP = nodes[P]
            if not gate(P, leaf):
                break
            ins_p = [it for it in items if NP["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= NP["hi"]]
            if used + NP["tok"] - sum(nodes[it]["tok"] for it in ins_p) > budget:
                if not ins_p:
                    cur, is_over = P, True
                break
            cur = P
        if is_over:
            over = (cur, leaf); break
        N = nodes[cur]
        ins = [it for it in items if N["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= N["hi"]]
        if ins:
            pos = min(items.index(it) for it in ins); items = [it for it in items if it not in ins]; items.insert(pos, cur)
            used += N["tok"] - sum(nodes[it]["tok"] for it in ins)
        else:
            items.append(cur); used += N["tok"]
        covered |= set(range(N["lo"], N["hi"] + 1))
    return items, over


def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode, make_token_counter
    from rag import chunks as C, climb
    from bench import data as D, retrieval as BR
    ds = sys.argv[1]
    if ds == "gutenqa25":
        D.NAMES = tuple(D.NAMES) + ("gutenqa25",); D.ERE_BRANCH["gutenqa25"] = "HiCBench"
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    enc = make_encode(load_embedder()); count = make_token_counter(); memo = C.memo_encode(enc)
    docs, qas_all = D.load(ds)
    if ds == "hicbench":
        texts_all, gold, units = pickle.loads((P2.CACHE / "p2_hicbench_nohead.pkl").read_bytes())
        alld = sorted(d for d in units if units[d][0]); dev = sorted(units)[::6][:20]; use = [d for d in alld if d not in dev]
        U = {d: (units[d][0], units[d][1].astype(np.float64), np.array([u["tok"] for u in units[d][0]])) for d in use}
    else:
        texts_all = docs; use = sorted(docs); U = {}
        for d in use:
            us, _ = K.doc_units(docs[d], {"headings": [], "tables": []}, count)
            U[d] = (us, K.unit_vecs(us, memo).astype(np.float64), np.array([u["tok"] for u in us]))
    f, texts, _, _ = P14.make(U, use, "toc", memo, llama, texts_all)
    ltok = np.array([f.nodes[i]["tok"] for i in range(f.n)], float)
    qi = [i for i, q in enumerate(qas_all) if q["_id"] in set(use)]; qas = [qas_all[i] for i in qi]
    Q = memo([q["input"].lower() for q in qas])
    T = {cl: np.array([cl in (q.get("all_classes") or []) for q in qas]) for cl in ("T1", "T2")}
    tag = "hicbench" if ds == "hicbench" else "gutenqa25"
    HC = {B: [json.loads(l) for l in open(ROOT / f"experiments/hichunk/out/ctx_HC200AM_{tag}_{B}.jsonl")] for B in P2.BUDGETS}
    rng = np.random.default_rng(0); res = {}
    for B in P2.BUDGETS:
        hc = np.array(BR.erec(ds, qas, [HC[B][i]["context"].replace(". ", ".") for i in qi])); res.setdefault("HiChunk", {})[f"@{B}"] = 100 * float(hc.mean())
        if ds == "hicbench" and B == 4096:
            for cl, m in T.items():
                res["HiChunk"][f"@4096_{cl}"] = 100 * float(hc[m].mean())
        res.setdefault("_hc", {})[B] = hc
    for rule in RULES:
        r = {}
        for B in P2.BUDGETS:
            ctx, nit = [], []
            for k, q in enumerate(qas):
                qv = Q[k].astype(np.float32); order = climb.rank_in_doc(f, q["_id"], qv, 128)
                s_leaf = np.full(f.n, -9.0); ks = f.leaves_of[q["_id"]]; s_leaf[ks] = f.E[ks] @ qv
                items, over = select_rule(f, order, qv, B, rule, s_leaf, ltok)
                ctx.append(climb.render(f, texts_all, items, over, llama, B, texts)); nit.append(len(items))
            er = np.array(BR.erec(ds, qas, [c.replace(". ", ".") for c in ctx])); hc = res["_hc"][B]; d_ = er - hc
            np.save(OUT / f"erec18_{ds}_{rule}_{B}.npy", er)
            bs = d_[rng.integers(0, len(d_), (5000, len(d_)))].mean(1)
            r[f"@{B}"] = 100 * float(er.mean()); r[f"diff@{B}"] = [100 * float(d_.mean()), 100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))]
            r[f"items@{B}"] = float(np.mean(nit))
            if ds == "hicbench" and B == 4096:
                for cl, m in T.items():
                    r[f"@4096_{cl}"] = 100 * float(er[m].mean())
        res[rule] = r
        log(f"{ds} {rule}: " + " | ".join(f"{B}: {r[f'@{B}']:.1f} (HC {res['HiChunk'][f'@{B}']:.1f}, 차 {r[f'diff@{B}'][0]:+.1f} [{r[f'diff@{B}'][1]:+.1f},{r[f'diff@{B}'][2]:+.1f}])" for B in P2.BUDGETS)
            + (f" | T1 {r['@4096_T1']:.1f} T2 {r['@4096_T2']:.1f}" if ds == "hicbench" else ""))
        (OUT / f"p18_{ds}_{len(RULES)}.json").write_text(json.dumps({k: v for k, v in res.items() if k != "_hc"}, ensure_ascii=False, indent=1))
    log("ALLDONE")


if __name__ == "__main__":
    main()
