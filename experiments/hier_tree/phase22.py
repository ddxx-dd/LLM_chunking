"""22단계(2026-11-19): 정리된 최종안 — 알고리즘 결함 수정.
  base     목차 트리 + 잎 평균 올라가기(지금 최선, 넘침이 생기면 선택 끝)
  late     + 넘침은 맨 마지막에만: 부모가 예산을 넘으면 지금 칸만 담고 다음 순위 잎으로 계속,
            모든 잎을 본 뒤 예산이 남으면 가장 관련 높은(아직 덜 담긴) 잎의 부모를 잎 중심 창으로 남은 예산만큼
  late+tab late + 표는 한 단위(파서의 표 표시) + 50토큰 미만 잎은 더 닮은 이웃에 합침
HiCBench 평가 110편 / GutenQA 25권, 공정 채점. 결과 out/p22_<데이터셋>.json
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
import phase10 as P10  # noqa: E402
import phase14 as P14  # noqa: E402
import phase18 as P18  # noqa: E402
import phase2 as P2  # noqa: E402

OUT = P2.OUT
log = K.log


def select_late(f, order, qv, budget, s_leaf, ltok, tau=0.05):
    nodes = f.nodes
    def gate(P, anchor):
        lo, hi = nodes[P]["lo"], nodes[P]["hi"]; s = s_leaf[lo:hi + 1]; w = ltok[lo:hi + 1]
        return float((s * w).sum() / max(w.sum(), 1)) >= s_leaf[anchor] - tau
    items, used, covered, blocked = [], 0, set(), []
    for leaf in order:
        if used >= budget:
            break
        if leaf in covered:
            continue
        cur = leaf
        while nodes[cur]["parent"] is not None:
            P = nodes[cur]["parent"]; NP = nodes[P]
            if not gate(P, leaf):
                break
            ins_p = [it for it in items if NP["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= NP["hi"]]
            if used + NP["tok"] - sum(nodes[it]["tok"] for it in ins_p) > budget:
                if not ins_p:
                    blocked.append((P, leaf))               # 넘침 후보로 기억만 하고 계속
                break
            cur = P
        N = nodes[cur]
        if used + N["tok"] - sum(nodes[it]["tok"] for it in items if N["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= N["hi"]) > budget:
            continue                                         # 잎 하나도 안 들어가면 건너뜀
        ins = [it for it in items if N["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= N["hi"]]
        if ins:
            pos = min(items.index(it) for it in ins); items = [it for it in items if it not in ins]; items.insert(pos, cur)
            used += N["tok"] - sum(nodes[it]["tok"] for it in ins)
        else:
            items.append(cur); used += N["tok"]
        covered |= set(range(N["lo"], N["hi"] + 1))
    over = None
    if used < budget and blocked:                            # 남은 예산: 처음 막힌 큰 칸을 잎 중심 창으로
        over = blocked[0]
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
        raw = {d: (units[d][0], units[d][1].astype(np.float64)) for d in use}
    else:
        texts_all = docs; use = sorted(docs); raw = {}
        for d in use:
            us, _ = K.doc_units(docs[d], {"headings": [], "tables": []}, count); raw[d] = (us, K.unit_vecs(us, memo).astype(np.float64))
    qi = [i for i, q in enumerate(qas_all) if q["_id"] in set(use)]; qas = [qas_all[i] for i in qi]
    Q = memo([q["input"].lower() for q in qas]); T = {cl: np.array([cl in (q.get("all_classes") or []) for q in qas]) for cl in ("T1", "T2")}
    tag = "hicbench" if ds == "hicbench" else "gutenqa25"
    HC = {B: [json.loads(l) for l in open(ROOT / f"experiments/hichunk/out/ctx_HC200AM_{tag}_{B}.jsonl")] for B in P2.BUDGETS}
    rng = np.random.default_rng(0); res = {}
    forests = {}
    for variant in ("plain", "tab"):
        U = {}
        for d in use:
            us, V = raw[d]
            if variant == "tab":
                us, V = P10.merge_tables(texts_all[d], us, V, count, memo)
            U[d] = (us, V, np.array([u["tok"] for u in us]))
        if variant == "tab":
            orig = P10.leaves_of
            P10.leaves_of = lambda nodes, root, tk, th, V, steps, _o=orig: _o(nodes, root, tk, th, V, steps | {"min"})
            forests[variant] = P14.make(U, use, "toc", memo, llama, texts_all); P10.leaves_of = orig
        else:
            forests[variant] = P14.make(U, use, "toc", memo, llama, texts_all)
    for name, var, late in (("base", "plain", False), ("late", "plain", True), ("late+tab", "tab", True)):
        f, texts, _, _ = forests[var]; ltok = np.array([f.nodes[i]["tok"] for i in range(f.n)], float); r = {}
        for B in P2.BUDGETS:
            ctx = []
            for k, q in enumerate(qas):
                qv = Q[k].astype(np.float32); order = climb.rank_in_doc(f, q["_id"], qv, 128)
                s_leaf = np.full(f.n, -9.0); ks = f.leaves_of[q["_id"]]; s_leaf[ks] = f.E[ks] @ qv
                items, over = select_late(f, order, qv, B, s_leaf, ltok) if late else P18.select_rule(f, order, qv, B, "mean", s_leaf, ltok)
                ctx.append(climb.render(f, texts_all, items, over, llama, B, texts))
            er = np.array(BR.erec(ds, qas, [c.replace(". ", ".") for c in ctx]))
            hc = np.array(BR.erec(ds, qas, [HC[B][i]["context"].replace(". ", ".") for i in qi])); d_ = er - hc
            bs = d_[rng.integers(0, len(d_), (5000, len(d_)))].mean(1)
            r[f"@{B}"] = 100 * float(er.mean()); r[f"HC@{B}"] = 100 * float(hc.mean())
            r[f"diff@{B}"] = [100 * float(d_.mean()), 100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))]
            np.save(OUT / f"erec22_{ds}_{name}_{B}.npy", er)
            if ds == "hicbench" and B == 4096:
                for cl, m in T.items():
                    r[f"@4096_{cl}"] = 100 * float(er[m].mean())
        res[name] = r; (OUT / f"p22_{ds}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        log(f"{ds} {name}: " + " | ".join(f"{B}: {r[f'@{B}']:.1f} (HC {r[f'HC@{B}']:.1f}, 차 {r[f'diff@{B}'][0]:+.1f} [{r[f'diff@{B}'][1]:+.1f},{r[f'diff@{B}'][2]:+.1f}])" for B in P2.BUDGETS)
            + (f" | T1 {r['@4096_T1']:.1f} T2 {r['@4096_T2']:.1f}" if ds == "hicbench" else ""))
    log("ALLDONE")


if __name__ == "__main__":
    main()
