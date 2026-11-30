"""13단계(2026-11-19): 깊은 트리용 올라가기 보완 — 레퍼런스(HiCBench 개발 20편)만.
  orig   지금 올라가기(rag.climb.select, δ 0.01)
  seen2  + 부모 P로 올라가려면 '지금까지 검색 순위에서 나온 잎 중 P 안의 잎'이 2개 이상
  look5  + 같은 조건을 다음 5순위까지 미리 보고 판단(현재까지 + 다음 5개)
트리: base(평평), sent_knee(구조 엔트로피 꺾이는 점 + 모든 층 다듬기). 결과 out/p13.json
"""
import json
import pickle
import sys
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
import quick as Qk  # noqa: E402

log = K.log


def select2(forest, order, qv, delta, budget, need, look):
    nodes = forest.nodes; cos = {}
    c = lambda v: cos.setdefault(v, float(forest.E[v] @ qv) if forest.ok[v] else -9.0)  # noqa: E731
    items, used, covered, over = [], 0, set(), None
    for li, leaf in enumerate(order):
        if used >= budget:
            break
        if leaf in covered:
            continue
        cur, is_over = leaf, False
        seen = order[:li + 1 + look]
        while nodes[cur]["parent"] is not None:
            P = nodes[cur]["parent"]; NP = nodes[P]
            if c(P) < c(leaf) - delta:
                break
            if need and sum(1 for x in seen if NP["lo"] <= x <= NP["hi"]) < need:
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


def select_jump(forest, order, qv, delta, budget):
    """조상 전부를 보고, 관련도(cos ≥ 잎 − δ)·예산을 통과하는 가장 높은 조상으로 바로 올라감(중간 칸이 막혀도 건너뜀)."""
    nodes = forest.nodes; cos = {}
    c = lambda v: cos.setdefault(v, float(forest.E[v] @ qv) if forest.ok[v] else -9.0)  # noqa: E731
    items, used, covered, over = [], 0, set(), None
    for leaf in order:
        if used >= budget:
            break
        if leaf in covered:
            continue
        cur, P = leaf, nodes[leaf]["parent"]
        while P is not None:
            NP = nodes[P]
            ins_p = [it for it in items if NP["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= NP["hi"]]
            if used + NP["tok"] - sum(nodes[it]["tok"] for it in ins_p) > budget:
                break
            if c(P) >= c(leaf) - delta:
                cur = P
            P = NP["parent"]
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
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    enc = make_encode(load_embedder()); count = make_token_counter(); memo = C.memo_encode(enc)
    docs0, qas_all = D.load("hicbench")
    texts_all, gold, units = pickle.loads((P2.CACHE / "p2_hicbench_nohead.pkl").read_bytes())
    dev = sorted(units)[::6][:20]
    qas = [q for q in qas_all if q["_id"] in dev]; Q = memo([q["input"].lower() for q in qas])
    T = {cl: np.array([cl in (q.get("all_classes") or []) for q in qas]) for cl in ("T1", "T2")}
    U = {d: (units[d][0], units[d][1].astype(np.float64), np.array([u["tok"] for u in units[d][0]])) for d in dev}
    res = {}
    for tname, crit, cnt, ra in (("base", "sent", "min", False), ("sent_knee", "sent", "knee", True)):
        trees = {d: (U[d][0], *P12.build_tree(Qk.sims(U[d][1], "raw"), U[d][1], U[d][2], crit, cnt, ra), U[d][2]) for d in dev}
        th, _ = K.match_theta([(n, r, t) for _, n, r, t in trees.values()], P10.TARGET)
        per = {}
        for d, (us, nodes, root, tk) in trees.items():
            lv = P10.leaves_of(nodes, root, tk, th, U[d][1], {"refine", "min"}); per[d] = (us, lv, P10.parents_for(nodes, root, lv))
        f, texts = K.make_forest(texts_all, per, memo, llama)
        for rule, need, look in (("jump", "jump", 0),):
            r = {}
            for B in P2.BUDGETS:
                ctx = []
                for i, q in enumerate(qas):
                    qv = Q[i].astype(np.float32); order = climb.rank_in_doc(f, q["_id"], qv, 128)
                    items, over = select_jump(f, order, qv, 0.01, B) if need == "jump" else (climb.select(f, order, qv, None, None, B, True) if need is None else select2(f, order, qv, 0.01, B, need, look))
                    ctx.append(climb.render(f, texts_all, items, over, llama, B, texts))
                er = np.array(BR.erec("hicbench", qas, ctx)); r[f"@{B}"] = 100 * float(er.mean())
                if B == 4096:
                    for cl, m in T.items():
                        r[f"@4096_{cl}"] = 100 * float(er[m].mean())
            res[f"{tname}/{rule}"] = r
            log(f"{tname}/{rule}: " + ", ".join(f"{k} {v:.1f}" for k, v in r.items()))
            (P2.OUT / "p13_jump.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    log("ALLDONE")


if __name__ == "__main__":
    main()
