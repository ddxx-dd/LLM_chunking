"""17단계(2026-11-19): 두 갈래 부모 목차 트리 — 잎은 같고, 부모가 두 갈래(① 평평한 트리의 작은 주제 묶음 ② 목차 트리의 절).
질문 시점: 잎마다 두 갈래 각각 지금 올라가기 규칙(관련도 cos ≥ 잎 − δ, 예산)으로 올라갈 수 있는 끝까지 가 보고, 질문 코사인이 더 높은 끝 칸을 고름.
겹침은 잎 구간 단위로 처리, 문맥 = 고른 칸의 잎 글을 이어 붙임(공정 채점 규칙 적용). 평가 110편, HiChunk + AM 비교. 결과 out/p17.json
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
import phase14 as P14  # noqa: E402
import phase2 as P2  # noqa: E402
import phase8 as P8  # noqa: E402
import quick as Qk  # noqa: E402

OUT = P2.OUT
log = K.log


def build_two(U, docs, memo, llama, texts_all):
    """평평한 트리의 잎을 공통 잎으로, 부모 ① 평평한 트리 / ② 목차 트리를 같은 잎 위로 매핑 → 숲 두 개(잎 번호 같음)."""
    trees_f = {d: (U[d][0], *P8.tree_scaled(Qk.sims(U[d][1], "raw"), "base"), U[d][2]) for d in docs}
    th, _ = K.match_theta([(n, r, t) for _, n, r, t in trees_f.values()], P10.TARGET)
    per_f, per_t = {}, {}
    for d in docs:
        us, nodes, root, tk = trees_f[d]
        lv = P10.leaves_of(nodes, root, tk, th, U[d][1], {"refine", "min"})
        per_f[d] = (us, lv, P10.parents_for(nodes, root, lv))
        tn, tr = P14.build_hybrid(Qk.sims(U[d][1], "raw"), U[d][1], tk, None)
        per_t[d] = (us, lv, P10.parents_for(tn, tr, lv))
    ff, texts = K.make_forest({d: texts_all[d] for d in docs}, per_f, memo, llama)
    ft, texts2 = K.make_forest({d: texts_all[d] for d in docs}, per_t, memo, llama)
    assert texts == texts2 and ff.n == ft.n
    return ff, ft, texts


def climb_end(f, leaf, qv, delta, used, budget, items_spans):
    nodes = f.nodes; cur = leaf; cl = float(f.E[leaf] @ qv)
    while nodes[cur]["parent"] is not None:
        P = nodes[cur]["parent"]; NP = nodes[P]
        if not f.ok[P] or float(f.E[P] @ qv) < cl - delta:
            break
        inside = sum(e - s + 1 and tok for s, e, tok in items_spans if NP["lo"] <= s and e <= NP["hi"])
        if used + NP["tok"] - inside > budget:
            break
        cur = P
    return cur


def select_two(ff, ft, order, qv, delta, budget):
    items, used, covered = [], 0, set()                    # items: (lo, hi, tok, forest, node)
    for leaf in order:
        if used >= budget:
            break
        if leaf in covered:
            continue
        spans = [(lo, hi, tok) for lo, hi, tok, _, _ in items]
        cands = []
        for f in (ff, ft):
            v = climb_end(f, leaf, qv, delta, used, budget, spans)
            if any(not (f.nodes[v]["hi"] < lo or hi < f.nodes[v]["lo"]) and not (f.nodes[v]["lo"] <= lo and hi <= f.nodes[v]["hi"]) for lo, hi, _ in spans):
                v = leaf                                    # 이미 담은 칸과 부분 겹침이면 잎만
            cands.append((float(f.E[v] @ qv), f, v))
        _, f, v = max(cands, key=lambda x: (x[0], -x[1].nodes[x[2]]["tok"]))
        N = f.nodes[v]
        ins = [it for it in items if N["lo"] <= it[0] and it[1] <= N["hi"]]
        items = [it for it in items if it not in ins]; used -= sum(it[2] for it in ins)
        items.append((N["lo"], N["hi"], N["tok"], f, v)); used += N["tok"]; covered |= set(range(N["lo"], N["hi"] + 1))
    return items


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
    alld = sorted(d for d in units if units[d][0]); dev = sorted(units)[::6][:20]; ev = [d for d in alld if d not in dev]
    U = {d: (units[d][0], units[d][1].astype(np.float64), np.array([u["tok"] for u in units[d][0]])) for d in alld}
    ff, ft, texts = build_two(U, ev, memo, llama, texts_all)
    qi = [i for i, q in enumerate(qas_all) if q["_id"] in set(ev)]; qas = [qas_all[i] for i in qi]
    Q = memo([q["input"].lower() for q in qas]); T = {cl: np.array([cl in (q.get("all_classes") or []) for q in qas]) for cl in ("T1", "T2")}
    rng = np.random.default_rng(0); res = {}
    for name in ("flat", "toc", "two"):
        r = {}
        for B in P2.BUDGETS:
            ctx = []
            for i, q in enumerate(qas):
                qv = Q[i].astype(np.float32)
                if name == "two":
                    order = climb.rank_in_doc(ff, q["_id"], qv, 128); its = select_two(ff, ft, order, qv, 0.01, B)
                    parts = ["\n".join(texts[j] for j in range(lo, hi + 1)) for lo, hi, _, _, _ in its]
                    ctx.append(llama.decode(llama.encode("\n\n".join(parts), add_special_tokens=False)[:B], skip_special_tokens=True))
                else:
                    f = ff if name == "flat" else ft; order = climb.rank_in_doc(f, q["_id"], qv, 128)
                    items, over = climb.select(f, order, qv, 0.01, None, B, True); ctx.append(climb.render(f, texts_all, items, over, llama, B, texts))
            er = np.array(BR.erec("hicbench", qas, [c.replace(". ", ".") for c in ctx]))
            hl = [json.loads(l) for l in open(ROOT / f"experiments/hichunk/out/ctx_HC200AM_hicbench_{B}.jsonl")]
            hc = np.array(BR.erec("hicbench", qas, [hl[i]["context"].replace(". ", ".") for i in qi])); d_ = er - hc
            bs = d_[rng.integers(0, len(d_), (5000, len(d_)))].mean(1)
            r[f"@{B}"] = 100 * float(er.mean()); r[f"HC@{B}"] = 100 * float(hc.mean())
            r[f"diff@{B}"] = [100 * float(d_.mean()), 100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))]
            if B == 4096:
                for cl, m in T.items():
                    r[f"@4096_{cl}"] = 100 * float(er[m].mean()); r[f"HC@4096_{cl}"] = 100 * float(hc[m].mean())
        res[name] = r; (OUT / "p17.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        log(f"{name}: " + " | ".join(f"{B}: {r[f'@{B}']:.1f} vs HC {r[f'HC@{B}']:.1f} 차 {r[f'diff@{B}'][0]:+.1f} [{r[f'diff@{B}'][1]:+.1f},{r[f'diff@{B}'][2]:+.1f}]" for B in P2.BUDGETS)
            + f" | T1 {r['@4096_T1']:.1f}/{r['HC@4096_T1']:.1f} T2 {r['@4096_T2']:.1f}/{r['HC@4096_T2']:.1f}")
    log("ALLDONE")


if __name__ == "__main__":
    main()
