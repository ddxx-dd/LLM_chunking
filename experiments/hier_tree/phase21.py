"""21단계(2026-11-19): 자연 경계 + 뒤쪽으로만 합치기 잎 — 목차 트리 부모, 잎 평균 올라가기(0.05).
잎 만들기: 구조 엔트로피가 스스로 나눈 자연 덩어리(phase9.tree_natural: 더 나눠도 이득 없으면 멈춤, 400토큰 넘으면 강제 둘로)를 문서 앞에서부터 보며,
           새 잎은 자연 경계에서 시작하고, 잎이 최소 크기 m보다 작으면 다음 자연 덩어리를 뒤에 붙임(앞으로는 안 붙임). m은 잎 평균 ≈ 180이 되게 이분 탐색.
부모: 목차 트리(꺾이는 점 + 모든 층 다듬기)를 이 잎 위로 매핑(phase10.parents_for). 올라가기: 잎 평균 0.05(phase18 'mean').
비교: 지금 최선(목차 트리 자체 잎 + 잎 평균). 제목 줄이 잎 맨 앞에 오는 비율도 잼. HiCBench 평가 110편 / GutenQA 25권, 공정 채점. 결과 out/p21_<데이터셋>.json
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
import phase9 as P9  # noqa: E402
import quick as Qk  # noqa: E402

OUT = P2.OUT
log = K.log


def natural_pieces(S, tk):
    nodes, root = P9.tree_natural(S, tk)
    return sorted((nd["lo"], nd["hi"]) for nd in nodes if not nd["kids"])


def forward_pack(pieces, tk, m):
    c = np.concatenate([[0], np.cumsum(tk)]); out = []; cur = None
    for a, b in pieces:
        if cur is None:
            cur = [a, b]
        elif c[cur[1] + 1] - c[cur[0]] < m and c[b + 1] - c[cur[0]] <= 600:
            cur[1] = b
        else:
            out.append(tuple(cur)); cur = [a, b]
    if cur:
        out.append(tuple(cur))
    if len(out) > 1 and c[out[-1][1] + 1] - c[out[-1][0]] < m / 3:     # 맨 끝 자투리는 앞에 붙임
        out[-2] = (out[-2][0], out[-1][1]); out.pop()
    return out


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
        texts_all = docs; use = sorted(docs); U = {}; gold = {}
        for d in use:
            us, _ = K.doc_units(docs[d], {"headings": [], "tables": []}, count)
            U[d] = (us, K.unit_vecs(us, memo).astype(np.float64), np.array([u["tok"] for u in us]))
    S = {d: Qk.sims(U[d][1], "raw") for d in use}
    pieces = {d: natural_pieces(S[d], U[d][2]) for d in use}
    lo, hi = 20.0, 400.0
    for _ in range(14):                                        # 잎 평균 180이 되는 최소 크기 m
        m = (lo + hi) / 2
        sz = [U[d][2][a:b + 1].sum() for d in use for a, b in forward_pack(pieces[d], U[d][2], m)]
        if abs(np.mean(sz) - P10.TARGET) < 3:
            break
        lo, hi = (m, hi) if np.mean(sz) < P10.TARGET else (lo, m)
    log(f"{ds}: 자연 덩어리 평균 {np.mean([U[d][2][a:b + 1].sum() for d in use for a, b in pieces[d]]):.0f}토큰 → 최소 크기 m {m:.0f}, 잎 평균 {np.mean(sz):.0f}")
    per = {}; at_start = tot = 0
    for d in use:
        us, V, tk = U[d]; lv = forward_pack(pieces[d], tk, m)
        tn, tr = P14.build_hybrid(S[d], V, tk, None); per[d] = (us, lv, P10.parents_for(tn, tr, lv))
        if gold:
            st = {u["main"][0]: i for i, u in enumerate(us)}; gh = {st[a] for a in gold[d] if a in st}
            at_start += len(gh & {a for a, _ in lv}); tot += len(gh)
    f, texts = K.make_forest({d: texts_all[d] for d in use}, per, memo, llama)
    assert K.check_forest(f) == 0
    ltok = np.array([f.nodes[i]["tok"] for i in range(f.n)], float)
    qi = [i for i, q in enumerate(qas_all) if q["_id"] in set(use)]; qas = [qas_all[i] for i in qi]
    Q = memo([q["input"].lower() for q in qas])
    T = {cl: np.array([cl in (q.get("all_classes") or []) for q in qas]) for cl in ("T1", "T2")}
    tag = "hicbench" if ds == "hicbench" else "gutenqa25"
    rng = np.random.default_rng(0); r = {"m": m, "leaf_mean": float(np.mean(sz)), "head_at_leaf_start": 100 * at_start / max(tot, 1)}
    for B in P2.BUDGETS:
        ctx = []
        for k, q in enumerate(qas):
            qv = Q[k].astype(np.float32); order = climb.rank_in_doc(f, q["_id"], qv, 128)
            s_leaf = np.full(f.n, -9.0); ks = f.leaves_of[q["_id"]]; s_leaf[ks] = f.E[ks] @ qv
            items, over = P18.select_rule(f, order, qv, B, "mean", s_leaf, ltok); ctx.append(climb.render(f, texts_all, items, over, llama, B, texts))
        er = np.array(BR.erec(ds, qas, [c.replace(". ", ".") for c in ctx]))
        hl = [json.loads(l) for l in open(ROOT / f"experiments/hichunk/out/ctx_HC200AM_{tag}_{B}.jsonl")]
        hc = np.array(BR.erec(ds, qas, [hl[i]["context"].replace(". ", ".") for i in qi])); d_ = er - hc
        bs = d_[rng.integers(0, len(d_), (5000, len(d_)))].mean(1)
        r[f"@{B}"] = 100 * float(er.mean()); r[f"HC@{B}"] = 100 * float(hc.mean())
        r[f"diff@{B}"] = [100 * float(d_.mean()), 100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))]
        if ds == "hicbench" and B == 4096:
            for cl, mm in T.items():
                r[f"@4096_{cl}"] = 100 * float(er[mm].mean())
    (OUT / f"p21_{ds}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
    log(f"{ds} 자연경계+뒤로합치기: 제목 줄이 잎 맨 앞 {r['head_at_leaf_start']:.0f}% | " + " | ".join(f"{B}: {r[f'@{B}']:.1f} (HC {r[f'HC@{B}']:.1f}, 차 {r[f'diff@{B}'][0]:+.1f} [{r[f'diff@{B}'][1]:+.1f},{r[f'diff@{B}'][2]:+.1f}])" for B in P2.BUDGETS)
        + (f" | T1 {r['@4096_T1']:.1f} T2 {r['@4096_T2']:.1f}" if ds == "hicbench" else ""))
    log("ALLDONE")


if __name__ == "__main__":
    main()
