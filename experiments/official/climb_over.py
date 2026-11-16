"""A안 시험(tests 전용, 2026-11-16): 올라가기 조건 ③ 완화 — 마지막 칸은 예산을 넘어도 올라가고 잘라 담기.

기존(final): 부모가 남은 예산을 넘으면(③) 올라가지 않음 → 빠듯한 예산에서 큰 칸(긴 근거 덩어리)을 못 고름(analysis_semantic 참고).
A안(final_over): ①(cos(P) ≥ cos(잎) − δ)·②(cos(P) ≥ cos(부모 밖 다음 잎) + ε)를 통과한 부모가 예산을 넘으면 그 부모를 '넘침 칸'으로 담고 끝냄
  (더 위로는 안 감). 넘침 칸은 맨 뒤에 두고, 남은 예산만큼의 창을 '찾은 잎을 가운데'에 두고 잘라 담음(앞에서 자르면 잎이 잘릴 수 있음).
그 밖은 official_chunkers의 final과 같음(Ward 잎 + 통합 계층 S2, 소문자 검색, 문서별 상위 128, Llama 토큰 예산, 마지막 '\\n\\n' 연결 후 자르기).
δ·ε은 Qasper 검증 분할에서 예산마다 ERec 최고로 고르고 시험·HiCBench에 그대로. 비교: final(저장된 문맥), semantic(크기 맞춤), struct — 부트스트랩 10,000회.

  source env.sh && OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore experiments/official/climb_over.py
결과 experiments/official/out/chunkers/{over.json, over.md, ctx_final_over_<ds>_<B>.jsonl}
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "src")); sys.path.insert(0, str(HERE.parents[1] / "experiments/rag"))
import official_chunkers as O  # noqa: E402
import official_eval as OE  # noqa: E402

OUT = O.OUT
log = O.log


def climb_over(m, order, qv, delta, eps, Bud):
    nodes = m.nodes; cos = {}
    c = lambda v: cos.setdefault(v, float(m.E[v] @ qv) if (v < m.n or m.ok[v]) else -9.0)  # noqa: E731
    items, used, covered, over = [], 0, set(), None
    for li, leaf in enumerate(order):
        if used >= Bud:
            break
        if leaf in covered:
            continue
        cur, is_over = leaf, False
        while nodes[cur]["parent"] is not None:
            P = nodes[cur]["parent"]; NP = nodes[P]
            if c(P) < c(leaf) - delta:
                break
            nxt = next((x for x in order[li + 1:] if x not in covered and not (NP["lo"] <= x <= NP["hi"])), None)
            if nxt is not None and c(P) < c(nxt) + eps:
                break
            ins_p = [it for it in items if NP["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= NP["hi"]]
            if used + NP["tok"] - sum(nodes[it]["tok"] for it in ins_p) > Bud:
                if not ins_p:                      # 이미 담은 칸을 감싸는 부모는 넘침 칸으로 쓰지 않음(창 밖으로 잘려 나갈 수 있음) → 기존 규칙대로 멈춤
                    cur, is_over = P, True
                break
            cur = P
        if is_over:
            over = (cur, leaf)
            break
        N = nodes[cur]
        ins = [it for it in items if N["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= N["hi"]]
        if ins:                                    # climb_exp.climb과 같은 교체
            pos = min(items.index(it) for it in ins); items = [it for it in items if it not in ins]; items.insert(pos, cur)
            used += N["tok"] - sum(nodes[it]["tok"] for it in ins)
        else:
            items.append(cur); used += N["tok"]
        covered |= set(range(N["lo"], N["hi"] + 1))
    return items, over


def node_text(m, docs, d, v):
    nd = m.nodes[v]; r0, r1 = m.rows[nd["lo"]], m.rows[nd["hi"]]
    return r0["text"] if nd["lo"] == nd["hi"] else docs[d][r0["start"]:r1["end"]]


def render(cx, m, docs, d, items, over, B):
    parts = [node_text(m, docs, d, v) for v in items]
    if over is not None:
        v, leaf = over
        nd = m.nodes[v]; base = m.rows[nd["lo"]]["start"]
        txt = docs[d][base:m.rows[nd["hi"]]["end"]]
        ls, le = m.rows[leaf]["start"] - base, m.rows[leaf]["end"] - base
        R = B - len(cx.tok.encode("\n\n".join(parts + [""]), add_special_tokens=False)) if parts else B
        if R > 0:
            enc = cx.tok(txt, add_special_tokens=False, return_offsets_mapping=True)
            off = enc["offset_mapping"]; n = len(off)
            ks = next((i for i, (a, b) in enumerate(off) if b > ls), 0)
            ke = next((i for i, (a, b) in enumerate(off) if b >= le), n - 1)
            if n <= R:
                s = 0
            else:
                s = max(0, min(ks - max(0, R - (ke - ks + 1)) // 2, n - R))
            e = min(n, s + R)
            parts.append(txt[off[s][0]:off[e - 1][1]])
    return cx.tok.decode(cx.tok.encode("\n\n".join(parts))[:B], skip_special_tokens=True)


def contexts(cx, m, docs, qas, Q, delta, eps, B):
    out, n_over = [], 0
    for qi, q in enumerate(qas):
        ks = m.docpos.get(q["_id"], [])
        s = m.V[ks] @ Q[qi]
        order = [ks[int(x)] for x in np.argsort(-s, kind="stable")[:O.TOPK]]
        items, over = climb_over(m, order, Q[qi].astype(np.float32), delta, eps, B)
        n_over += over is not None
        out.append(render(cx, m, docs, q["_id"], items, over, B))
    return out, n_over / max(len(qas), 1)


def main():
    import torch
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    data = {"qasper_dev": O.build_qasper_dev(), **OE.build_data()}
    cx = O.Ctx()
    srecs = {ds: {d: O.srec_of(t) for d, t in docs.items()} for ds, (docs, _) in data.items()}
    Qs = {ds: cx.lmemo([q["input"].lower() for q in qas]) for ds, (_, qas) in data.items()}
    trees = {}
    for ds, (docs, _) in data.items():
        ch = O.chunk_docs(cx, "ours", None, docs, srecs[ds])
        trees[ds], info = O.build_tree(cx, ch, docs, srecs[ds], "S2")
        log(f"{ds} 트리: {info}")
    res, tune, per = {}, {}, {}
    for B in O.BUDGETS:
        docs, qas = data["qasper_dev"]; grid = []
        for dl in O.DELTAS:
            for ep in O.EPSS:
                ctxs, fo = contexts(cx, trees["qasper_dev"], docs, qas, Qs["qasper_dev"], dl, ep, B)
                sc = 100 * float(np.mean(O.erec_list("qasper_dev", qas, ctxs, "evidences_first")))
                grid.append({"delta": dl, "eps": ep, "erec": sc, "over": fo}); log(f"튜닝 @{B} δ {dl} ε {ep}: {sc:.2f} (넘침 {100 * fo:.0f}%)")
        tune[B] = max(grid, key=lambda g: g["erec"])
        for ds in ("qasper_all", "HiCBench"):
            docs, qas = data[ds]
            ctxs, fo = contexts(cx, trees[ds], docs, qas, Qs[ds], tune[B]["delta"], tune[B]["eps"], B)
            key = "evidences_first" if ds.startswith("qasper") else "evidences"
            er = O.erec_list(ds, qas, ctxs, key)
            r = {"erec": 100 * float(np.mean(er)), "over": fo, "ctx_tok": float(np.mean(cx.llama_count(ctxs)))}
            if ds == "HiCBench":
                for cl in ("T1", "T2"):
                    r[cl] = 100 * float(np.mean([e for e, q in zip(er, qas) if cl in (q.get("all_classes") or [])]))
            res.setdefault(ds, {})[B] = r; per[(ds, B)] = np.array(er)
            with open(OUT / f"ctx_final_over_{ds}_{B}.jsonl", "w") as f:
                for q, c, e in zip(qas, ctxs, er):
                    f.write(json.dumps({"index": q["index"], "_id": q["_id"], "context": c, "erec": e}, ensure_ascii=False) + "\n")
            log(f"평가 {ds} @{B}: {r}")
    L = ["# A안(마지막 칸은 넘쳐도 올라가 잘라 담기) 대 기존 최종안(ERec ×100, 대괄호 95% 구간)\n",
         "튜닝: " + ", ".join(f"@{B} δ {t['delta']} ε {t['eps']}" for B, t in tune.items()) + "\n",
         "| 데이터 | 예산 | A안 | 넘침 질문 비율 | 대 기존 final | 대 semantic | 대 struct |", "|---|---|---|---|---|---|---|"]
    eff = {}
    for ds in ("qasper_all", "HiCBench"):
        for B in O.BUDGETS:
            a = per[(ds, B)]; rng = np.random.default_rng(0); idx = rng.integers(0, len(a), size=(10000, len(a)))
            cells = []
            for other in ("final", "semantic", "struct"):
                b = np.array([json.loads(l)["erec"] for l in open(OUT / f"ctx_{other}_{ds}_{B}.jsonl")])
                d = a - b; bs = d[idx].mean(1)
                eff[f"{ds}@{B} − {other}"] = [100 * d.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)]
                cells.append("%+.1f [%+.1f, %+.1f]" % tuple(eff[f"{ds}@{B} − {other}"]))
            r = res[ds][B]
            L.append(f"| {ds} | {B} | {r['erec']:.1f}" + (f" (T1 {r['T1']:.1f}, T2 {r['T2']:.1f})" if ds == "HiCBench" else "") +
                     f" | {100 * r['over']:.0f}% | " + " | ".join(cells) + " |")
    (OUT / "over.json").write_text(json.dumps({"tune": tune, "results": res, "effects": eff}, ensure_ascii=False, indent=1, default=float))
    (OUT / "over.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    log("ALLDONE")


if __name__ == "__main__":
    main()
