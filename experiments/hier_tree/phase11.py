"""11단계(2026-11-19): 검색 방식 '찍고 위아래로' — 트리는 현재 최선(구조 엔트로피 + 잎 180 + 경계 다듬기) 그대로.
  climb       기준: 잎에서 올라가기(rag.climb, δ 0.01)
  any_up      모든 칸(임베딩 있는 잎·위 칸, 예산 이하)을 질문 코사인으로 줄 세워 가장 잘 맞는 칸을 찍음 → 부모가 (점수 ≥ 찍은 칸 − δ)이고 예산에 들어가면 위로
  any_updown  any_up + 아래로: 찍은 칸이 위 칸이면 자식 중 (점수 < 찍은 칸 − δd)인 가지를 빼고 남은 자식들만 담음
  leaf_updown 찍기는 잎에서만 + 위아래
겹침: 이미 담은 범위와 겹치는 칸은 건너뜀(부모로 올라갈 때는 이미 담은 자식을 부모로 바꿈). 문맥 = 담은 칸 글을 담은 순서대로, 예산에서 자름.
제목 지운 HiCBench, 예산 4k·2k·1k. 결과 out/p11.json
"""
import json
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
import phase2 as P2  # noqa: E402
import phase8 as P8  # noqa: E402
import quick as Qk  # noqa: E402

OUT = P2.OUT
log = K.log
DELTA = 0.01


def anchor_select(f, kids, doc, qv, budget, mode, dd):
    nodes = f.nodes
    cand = [v for v in range(len(nodes)) if nodes[v]["doc"] == doc and f.ok[v] and nodes[v]["tok"] <= budget and (mode != "leaf" or v < f.n)]
    if not cand:
        return []
    sc = {v: float(f.E[v] @ qv) for v in cand}
    order = sorted(cand, key=lambda v: (-sc[v], nodes[v]["lo"]))
    items, used, covered = [], 0, set()
    span = lambda v: set(range(nodes[v]["lo"], nodes[v]["hi"] + 1))  # noqa: E731
    for v in order:
        if used >= budget:
            break
        if span(v) & covered:
            continue
        cur = v
        while True:                                        # 위로
            p = nodes[cur]["parent"]
            if p is None or not f.ok[p] or float(f.E[p] @ qv) < sc.get(cur, float(f.E[cur] @ qv)) - DELTA:
                break
            inside = [it for it in items if span(it) <= span(p)]
            extra = nodes[p]["tok"] - sum(nodes[it]["tok"] for it in inside)
            if (span(p) - span(cur)) & (covered - set().union(*[span(it) for it in inside]) if inside else covered):
                break                                      # 부모가 다른 담은 칸과 부분 겹침
            if used + extra > budget:
                break
            cur = p
        take = [cur]
        if mode in ("updown", "leaf") and cur >= f.n and f.ok[cur]:   # 아래로: 관련 없는 자식 가지 빼기
            s_anc = sc[v]                                  # 기준 = 처음 찍은 칸의 점수, 찍은 칸이 든 가지는 항상 남김
            ks = kids.get(cur, [])
            keep = [k for k in ks if span(v) <= span(k) or not f.ok[k] or float(f.E[k] @ qv) >= s_anc - dd]
            if keep and len(keep) < len(ks):
                take = keep
        inside = [it for it in items if any(span(it) <= span(t) for t in take)]
        items = [it for it in items if it not in inside]
        used -= sum(nodes[it]["tok"] for it in inside)
        for t in take:
            items.append(t); used += nodes[t]["tok"]; covered |= span(t)
    return items


def render(f, texts, items, tok, budget):
    parts = [texts[i] if i < f.n else "\n".join(texts[j] for j in range(f.nodes[i]["lo"], f.nodes[i]["hi"] + 1)) for i in items]
    return tok.decode(tok.encode("\n\n".join(parts), add_special_tokens=False)[:budget], skip_special_tokens=True)


def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode, make_token_counter
    from rag import chunks as C
    from bench import retrieval as BR
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    enc = make_encode(load_embedder()); count = make_token_counter(); memo = C.memo_encode(enc)
    texts_all, gold, U, qas = P10.load_units(False, count, memo)
    trees = {d: (u[0], *P8.tree_scaled(Qk.sims(u[1], "raw"), "base"), u[2]) for d, u in U.items()}
    th, _ = K.match_theta([(n, r, t) for _, n, r, t in trees.values()], P10.TARGET)
    per = {}
    for d, (us, nodes, root, tk) in trees.items():
        lv = P10.leaves_of(nodes, root, tk, th, U[d][1], {"refine"}); per[d] = (us, lv, P10.parents_for(nodes, root, lv))
    f, texts = K.make_forest(texts_all, per, memo, llama)
    kids = {}
    for v, nd in enumerate(f.nodes):
        if nd["parent"] is not None:
            kids.setdefault(nd["parent"], []).append(v)
    for p in kids:
        kids[p].sort(key=lambda v: f.nodes[v]["lo"])
    Q = memo([q["input"].lower() for q in qas])
    T = {cl: np.array([cl in (q.get("all_classes") or []) for q in qas]) for cl in ("T1", "T2")}
    res = {}
    configs = [(x, m, d) for x, m, d in [("any_updown_fix", "updown", 0.03), ("any_updown_fix05", "updown", 0.05), ("leaf_updown_fix", "leaf", 0.05)] if len(sys.argv) < 2 or x in sys.argv[1].split(",")]
    for name, mode, dd in configs:
        t0 = time.time(); r = {}
        for B in P2.BUDGETS:
            if name == "climb":
                ctx = BR.climb_contexts(f, texts, texts_all, qas, Q, DELTA, None, llama, B)[0]
            else:
                ctx = [render(f, texts, anchor_select(f, kids, q["_id"], Q[i].astype(np.float32), B, mode, dd), llama, B) for i, q in enumerate(qas)]
            er = np.array(BR.erec("hicbench", qas, ctx)); r[f"@{B}"] = 100 * float(er.mean()); np.save(OUT / f"erec11_{name}_{B}.npy", er)
            if B == 4096:
                for cl, m in T.items():
                    r[f"@4096_{cl}"] = 100 * float(er[m].mean())
        res[name] = r; (OUT / "p11_fix.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        log(f"{name}: " + ", ".join(f"{k} {v:.1f}" for k, v in r.items()) + f" ({time.time() - t0:.0f}s)")
    log("ALLDONE")


if __name__ == "__main__":
    main()
