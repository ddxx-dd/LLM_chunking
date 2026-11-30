"""목차 트리가 HiChunk에 지는 질문 분석(2026-11-19) — HiCBench 평가 110편, 공정 채점, 예산 4,096.
질문마다: 근거 문장이 든 잎(목차 트리 잎), 그 잎들의 검색 순위, 우리가 담은 칸(개수·크기·부모 여부·근거 밀도), HiChunk 문맥의 근거 밀도.
실패 유형: rank(근거 잎이 순위 밖/낮음) / climb(큰 칸에 올라가 근거 없는 글에 예산 씀) / blur(근거 잎이 여러 절 섞임) / spread(근거가 예산보다 넓게 흩어짐)
결과 out/analyze_toc.json, out/analyze_toc.md(대표 사례 포함)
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
import phase12 as P12  # noqa: E402
import phase14 as P14  # noqa: E402
import phase2 as P2  # noqa: E402
import phase18 as P18  # noqa: E402

OUT = P2.OUT
B = 4096


def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode, make_token_counter
    from rag import chunks as C, climb
    from bench import data as D, retrieval as BR
    from bench.hichunk_official import normalize_answer as NA
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    enc = make_encode(load_embedder()); count = make_token_counter(); memo = C.memo_encode(enc)
    docs0, qas_all = D.load("hicbench")
    texts_all, gold, units = pickle.loads((P2.CACHE / "p2_hicbench_nohead.pkl").read_bytes())
    alld = sorted(d for d in units if units[d][0]); dev = sorted(units)[::6][:20]; ev = [d for d in alld if d not in dev]
    U = {d: (units[d][0], units[d][1].astype(np.float64), np.array([u["tok"] for u in units[d][0]])) for d in alld}
    G = {d: P12.gold_info(docs0[d], U[d][0]) for d in ev}
    f, texts, struct, _ = P14.make(U, ev, "toc", memo, llama, texts_all)
    qi = [i for i, q in enumerate(qas_all) if q["_id"] in set(ev)]; qas = [qas_all[i] for i in qi]
    Q = memo([q["input"].lower() for q in qas])
    hl = [json.loads(l) for l in open(ROOT / f"experiments/hichunk/out/ctx_HC200AM_hicbench_{B}.jsonl")]
    fx = lambda s: NA(s.replace(". ", "."))  # noqa: E731
    ltn = [fx(t) for t in texts]
    leaf_tok = np.array([f.nodes[i]["tok"] for i in range(f.n)])
    # 잎마다 실제 제목 수(섞임 정도): 잎이 덮는 단위 중 지운 제목 단위 개수
    unit_start = {}
    for d in ev:
        for j, u in enumerate(U[d][0]):
            unit_start[(d, u["main"][0])] = j
    heads_in_leaf = np.zeros(f.n, int)
    for i in range(f.n):
        d = f.docs[i]; ga = set(G[d][0]); us = U[d][0]
        a = unit_start.get((d, f.starts[i])); b_ = None
        if a is None:
            continue
        j = a; cnt = 0
        while j < len(us) and us[j]["main"][0] < f.ends[i]:
            cnt += j in ga; j += 1
        heads_in_leaf[i] = cnt
    rows = []
    for k, q in enumerate(qas):
        qv = Q[k].astype(np.float32); d = q["_id"]
        order = climb.rank_in_doc(f, d, qv, 128)
        s_leaf = np.full(f.n, -9.0); ks_ = f.leaves_of[d]; s_leaf[ks_] = f.E[ks_] @ qv
        items, over = P18.select_rule(f, order, qv, B, "mean", s_leaf, leaf_tok.astype(float))
        ctx = climb.render(f, texts_all, items, over, llama, B, texts)
        ours = BR.erec("hicbench", [q], [ctx.replace(". ", ".")])[0]
        hctx = hl[qi[k]]["context"]; hc = BR.erec("hicbench", [q], [hctx.replace(". ", ".")])[0]
        evs = [NA(e.lstrip("# ").replace(". ", ".")) for e in q["evidences"] if e.strip()]
        leaves_d = f.leaves_of[d]
        ev_leaf = [next((i for i in leaves_d if e and e in ltn[i]), None) for e in evs]
        ev_leaf_set = sorted({i for i in ev_leaf if i is not None})
        rank = {leaf: r for r, leaf in enumerate(order)}
        ev_ranks = [rank.get(i, 999) for i in ev_leaf_set]
        sel_leaves = set()
        for v in items:
            sel_leaves |= set(range(f.nodes[v]["lo"], f.nodes[v]["hi"] + 1))
        if over is not None:
            sel_leaves.add(over[1])
        sel_tok = sum(f.nodes[v]["tok"] for v in items)
        ev_tok_sel = sum(leaf_tok[i] for i in sel_leaves if i in ev_leaf_set)
        cnorm = fx(ctx); hnorm = fx(hctx)
        rows.append({"q": k, "doc": d, "T": "T2" if "T2" in (q.get("all_classes") or []) else "T1", "ours": ours, "hc": hc,
                     "n_ev": len(evs), "ev_leaves": len(ev_leaf_set), "ev_rank_min": min(ev_ranks) if ev_ranks else 999,
                     "ev_rank_med": float(np.median(ev_ranks)) if ev_ranks else 999, "ev_leaf_selected": len(set(ev_leaf_set) & sel_leaves),
                     "n_items": len(items), "n_parent": sum(v >= f.n for v in items), "item_tok_mean": float(np.mean([f.nodes[v]["tok"] for v in items])) if items else 0,
                     "overflow": over is not None, "density_ours": ev_tok_sel / max(sel_tok, 1),
                     "ev_leaf_heads_mean": float(np.mean([heads_in_leaf[i] for i in ev_leaf_set])) if ev_leaf_set else 0,
                     "hc_ev_found": sum(e in hnorm for e in evs), "ours_ev_found": sum(e in cnorm for e in evs),
                     "ev_total_tok": int(sum(leaf_tok[i] for i in ev_leaf_set)), "question": q["input"][:200], "dom": d.split("_")[1], "hc_items_tok": len(llama.encode(hctx, add_special_tokens=False))})
    (OUT / "analyze_toc_mean.json").write_text(json.dumps(rows, ensure_ascii=False, indent=0))
    R = rows; lose = [r for r in R if r["ours"] < r["hc"] - 0.05]; win = [r for r in R if r["ours"] > r["hc"] + 0.05]; tie = [r for r in R if abs(r["ours"] - r["hc"]) <= 0.05]
    L = [f"# 목차 트리 대 HiChunk — 질문별 분석(HiCBench 평가 110편, 공정 채점, 4k)\n", f"질문 {len(R)}: 짐 {len(lose)} / 비김 {len(tie)} / 이김 {len(win)}\n"]
    def stats(S, name):
        a = lambda key: np.mean([r[key] for r in S]) if S else float("nan")  # noqa: E731
        return (f"| {name} | {len(S)} | {100 * a('ours'):.1f} / {100 * a('hc'):.1f} | {a('n_ev'):.1f} | {a('ev_leaves'):.1f} | {np.median([r['ev_rank_min'] for r in S]) if S else 0:.0f} | "
                f"{a('ev_leaf_selected') / max(a('ev_leaves'), 1e-9) * 100:.0f}% | {a('n_items'):.1f} ({a('n_parent'):.1f}) | {a('item_tok_mean'):.0f} | {100 * a('overflow'):.0f}% | "
                f"{100 * a('density_ours'):.0f}% | {a('ev_leaf_heads_mean'):.1f} | {a('ev_total_tok'):.0f} |")
    L += ["| 묶음 | 질문 | ERec 우리/HC | 근거 문장 수 | 근거 든 잎 수 | 근거 잎 최고 순위(중앙) | 근거 잎 중 담긴 비율 | 담은 칸(부모) | 칸 평균 토큰 | 넘침 | 근거 밀도 | 근거 잎 안 제목 수 | 근거 잎 총 토큰 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|", stats(lose, "짐"), stats(tie, "비김"), stats(win, "이김"),
          stats([r for r in lose if r["T"] == "T1"], "짐·T1"), stats([r for r in lose if r["T"] == "T2"], "짐·T2")]
    # 실패 유형
    def ftype(r):
        if r["ev_total_tok"] > B:
            return "spread(근거가 예산보다 넓음)"
        if r["ev_leaf_selected"] < r["ev_leaves"] and r["ev_rank_min"] > 10:
            return "rank(근거 잎 순위 낮음)"
        if r["n_parent"] > 0 and r["density_ours"] < 0.5 and r["ev_leaf_selected"] < r["ev_leaves"]:
            return "climb(큰 칸에 예산 소모)"
        if r["ev_leaf_heads_mean"] >= 2:
            return "blur(근거 잎에 절 여러 개)"
        return "기타(근거 잎 일부만 순위 안)"
    from collections import Counter
    c = Counter(ftype(r) for r in lose)
    L += ["\n## 진 질문의 실패 유형\n", "| 유형 | 질문 수 | 비율 |", "|---|---|---|"] + [f"| {k} | {v} | {100 * v / len(lose):.0f}% |" for k, v in c.most_common()]
    L.append("\n## 크게 진 사례(ERec 차이 큰 순 8개)\n")
    for r in sorted(lose, key=lambda r: r["ours"] - r["hc"])[:8]:
        L.append(f"- [{r['T']}] {r['doc'][:30]} | 우리 {100 * r['ours']:.0f} / HC {100 * r['hc']:.0f} | 근거 {r['n_ev']}문장·잎 {r['ev_leaves']}개(담김 {r['ev_leaf_selected']}) | 근거 잎 순위 최고 {r['ev_rank_min']}, 중앙 {r['ev_rank_med']:.0f} | "
                 f"담은 칸 {r['n_items']}(부모 {r['n_parent']}, 평균 {r['item_tok_mean']:.0f}토큰, 넘침 {r['overflow']}) | 근거 밀도 {100 * r['density_ours']:.0f}% | 유형 {ftype(r)}\n  질문: {r['question']}")
    (OUT / "analyze_toc_mean.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
