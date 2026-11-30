"""HiChunk에 진 질문 실패 유형 분류(2026-11-20). HiCBench 평가 110편, 4k, 최종안(기본 설정 + 잎 평균 0.05).
질문마다 올라가기 과정을 추적: 찍은 잎·순위, 위 칸 평균 vs 기준, 멈춘 이유(기준/예산). 근거 잎을 덮는 가장 작은 우리 칸(LCA) vs 근거를 덮는 가장 작은 실제 절 크기.
결과 out/analyze_loss.json, out/analyze_loss.md
"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree", "experiments/hichunk/official"):
    sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)
import grid as GR, quick as Qk, cands as K, nohead as N
B = 4096; TAU = 0.05


def trace_select(f, order, s_leaf, ltok, budget=B, tau=TAU):
    nodes = f.nodes; items, used, covered, over, log = [], 0, set(), None, []
    for r, leaf in enumerate(order):
        if used >= budget: break
        if leaf in covered: continue
        cur, is_over, steps, why = leaf, False, [], "뿌리"
        while nodes[cur]["parent"] is not None:
            P = nodes[cur]["parent"]; NP = nodes[P]; lo, hi = NP["lo"], NP["hi"]
            s, w = s_leaf[lo:hi + 1], ltok[lo:hi + 1]; m = float((s * w).sum() / max(w.sum(), 1)); th = s_leaf[leaf] - tau
            if m < th:
                steps.append((P, NP["tok"], m, th, "기준")); why = "기준"; break
            ins_p = [it for it in items if NP["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= NP["hi"]]
            if used + NP["tok"] - sum(nodes[it]["tok"] for it in ins_p) > budget:
                steps.append((P, NP["tok"], m, th, "예산")); why = "예산"
                if not ins_p: cur, is_over = P, True
                break
            steps.append((P, NP["tok"], m, th, "통과")); cur = P
        log.append({"rank": r, "leaf": leaf, "s": float(s_leaf[leaf]), "steps": steps, "stop": why, "node": cur, "over": is_over})
        if is_over: over = (cur, leaf); break
        Nd = nodes[cur]; ins = [it for it in items if Nd["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= Nd["hi"]]
        if ins:
            pos = min(items.index(it) for it in ins); items = [it for it in items if it not in ins]; items.insert(pos, cur); used += Nd["tok"] - sum(nodes[it]["tok"] for it in ins)
        else:
            items.append(cur); used += Nd["tok"]
        covered |= set(range(Nd["lo"], Nd["hi"] + 1))
    return items, over, log


def main():
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode, make_token_counter
    from rag import chunks as C, climb
    from bench import data as D, retrieval as BR
    from bench.hichunk_official import normalize_answer as NA
    import splitter as SP
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct"); bge = AutoTokenizer.from_pretrained("BAAI/bge-m3")
    memo = C.memo_encode(make_encode(load_embedder())); count = make_token_counter()
    texts_all, U, G, use, qas_all = GR.load_data("hicbench", count, memo); docs0, _ = D.load("hicbench")
    R = json.load(open(HERE / "out/grid/H_s180_k12_m50_n10_r1.json")); th = R["theta"]
    qi = [i for i, q in enumerate(qas_all) if q["_id"] in set(use)]; qas = [qas_all[i] for i in qi]
    ours = np.array(R["ctx"]["mean0.05@4096"]["erec"])
    HL = [json.loads(l) for l in open(ROOT / "experiments/hichunk/out/ctx_HC200AM_hicbench_4096.jsonl")]
    hc = np.array(BR.erec("hicbench", qas, [HL[i]["context"].replace(". ", ".") for i in qi]))
    per = {d: (U[d][0], *K.cut(*GR.build(Qk.sims(U[d][1], "raw"), U[d][1], U[d][2], th, GR.CENTER), U[d][2], 0)) for d in use}
    f, texts = K.make_forest({d: texts_all[d] for d in use}, per, memo, llama)
    ltok = np.array([f.nodes[i]["tok"] for i in range(f.n)], float)
    fx = lambda s: NA(s.replace(". ", "."))
    ntok = lambda d, a, b: len(llama.encode(texts_all[d][a:b], add_special_tokens=False))
    gsec = {}
    for d in use:
        _, g = N.strip_heads(docs0[d]); g = sorted(g); L = len(texts_all[d]); secs = []
        for i, (a, _, l) in enumerate(g):
            e = next((g[j][0] for j in range(i + 1, len(g)) if g[j][2] <= l), L); secs.append((a, e, l))
        gsec[d] = secs
    Q = memo([q["input"].lower() for q in qas]); rows = []
    for k, q in enumerate(qas):
        d = q["_id"]; qv = Q[k].astype(np.float32); order = climb.rank_in_doc(f, d, qv)
        s_leaf = np.full(f.n, -9.0); ks = f.leaves_of[d]; s_leaf[ks] = f.E[ks] @ qv
        items, over, log = trace_select(f, order, s_leaf, ltok)
        evs = [fx(e.lstrip("# ")) for e in q["evidences"] if e.strip()]
        evl = sorted(i for i in ks if any(e and e in fx(texts[i]) for e in evs))
        rank = {l: r for r, l in enumerate(order)}
        sel = set()
        for v in items: sel |= set(range(f.nodes[v]["lo"], f.nodes[v]["hi"] + 1))
        if over: sel |= {over[1]}
        row = {"k": k, "doc": d, "ours": float(ours[k]), "hc": float(hc[k]), "n_ev": len(evs), "evl": evl, "T": "T2" if "T2" in (q.get("all_classes") or []) else "T1"}
        if evl:
            a = min(f.starts[i] for i in evl); b = max(f.ends[i] for i in evl)
            lca = evl[0]
            while not (f.nodes[lca]["lo"] <= evl[0] and evl[-1] <= f.nodes[lca]["hi"]): lca = f.nodes[lca]["parent"]
            cand = [(e - s0, s0, e) for s0, e, l in gsec[d] if s0 <= a + 5 and b <= e + 5]
            row["ev_tok"] = ntok(d, a, b); row["lca_tok"] = int(f.nodes[lca]["tok"])
            row["gold_tok"] = ntok(d, min(cand)[1], min(cand)[2]) if cand else None
            row["best_rank"] = min(rank[i] for i in evl)
            row["anchored"] = [x["leaf"] for x in log if x["leaf"] in evl]
            row["ev_in_ctx"] = len(set(evl) & sel) / len(evl)
            ev_anchor = [x for x in log if x["leaf"] in evl]
            row["stop_at_ev"] = [x["stop"] for x in ev_anchor]
            row["table_ev"] = float(np.mean([texts[i].count("&") >= 8 or "tabular" in texts[i] for i in evl]))
            row["tok_ev_leaf_mean"] = float(np.mean(ltok[evl]))
        row["anchors_used"] = len(log); row["last_rank"] = log[-1]["rank"] if log else 0
        waste = sum(f.nodes[v]["tok"] for v in items if v >= f.n and not (set(range(f.nodes[v]["lo"], f.nodes[v]["hi"] + 1)) & set(evl)))
        row["waste_big"] = waste / B; row["n_items"] = len(items); row["climbed"] = sum(v >= f.n for v in items)
        row["log"] = [{kk: (vv if kk != "steps" else [(int(a), int(b), round(c, 4), round(dd, 4), e) for a, b, c, dd, e in vv]) for kk, vv in x.items()} for x in log]
        rows.append(row)
    json.dump(rows, open(HERE / "out/analyze_loss.json", "w"), ensure_ascii=False)
    pickle_path = HERE / "cache/analyze_loss_forest.pkl"
    import pickle; pickle_path.write_bytes(pickle.dumps({"f": f, "texts": texts}))
    print("저장", len(rows))


if __name__ == "__main__":
    main()
