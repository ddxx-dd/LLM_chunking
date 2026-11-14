"""질문 적응형 청커 시험(tests 전용, 2026-11-13): Ward 청크 트리 + 질문 시점에 청크 확정.

색인 시점(질문 없음): 청크(잎) = 기존 청크(struct 또는 우리 tree_ward). 같은 절 안의 연속 잎을 Ward로 아래에서부터 합쳐 이진 트리(덴드로그램)를 만든다
  (이웃끼리만, ΔSSE = SSE(A∪B) − SSE(A) − SSE(B)가 가장 작은 쌍부터, SSE = M − ‖S‖²/M, M = 문단 토큰 합, S = Σ m_u v_u 문단 단위 bge-m3).
  노드마다 M, S, 토큰 수 저장(추가 임베딩 없음).
질문 시점: 잎을 코사인 순위대로 보며 예산 T까지 담는다. 잎마다 트리를 올라갈지 판단:
  r(N) = q · S_N / M_N (노드 안 문단들의 질문 유사도 토큰 가중 평균)
  부모 P로 올라감 ⇔ r(P) ≥ α · r(잎) 이고 P를 넣어도 예산 안(이미 담긴 P 안의 조각은 빼고 셈). 올라갈 수 없으면 거기서 확정.
  이미 담긴 노드에 덮인 잎은 건너뜀. 예산 뒤로는 남은 잎을 원래 순위대로 붙임(순위 지표용).
예산 지표는 예산(1k/2k/4k)마다 따로 만든 목록으로, 순위 지표(근거 MRR·상위5·F1)는 2,048 목록으로.

  source env.sh && PYTHONPATH=src .venv311/bin/python -W ignore tests/rag/adaptive_ward.py --dataset docx_corpus
결과 tests/rag/out/adaptive/summary.jsonl
"""
import argparse
import bisect
import json
import pickle
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(HERE))
import ctx_header as CH  # noqa: E402
import hier_chunk as HC  # noqa: E402
from rag import budget as B, chunks as C, index as I, metrics as M  # noqa: E402
from rag.datasets import load  # noqa: E402

OUT = HERE / "out" / "adaptive"
ALPHAS = [0.7, 0.8, 0.9, 0.95, 1.0]


def build_tree(secs, cM, cS, ntok):
    """→ 노드 목록 {lo, hi(잎 번호 구간, 포함), M, S, tok, parent}, 잎 i = 노드 i."""
    nodes = [{"lo": i, "hi": i, "M": cM[i], "S": cS[i], "tok": ntok[i], "parent": None} for i in range(len(ntok))]
    sse = lambda Mv, Sv: Mv - float(Sv @ Sv) / Mv  # noqa: E731
    for s in secs:
        cur = list(s)
        while len(cur) > 1:
            best, bk = None, None
            for k in range(len(cur) - 1):
                a, b = nodes[cur[k]], nodes[cur[k + 1]]
                d = sse(a["M"] + b["M"], a["S"] + b["S"]) - sse(a["M"], a["S"]) - sse(b["M"], b["S"])
                if best is None or d < best:
                    best, bk = d, k
            a, b = cur[bk], cur[bk + 1]
            nodes.append({"lo": nodes[a]["lo"], "hi": nodes[b]["hi"], "M": nodes[a]["M"] + nodes[b]["M"], "S": nodes[a]["S"] + nodes[b]["S"],
                          "tok": nodes[a]["tok"] + nodes[b]["tok"], "parent": None})
            nodes[a]["parent"] = nodes[b]["parent"] = len(nodes) - 1
            cur[bk:bk + 2] = [len(nodes) - 1]
    return nodes


def adaptive(order, q, nodes, alpha, T):
    items, used = [], 0            # items: 노드 번호(원문 구간 lo..hi)
    covered = set()
    for c in order:
        if used >= T:
            break
        if c in covered:
            continue
        rleaf = float(q @ nodes[c]["S"]) / nodes[c]["M"]
        cur = c
        while nodes[cur]["parent"] is not None:
            p = nodes[cur]["parent"]; P = nodes[p]
            inside = [it for it in items if P["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= P["hi"]]
            extra = P["tok"] - sum(nodes[it]["tok"] for it in inside) - (nodes[c]["tok"] if True else 0)
            if float(q @ P["S"]) / P["M"] >= alpha * rleaf and used + nodes[c]["tok"] + extra <= T:
                cur = p
            else:
                break
        N = nodes[cur]
        inside = [it for it in items if N["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= N["hi"]]
        if inside:
            pos = min(items.index(it) for it in inside)
            items = [it for it in items if it not in inside]; items.insert(pos, cur)
            used += N["tok"] - sum(nodes[it]["tok"] for it in inside)
        else:
            items.append(cur); used += N["tok"]
        covered |= set(range(N["lo"], N["hi"] + 1))
    rest = [c for c in order if c not in covered]
    return items + rest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)  # noqa: E731
    ds = load(a.dataset); docs = sorted(ds.docs)
    qs = sorted(ds.qs, key=lambda q: q.qid)
    starts = M.token_starts(ds, log=log)
    hp = CH.heading_paths(ds)
    qpos, QV = I.question_vectors(ds, None)
    if ds.name == "qasper":
        tw = "tw_l" + json.loads((ROOT / "tests/rag/out/qasper_indoc.json").read_text())["_tune"]["best"]
    else:
        bud = json.loads((ROOT / "results/main/summary_budget.json").read_text())
        tw = next(r["name"] for r in bud if r["dataset"] == ds.name and r["name"].startswith("tw_"))
    cache = pickle.loads((ROOT / "tests/chunking/out/wfk/cache" / f"{ds.name}_t400.pkl").read_bytes())
    units, uV, k = [], [], 0
    for d in docs:
        nu = len(cache["units"][d]); units += [(d, u) for u in cache["units"][d]]; uV.append(cache["V"][k:k + nu]); k += nu
    uV = np.concatenate(uV).astype(np.float64); uV /= np.linalg.norm(uV, axis=1, keepdims=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for src in ("struct", tw):
        rows, V = I.load_vectors(ds, src)
        ntok = [r["n_tokens"] for r in rows]; spans = [C.row_spans(r) for r in rows]
        pos = {r["chunk_id"]: i for i, r in enumerate(rows)}
        by_doc = {}
        for i, r in enumerate(rows):
            by_doc.setdefault(r["doc_id"], []).append((r["start"], i))
        for d in by_doc:
            by_doc[d].sort()
        cM = np.zeros(len(rows)); cS = np.zeros((len(rows), uV.shape[1]))
        for j, (d, u) in enumerate(units):
            ss = by_doc[d]; i = ss[bisect.bisect_right(ss, (u["main"][0], 10 ** 12)) - 1][1]
            cM[i] += u["tok"]; cS[i] += u["tok"] * uV[j]
        cM = np.maximum(cM, 1e-9)
        secs, cur, ck = [], [], None
        for i, r in enumerate(rows):
            hs = hp.get(r["doc_id"], ([], []))[0]
            key = (r["doc_id"], bisect.bisect_right(hs, r["start"]) - 1)
            if cur and key != ck:
                secs.append(cur); cur = []
            cur.append(i); ck = key
        secs.append(cur)
        t0 = time.time(); nodes = build_tree(secs, cM, cS, ntok)
        log(f"{src}: 잎 {len(rows):,}, 노드 {len(nodes):,} ({time.time() - t0:.0f}s)")
        nspan = []
        for N in nodes:
            nspan.append([x for i in range(N["lo"], N["hi"] + 1) for x in spans[i][:-1]] + [(rows[N["lo"]]["start"], rows[N["hi"]]["end"])])
        if ds.name == "qasper":
            bd = {}
            for i, r in enumerate(rows):
                bd.setdefault(r["doc_id"], []).append(i)
            orders = {}
            for q in qs:
                ids = np.array(bd[q.doc_id]); s = V[ids].astype(np.float32) @ QV[qpos[q.qid]].astype(np.float32)
                orders[q.qid] = [int(x) for x in ids[np.lexsort((ids, -s))]]
        else:
            hits = {x["qid"]: x["hits"] for x in map(json.loads, open(ROOT / "results/main" / ds.name / f"{src}.hits.jsonl"))}
            orders = {q.qid: [pos[c] for c, _ in hits[q.qid]] for q in qs}
        for alpha in [None] + ALPHAS:
            sc, up = [], []
            for q in qs:
                qv = QV[qpos[q.qid]].astype(np.float64)
                out = {}
                for T in B.BUDGETS:
                    lst = orders[q.qid] if alpha is None else adaptive(orders[q.qid], qv, nodes, alpha, T)
                    top = [(rows[nodes[x]["lo"]]["doc_id"], nspan[x]) for x in lst]
                    x = HC.budget_score(q, top, starts)
                    out.update({f"evrec_{T}": x[f"evrec_{T}"], f"evfull_{T}": x[f"evfull_{T}"], f"doc_{T}": x[f"doc_{T}"]})
                    if T == 2048:
                        r = M.score_question(q, top, starts)
                        out.update({kk: r[kk] for kk in ("ev_mrr10", "ev_f1_5", "doc_mrr10", "doc_hit5")}); out["evrec_top5"] = x["evrec_top5"]
                        out["tok5"] = sum(M.count(starts[d], M.merge(sp)) for d, sp in top[:5])
                        up.append(sum(x_ >= len(rows) for x_ in lst[:10]))
                sc.append({"split": q.split, **out})
            name = "static" if alpha is None else f"a{alpha}"
            rec = {"dataset": ds.name, "src": src, "variant": name, "alpha": alpha, "climbed_top10": float(np.mean(up)),
                   **{sp: {kk: st.mean(x[kk] for x in sc if sp == "all" or x["split"] == sp) for kk in sc[0] if kk != "split"} for sp in ("all", "tune", "eval")}}
            with open(OUT / "summary.jsonl", "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            e = rec["eval"]
            log(f"끝 {src} {name}: 근거MRR {e['ev_mrr10']:.4f} 상위5 {e['evrec_top5']:.4f} @1k {e['evrec_1024']:.4f} @2k {e['evrec_2048']:.4f} "
                f"@4k {e['evrec_4096']:.4f} F1 {e['ev_f1_5']:.4f} 상위5토큰 {e['tok5']:.0f} 올라간 결과 {rec['climbed_top10']:.2f}")


if __name__ == "__main__":
    main()
