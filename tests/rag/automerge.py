"""HiChunk Auto-Merge 규칙 시험(tests 전용, 2026-11-13). 판단 규칙은 HiChunk(arXiv 2509.11552) 그대로:
검색 순위대로 예산 T까지 청크를 담다가, 같은 부모 p의 담긴 자식이 ① 2개 이상이고 ② 길이 합 ≥ len(p)/3 × (1 + 지금까지 쓴 토큰/T)
③ 자식을 부모로 바꿔도 T 안이면 → 자식들을 빼고 그 자리(첫 자식 위치)에 부모 p 전체를 넣음. 예산마다(1k/2k/4k) 따로 만든다.
부모: sec(같은 절 전체), sec800(같은 절 연속 청크 ≤ 800), topic(같은 절 안 Ward λ*×3, 문단 벡터로 계산). struct와 우리 청커에 같은 규칙.
순위 지표(근거 MRR·상위5·F1)는 예산 2,048로 만든 목록으로 잰다.

  source env.sh && PYTHONPATH=src .venv311/bin/python -W ignore tests/rag/automerge.py --dataset docx_corpus
결과 tests/rag/out/merge/automerge.jsonl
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
from chunking import tree_ward as TW  # noqa: E402
from rag import budget as B, chunks as C, index as I, metrics as M  # noqa: E402
from rag.datasets import load  # noqa: E402

OUT = HERE / "out" / "merge"


def automerge(order, n, par, plen, T):
    items, used, kids, covered = [], 0, {}, set()
    for c in order:
        if used >= T:
            break
        if c in covered:
            continue
        p = par[c]
        items.append(("c", c)); used += n[c]
        kids.setdefault(p, []).append(c)
        k = kids[p]
        if p is not None and len(k) >= 2:
            L = sum(n[x] for x in k)
            if L >= plen[p] / 3 * (1 + used / T) and used - L + plen[p] <= T:
                pos = min(i for i, it in enumerate(items) if it == ("c", k[0]))
                items = [it for it in items if not (it[0] == "c" and it[1] in k)]
                items.insert(pos, ("p", p)); used += plen[p] - L
                covered |= set(PCH[p])
                kids[p] = []
    used_set = {x for it in items for x in ([it[1]] if it[0] == "c" else PCH[it[1]])}
    return items + [("c", c) for c in order if c not in used_set and c not in covered]


PCH = None


def main():
    global PCH
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)  # noqa: E731
    ds = load(a.dataset); docs = sorted(ds.docs)
    qs = sorted(ds.qs, key=lambda q: q.qid)
    starts = M.token_starts(ds, log=log)
    hp = CH.heading_paths(ds)
    if ds.name == "qasper":
        tw = "tw_l" + json.loads((ROOT / "tests/rag/out/qasper_indoc.json").read_text())["_tune"]["best"]
    else:
        bud = json.loads((ROOT / "results/main/summary_budget.json").read_text())
        tw = next(r["name"] for r in bud if r["dataset"] == ds.name and r["name"].startswith("tw_"))
    lam = float(tw.split("_l")[1])
    cache = pickle.loads((ROOT / "tests/chunking/out/wfk/cache" / f"{ds.name}_t400.pkl").read_bytes())
    units, uV, k = [], [], 0
    for d in docs:
        nu = len(cache["units"][d]); units += [(d, u) for u in cache["units"][d]]; uV.append(cache["V"][k:k + nu]); k += nu
    uV = np.concatenate(uV).astype(np.float64); uV /= np.linalg.norm(uV, axis=1, keepdims=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for src in ("struct", tw):
        rows, V = I.load_vectors(ds, src)
        n = [r["n_tokens"] for r in rows]
        spans = [C.row_spans(r) for r in rows]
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
        schemes = {"sec": secs}
        par = []
        for s in secs:
            g, t = [], 0
            for i in s:
                if g and t + n[i] > 800:
                    par.append(g); g, t = [], 0
                g.append(i); t += n[i]
            par.append(g)
        schemes["sec800"] = par
        par = []
        for s in secs:
            if len(s) == 1:
                par.append(s); continue
            rg = TW.dp_ranges(list(cM[s]), cS[s] / cM[s][:, None], 10 ** 12, lam * 3, [False] * len(s))
            par += [s[x:y] for x, y in rg]
        schemes["topic"] = par
        if ds.name == "qasper":
            qpos, QV = I.question_vectors(ds, None)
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
        for sname, parents in [("none", None)] + list(schemes.items()):
            if parents is not None:
                pr = [None] * len(rows)
                for pi, p in enumerate(parents):
                    for i in p:
                        pr[i] = pi if len(p) > 1 else None
                PCH = parents; plen = [sum(n[i] for i in p) for p in parents]
                pspan = [[x for i in p for x in spans[i][:-1]] + [(rows[p[0]]["start"], rows[p[-1]]["end"])] for p in parents]
            sc, nmerge = [], []
            for q in qs:
                out = {}
                for T in B.BUDGETS:
                    if parents is None:
                        lst = [("c", c) for c in orders[q.qid]]
                    else:
                        lst = automerge(orders[q.qid], n, pr, plen, T)
                    top = [(rows[c]["doc_id"], spans[c]) if kd == "c" else (rows[PCH[c][0]]["doc_id"], pspan[c]) for kd, c in lst]
                    x = HC.budget_score(q, top, starts)
                    out[f"evrec_{T}"] = x[f"evrec_{T}"]; out[f"evfull_{T}"] = x[f"evfull_{T}"]; out[f"doc_{T}"] = x[f"doc_{T}"]
                    if T == 2048:
                        r = M.score_question(q, top, starts)
                        out.update({kk: r[kk] for kk in ("ev_mrr10", "ev_f1_5", "doc_mrr10")}); out["evrec_top5"] = x["evrec_top5"]
                        out["tok5"] = sum(M.count(starts[d], M.merge(sp)) for d, sp in top[:5])
                        nmerge.append(sum(kd == "p" for kd, _ in lst[:10]))
                sc.append({"split": q.split, **out})
            rec = {"dataset": ds.name, "src": src, "parent": sname, "merged_top10": float(np.mean(nmerge)),
                   "par_mean": float(np.mean([sum(n[i] for i in p) for p in parents])) if parents else None,
                   **{sp: {kk: st.mean(x[kk] for x in sc if sp == "all" or x["split"] == sp) for kk in sc[0] if kk != "split"} for sp in ("all", "tune", "eval")}}
            with open(OUT / "automerge.jsonl", "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            e = rec["eval"]
            log(f"끝 {src} {sname}: 근거MRR {e['ev_mrr10']:.4f} 상위5 {e['evrec_top5']:.4f} @1k {e['evrec_1024']:.4f} @2k {e['evrec_2048']:.4f} "
                f"@4k {e['evrec_4096']:.4f} 합친 부모 {rec['merged_top10']:.2f}")


if __name__ == "__main__":
    main()
