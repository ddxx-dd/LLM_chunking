"""트리의 모든 칸을 청크 후보로(collapsed tree, RAPTOR식 - 요약 없이 원문 칸) 시험(tests 전용, 2026-11-13).

색인 시점: 문서마다 트리 = 제목 트리(절) + 절 안 Ward 이진 트리(이웃 문단끼리, tree=ward) 또는 Ward 없이 문단이 절 바로 아래(tree=head).
  모든 칸(문단·덩어리·절)을 bge-m3로 임베딩(문단 칸은 단위 캐시 벡터 재사용, 4,096토큰 넘는 칸·제목 한 줄 문단은 후보에서 뺌).
질문 시점: 칸을 질문 코사인 순으로 보며 예산 T까지 담기.
  이미 담은 칸 안쪽 → 건너뜀 / 이미 담은 칸들을 감싸는 칸 → 예산 안이면 큰 칸으로 바꿈(첫 자리), 아니면 건너뜀.
  순위 지표는 T=2,048 목록 + 겹치지 않는 다음 칸들로. qasper = 정답 논문 안, 그 외 = 코퍼스 전체 칸.

  source env.sh && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore tests/rag/collapsed_tree.py --dataset qasper
결과 tests/rag/out/collapsed/summary.jsonl
"""
import argparse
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
import hier_chunk as HC  # noqa: E402
import tree_knapsack_demo as TD  # noqa: E402
from chunking import section_struct as SS  # noqa: E402
from rag import budget as B, index as I, metrics as M  # noqa: E402
from rag.datasets import load  # noqa: E402

OUT = HERE / "out" / "collapsed"
MAXTOK = 4096


def build_flat(text, srec, units):
    """Ward 없이: 절 아래에 문단이 바로(제목 트리만)."""
    tok = [u["tok"] for u in units]; nodes = []

    def rec(sec):
        kids = []
        first = sec["kids"][0]["a"] if sec["kids"] else sec["b"]
        for i in range(sec["a"], first):
            nodes.append({"a": i, "b": i + 1, "kids": [], "kind": "문단", "M": tok[i]}); kids.append(len(nodes) - 1)
        for k in sec["kids"]:
            kids.append(rec(k))
        nodes.append({"a": sec["a"], "b": sec["b"], "kids": kids, "kind": "절", "M": sum(nodes[k]["M"] for k in kids)})
        return len(nodes) - 1
    rec(SS.build_tree(text, srec, units))
    return nodes


def select(order, nodes_of, T, extra10=True):
    """order: 칸 (doc, idx) 코사인 순. → 담은 칸 목록(예산 T까지) + 순위용 뒤 칸들."""
    items, used = [], 0
    for key in order:
        d, v = key; n = nodes_of[d][v]
        if used >= T:
            break
        inside = [it for it in items if it[0] == d and n["a"] <= nodes_of[d][it[1]]["a"] and nodes_of[d][it[1]]["b"] <= n["b"]]
        if any(it[0] == d and nodes_of[d][it[1]]["a"] <= n["a"] and n["b"] <= nodes_of[d][it[1]]["b"] for it in items):
            continue
        if inside:
            add = n["M"] - sum(nodes_of[d][it[1]]["M"] for it in inside)
            if used + add > T:
                continue
            pos = min(items.index(it) for it in inside)
            items = [it for it in items if it not in inside]; items.insert(pos, key); used += add
        else:
            items.append(key); used += n["M"]
    if extra10:
        for key in order:
            if len(items) >= 10:
                break
            d, v = key; n = nodes_of[d][v]
            if any(it[0] == d and not (n["b"] <= nodes_of[d][it[1]]["a"] or nodes_of[d][it[1]]["b"] <= n["a"]) for it in items):
                continue
            items.append(key)
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)  # noqa: E731
    from common.models import load_embedder, make_encode
    ds = load(a.dataset); docs = sorted(ds.docs)
    qs = sorted(ds.qs, key=lambda q: q.qid)
    starts = M.token_starts(ds, log=log)
    qpos, QV = I.question_vectors(ds, None)
    cache = pickle.loads((ROOT / "tests/chunking/out/wfk/cache" / f"{ds.name}_t400.pkl").read_bytes())
    off, k = {}, 0
    for d in docs:
        off[d] = k; k += len(cache["units"][d])
    Vall = cache["V"].astype(np.float32); Vall /= np.linalg.norm(Vall, axis=1, keepdims=True)
    enc = make_encode(load_embedder())
    OUT.mkdir(parents=True, exist_ok=True)
    for tree in ("head", "ward"):
        nodes_of, keys, texts, vecs = {}, [], [], []
        for d in docs:
            text, units, srec = ds.docs[d], cache["units"][d], cache["srecs"][d]
            if not units:
                nodes_of[d] = []; continue
            if tree == "ward":
                V = Vall[off[d]: off[d] + len(units)].astype(np.float64)
                nodes, _ = TD.build(text, srec, units, V)
            else:
                nodes = build_flat(text, srec, units)
            nodes_of[d] = nodes
            for v, n in enumerate(nodes):
                if n["M"] > MAXTOK:
                    continue
                if n["b"] - n["a"] == 1 and units[n["a"]]["head"]:
                    continue
                n["span"] = (units[n["a"]]["main"][0], units[n["b"] - 1]["main"][1])
                keys.append((d, v))
                if n["b"] - n["a"] == 1:
                    vecs.append((len(keys) - 1, Vall[off[d] + n["a"]])); texts.append(None)
                else:
                    texts.append(text[n["span"][0]:n["span"][1]])
        need = [i for i, t in enumerate(texts) if t is not None]
        log(f"{tree}: 칸 {len(keys):,}개(새로 임베딩 {len(need):,})")
        E = np.zeros((len(keys), Vall.shape[1]), dtype=np.float32)
        for i, v in vecs:
            E[i] = v
        if need:
            got, _ = I.embed([texts[i] for i in need], enc, log=None)
            got = np.asarray(got, dtype=np.float32); got /= np.linalg.norm(got, axis=1, keepdims=True)
            E[need] = got
        log(f"{tree}: 임베딩 끝")
        kind = [nodes_of[d][v]["kind"] for d, v in keys]
        if ds.name == "qasper":
            byd = {}
            for i, (d, v) in enumerate(keys):
                byd.setdefault(d, []).append(i)
        else:
            import faiss
            ix = faiss.IndexFlatIP(E.shape[1]); ix.add(E)
            _, TOP = ix.search(np.ascontiguousarray(QV[[qpos[q.qid] for q in qs]], dtype=np.float32), 400)
        sc, kinds = [], []
        for qi, q in enumerate(qs):
            if ds.name == "qasper":
                ids = np.array(byd[q.doc_id]); s = E[ids] @ QV[qpos[q.qid]].astype(np.float32)
                order = [keys[i] for i in ids[np.argsort(-s, kind="stable")]]
            else:
                order = [keys[i] for i in TOP[qi] if i >= 0]
            out = {}
            for T in B.BUDGETS:
                items = select(order, nodes_of, T, extra10=(T == 2048))
                top = [(d, [nodes_of[d][v]["span"]]) for d, v in items]
                x = HC.budget_score(q, top, starts)
                out.update({f"evrec_{T}": x[f"evrec_{T}"], f"evfull_{T}": x[f"evfull_{T}"], f"doc_{T}": x[f"doc_{T}"]})
                if T == 2048:
                    r = M.score_question(q, top, starts)
                    out.update({kk: r[kk] for kk in ("ev_mrr10", "ev_f1_5", "doc_mrr10")}); out["evrec_top5"] = x["evrec_top5"]
                    out["tok5"] = sum(nodes_of[d][v]["M"] for d, v in items[:5])
                    kinds += [nodes_of[d][v]["kind"] for d, v in items[:5]]
            sc.append({"split": q.split, **out})
        from collections import Counter
        rec = {"dataset": ds.name, "tree": tree, "kinds_top5": dict(Counter(kinds)),
               **{sp: {kk: st.mean(x[kk] for x in sc if sp == "all" or x["split"] == sp) for kk in sc[0] if kk != "split"} for sp in ("all", "tune", "eval")}}
        with open(OUT / "summary.jsonl", "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        e = rec["eval"]
        log(f"끝 {tree}: 근거MRR {e['ev_mrr10']:.4f} 상위5 {e['evrec_top5']:.4f} @1k {e['evrec_1024']:.4f} @2k {e['evrec_2048']:.4f} "
            f"@4k {e['evrec_4096']:.4f} F1 {e['ev_f1_5']:.4f} 상위5토큰 {e['tok5']:.0f} 칸 종류 {rec['kinds_top5']}")


if __name__ == "__main__":
    main()
