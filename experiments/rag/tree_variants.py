"""트리 후보 시험(tests 전용, 2026-11-14): 잎 3종 × 트리 4종, 질문 시점 올라가기는 공통(experiments/rag/climb_exp.py).

잎  A1 문단: 구조 단위(struct_units, θ 400) 그대로, 제목만 있는 단위는 다음 단위에 붙임
    A2 Ward 소형: tree_ward(λ = 데이터셋 λ*, θ 128)
    A3 Ward 현재: 본 실험 tree_ward(λ*, θ 400)
트리(절 = 마지막 제목이 같은 연속 잎, 절 경계를 넘지 않음)
    B1 평평: 잎 → 절
    B2 위치 이진: 절 안 잎을 토큰 질량 가운데에서 둘로 나누기를 반복(코사인 안 씀)
    B3 Ward 이진: 이웃 잎 중 ΔSSE 최소 쌍부터 합침(잎 질량 M = 토큰, S = M·잎 벡터)
    B4 Ward 압축: B3의 중간 칸 v 중 "부모가 크게 뛰지 않는" 칸(부모 합치기 비용 / v 합치기 비용 < r)은 없애고 아래 칸을 위 칸에 직접 붙임.
        → 합치기 비용이 갑자기 커지는 곳(주제가 바뀌는 곳) 바로 아래 칸만 남음(계층 군집의 비일관성 계수와 같은 생각, 칸 크기와 무관).
        (2026-11-14 수정 2번: ① ΔSSE < τ는 ΔSSE가 칸이 클수록 커져 τ = 0.5·1λ에서 압축이 거의 안 됨 ② 중심 거리 < τ는 반대로 큰 칸일수록 작아져
         큰 칸이 없어짐. 비율은 칸 크기별 중앙값이 1.19~1.29로 고름 — Qasper 확인)
        r = 데이터셋마다 B3 비율(부모 비용 / 자기 비용)의 25·50·75% 분위수
칸 임베딩: bge-m3, 2,048토큰 넘는 칸은 임베딩하지 않음(올라갈 수 없음). 같은 글은 한 번만(메모).
튜닝: 후보마다 개발 질문에서 δ ∈ {.01, .02, .03} × ε ∈ {.01, .02} (+ B4는 τ) 중 점수 = 평균(근거 MRR@10, @1k, @2k, @4k) 최대.
평가: 고른 값으로 평가 질문, 13개 지표 + 돌려준 칸 크기. 잎별 정적(올라가기 없음)도 함께.

  source env.sh && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore experiments/rag/tree_variants.py --dataset vectara --leaf A1
결과 experiments/rag/out/climb/variants2/<데이터셋>_<잎>.json
"""
import argparse
import bisect
import json
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src")); sys.path.insert(0, str(HERE))
import climb_exp as CE  # noqa: E402
import ctx_header as CH  # noqa: E402
from rag import chunks as C, experiment as X, index as I, metrics as M  # noqa: E402
from rag.datasets import load  # noqa: E402

OUT = CE.OUT / "variants2"
NODE_MAX = 2048
DELTAS, EPSS, TAUQ = [0.01, 0.02, 0.03], [0.01, 0.02], [25, 50, 75]
log = CE.log


def lam_of(ds):
    return float(CE.our_name(ds).split("_l")[1])


# ---------- 잎 ----------

def leaf_A1(ds, enc):
    name = "para_leaf"
    if C.paths(ds.name, name, CE.CH_ROOT)[1].exists():
        return name
    cache = pickle.loads((HERE.parent / "chunking/out/wfk/cache" / f"{ds.name}_t400.pkl").read_bytes())
    from common.models import make_token_counter
    count = make_token_counter(); rows = []
    for d in sorted(ds.docs):
        text, units = ds.docs[d], cache["units"][d]
        groups, pend = [], []
        for u in units:
            pend.append(u)
            if not u["head"]:
                groups.append(pend); pend = []
        if pend:
            if groups:
                groups[-1] += pend
            else:
                groups.append(pend)
        txt = [SSchunk(text, g) for g in groups]
        for i, (g, t, n) in enumerate(zip(groups, txt, count(txt))):
            r = {"chunk_id": f"{d}#{i}", "doc_id": d, "i": i, "start": g[0]["main"][0], "end": g[-1]["main"][1], "n_tokens": int(n), "text": t}
            if g[0]["copies"]:
                r["copies"] = [list(x) for x in g[0]["copies"]]
            rows.append(r)
    out, meta, _ = C.paths(ds.name, name, CE.CH_ROOT)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    meta.write_text(json.dumps({"dataset": ds.name, "chunker": "para_leaf(tests)", "params": {}, "corpus_hash": C.corpus_hash(ds.docs),
                                "chunks_version": C.VERSION, "name": name, "summary": C.summary(rows),
                                "created": datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False, indent=1), encoding="utf-8")
    return name


def SSchunk(text, g):
    return "\n".join([text[a:b] for a, b in g[0]["copies"]] + [text[g[0]["main"][0]:g[-1]["main"][1]]])


def leaf_A2(ds, enc):
    from common.models import make_token_counter
    return C.build(ds, "tree_ward", {"lam": lam_of(ds), "theta": 128}, encode=enc, count=make_token_counter(), root=CE.CH_ROOT, log_every=0)


def leaves(ds, which, enc):
    """→ (청크 이름, chunks_root, index_root), 필요하면 만들고 임베딩·색인."""
    if which == "A3":
        return CE.our_name(ds), C.CHUNKS_DIR, I.INDEX_DIR
    name = leaf_A1(ds, enc) if which == "A1" else leaf_A2(ds, enc)
    if not I.paths(ds.name, name, CE.IX_ROOT)[1].exists():
        X.run_config(ds, {"name": name, "corpus_hash": C.corpus_hash(ds.docs), "target": 0, "chunker": which}, enc,
                     M.token_starts(ds, log=lambda s: None), chunks_root=CE.CH_ROOT, index_root=CE.IX_ROOT, results_root=CE.RS_ROOT, log=lambda s: None)
    return name, CE.CH_ROOT, CE.IX_ROOT


# ---------- 트리 ----------

def sections(rows, hp):
    secs, cur, ck = [], [], None
    for i, r in enumerate(rows):
        hs = hp.get(r["doc_id"], ([], []))[0]
        key = (r["doc_id"], bisect.bisect_right(hs, r["start"]) - 1)
        if cur and key != ck:
            secs.append(cur); cur = []
        cur.append(i); ck = key
    secs.append(cur)
    return secs


def new_node(nodes, kids, cost=0.0):
    nodes.append({"lo": nodes[kids[0]]["lo"], "hi": nodes[kids[-1]]["hi"], "parent": None, "tok": sum(nodes[k]["tok"] for k in kids), "cost": cost})
    for k in kids:
        nodes[k]["parent"] = len(nodes) - 1
    return len(nodes) - 1


def tree_flat(rows, V, secs):
    nodes = [{"lo": i, "hi": i, "parent": None, "tok": r["n_tokens"], "cost": 0.0} for i, r in enumerate(rows)]
    for s in secs:
        if len(s) > 1:
            new_node(nodes, s)
    return nodes


def tree_pos(rows, V, secs):
    nodes = [{"lo": i, "hi": i, "parent": None, "tok": r["n_tokens"], "cost": 0.0} for i, r in enumerate(rows)]

    def split(ids):
        if len(ids) == 1:
            return ids[0]
        tot = sum(nodes[i]["tok"] for i in ids); acc, k = 0, 1
        for j, i in enumerate(ids[:-1]):
            acc += nodes[i]["tok"]
            if acc >= tot / 2:
                k = j + 1; break
        else:
            k = len(ids) - 1
        return new_node(nodes, [split(ids[:k]), split(ids[k:])])
    for s in secs:
        if len(s) > 1:
            split(list(s))
    return nodes


def tree_ward(rows, V, secs):
    nodes = [{"lo": i, "hi": i, "parent": None, "tok": r["n_tokens"], "cost": 0.0} for i, r in enumerate(rows)]
    Mv = [float(max(r["n_tokens"], 1)) for r in rows]; Sv = [Mv[i] * V[i].astype(np.float64) for i in range(len(rows))]
    sse = lambda m, s: m - float(s @ s) / m  # noqa: E731
    for s in secs:
        top = list(s)
        while len(top) > 1:
            best, bk = None, 0
            for k in range(len(top) - 1):
                x, y = top[k], top[k + 1]
                dd = sse(Mv[x] + Mv[y], Sv[x] + Sv[y]) - sse(Mv[x], Sv[x]) - sse(Mv[y], Sv[y])
                if best is None or dd < best:
                    best, bk = dd, k
            x, y = top[bk], top[bk + 1]
            v = new_node(nodes, [x, y], cost=best)
            nodes[v]["dist"] = best * (Mv[x] + Mv[y]) / (Mv[x] * Mv[y])
            Mv.append(Mv[x] + Mv[y]); Sv.append(Sv[x] + Sv[y])
            top[bk:bk + 2] = [v]
    return nodes


def compress(nodes, n, tau):
    """B3 → B4: 중간 칸 v에서 부모 합치기 비용 / v 합치기 비용 < r이면 없앰(부모가 크게 뛰지 않음 = 같은 주제 안 단계). 절(맨 위)은 남김."""
    keep = [True] * len(nodes)
    for v in range(n, len(nodes)):
        p = nodes[v]["parent"]
        if p is not None and nodes[p]["cost"] / max(nodes[v]["cost"], 1e-9) < tau:
            keep[v] = False
    new_id, out = {}, []
    for v in range(len(nodes)):
        if keep[v]:
            new_id[v] = len(out); out.append(dict(nodes[v]))
    for v in range(len(nodes)):
        if keep[v]:
            p = nodes[v]["parent"]
            while p is not None and not keep[p]:
                p = nodes[p]["parent"]
            out[new_id[v]]["parent"] = new_id[p] if p is not None else None
    return out


class NodeEmbed:
    """칸 글 임베딩(같은 칸 = 같은 (문서, 처음 잎, 마지막 잎)이면 한 번만)."""

    def __init__(self, ds, rows, enc):
        self.ds, self.rows, self.enc, self.memo = ds, rows, enc, {}

    def key(self, nd):
        return (nd["lo"], nd["hi"])

    def tree(self, name, nodes, n):
        need = [self.key(nodes[v]) for v in range(n, len(nodes)) if nodes[v]["tok"] <= NODE_MAX and self.key(nodes[v]) not in self.memo]
        need = list(dict.fromkeys(need))
        if need:
            texts = [self.ds.docs[self.rows[a]["doc_id"]][self.rows[a]["start"]:self.rows[b]["end"]] for a, b in need]
            log(f"  칸 임베딩 {len(texts):,}개")
            E, _ = I.embed(texts, self.enc, log=log)
            E = np.asarray(E, dtype=np.float32); E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
            for k, e in zip(need, E):
                self.memo[k] = e
        inner = [v for v in range(n, len(nodes)) if nodes[v]["tok"] <= NODE_MAX]
        Ein = np.stack([self.memo[self.key(nodes[v])] for v in inner]) if inner else np.zeros((0, 1024), np.float32)
        return {"name": name, "nodes": nodes, "inner": inner, "E_inner": Ein}


# ---------- 실행 ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--leaf", required=True, choices=["A1", "A2", "A3"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{a.dataset}_{a.leaf}.json"
    if p.exists():
        log(f"{p.name} 있음, 건너뜀"); return
    from common.models import load_embedder, make_encode
    ds = load(a.dataset)
    enc = C.memo_encode(make_encode(load_embedder()))
    name, cr, ir = leaves(ds, a.leaf, enc)
    rows, V = I.load_vectors(ds, name, cr, ir)
    log(f"{ds.name}/{a.leaf}: 잎 {name} {len(rows):,}개, 평균 {np.mean([r['n_tokens'] for r in rows]):.0f}토큰")
    secs = sections(rows, CH.heading_paths(ds))
    qs, qpos, QV, starts = CE.setup(ds)
    dev = [q for q in qs if q.split == "tune"]
    ne = NodeEmbed(ds, rows, enc); lam = lam_of(ds); n = len(rows)
    t0 = time.time()
    b3 = tree_ward(rows, V, secs)
    trees = {"B1": tree_flat(rows, V, secs), "B2": tree_pos(rows, V, secs), "B3": b3}
    dists = np.array([b3[b3[v]["parent"]]["cost"] / max(b3[v]["cost"], 1e-9) for v in range(n, len(b3)) if b3[v]["parent"] is not None])
    res_tau = {}
    for q in TAUQ:
        tau = float(np.percentile(dists, q)); res_tau[q] = tau
        trees[f"B4_q{q}"] = compress(b3, n, tau)
    log(f"트리 만듦 ({time.time() - t0:.0f}s): " + ", ".join(f"{k} 위 칸 {len(v) - n:,}" for k, v in trees.items()))
    built = {k: ne.tree(name, v, n) for k, v in trees.items()}
    res = {"dataset": ds.name, "leaf": a.leaf, "tau_quantiles": res_tau, "leaf_name": name, "leaf_mean": float(np.mean([r["n_tokens"] for r in rows])), "cands": {}}
    m0 = CE.Method(ds, name, cr, ir, built["B1"]); orders = m0.orders(ds, qs, qpos, QV)
    st_sc = CE.score_method(m0, qs, orders, QV, qpos, starts, None, None)
    res["static"] = {"dev_score": CE.tune_score(CE.mean_by(st_sc, "tune")), "eval": CE.mean_by(st_sc, "eval")}
    log(f"정적: 개발 {100 * res['static']['dev_score']:.2f}")
    for cand in ("B1", "B2", "B3", "B4"):
        keys = [k for k in built if k.split("_")[0] == cand]
        grid = []
        for k in keys:
            m = CE.Method(ds, name, cr, ir, built[k])
            for dl in DELTAS:
                for ep in EPSS:
                    dv = CE.mean_by(CE.score_method(m, dev, orders, QV, qpos, starts, dl, ep), None)
                    grid.append({"tree": k, "delta": dl, "eps": ep, "score": CE.tune_score(dv)})
        best = max(grid, key=lambda g: g["score"])
        m = CE.Method(ds, name, cr, ir, built[best["tree"]])
        sc = CE.score_method(m, qs, orders, QV, qpos, starts, best["delta"], best["eps"])
        res["cands"][cand] = {"best": best, "grid": grid, "eval": CE.mean_by(sc, "eval"), "per_q": {x["qid"]: {k: x[k] for k in ("ev_mrr10", "evrec_2048")} for x in sc if x["split"] == "eval"}}
        e = res["cands"][cand]["eval"]
        log(f"{a.leaf}-{cand}: 고른 {best['tree']} δ={best['delta']} ε={best['eps']} 개발 {100 * best['score']:.2f} | 평가 근거MRR {100 * e['ev_mrr10']:.1f} "
            f"@2k {100 * e['evrec_2048']:.1f} F1 {100 * e['ev_f1_5']:.1f} 칸평균 {e['ret_mean']:.0f}")
    p.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    log(f"저장 {p.name}")


if __name__ == "__main__":
    main()
