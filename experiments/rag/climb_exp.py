"""질문 시점 구조-코사인 청커(올라가기) 전체 실험(tests 전용, 2026-11-13). 단계마다 결과 파일이 있으면 건너뛰어 이어 돌릴 수 있다.

알고리즘(5번 = 제안, 6번 = 잎만 struct로 바꾼 분리 실험)
  색인: 잎 = 청크(5번: 우리 tree_ward 청크, 6번: 크기 맞춘 struct 청크). 같은 절(마지막 제목이 같은) 안의 연속 잎을 Ward로 둘씩 합친
        이진 트리(잎 질량 M = 토큰 수, S = M·청크 벡터, ΔSSE 최소 쌍부터), 맨 위 = 그 절. 덩어리·절 칸 글을 bge-m3로 임베딩(4,096토큰 넘는 칸은 안 씀).
  질문: 잎을 코사인 순으로 보며 예산 B까지. 잎에서 부모 P로 올라감 ⇔
        cos(P) ≥ cos(처음 잎) − δ  그리고  cos(P) ≥ cos(P 밖 다음 순위 잎) + ε  그리고 예산 안. 이미 담은 칸 안쪽 잎은 건너뜀,
        새 칸이 담은 칸들을 감싸면 그것들을 빼고 그 자리에. δ = None이면 올라가지 않음(정적).
튜닝: 데이터셋마다 개발 질문(tune)에서 δ ∈ {0, .01, .02, .03} × ε ∈ {0, .01, .02} 중 점수 = 평균(근거 MRR@10, 예산 재현율 @1k·@2k·@4k) 최대.
크기 맞추기: 5번(튜닝값)이 돌려준 칸의 평균 크기(질문마다 2,048 목록 상위 10개 칸의 평균 토큰, 전체 질문 평균) = S.
  fixed·recursive(bge-m3 토큰 단위)·struct(max_tokens)·semantic(백분위)을 코퍼스 평균 청크 크기 ≈ S로 다시 청킹(이분 탐색, ±2%).
평가: 평가 질문(eval), 13개 지표 + 돌려준 칸 평균 크기·상위5 토큰. 모든 방법을 같은 채점 코드로(정적 청커 = 올라가기 없음).
  docx·vectara = 코퍼스 전체(잎 상위 200), qasper = 정답 논문 안. 5번 − struct 차이는 질문 단위 부트스트랩 95% 구간(2,000회).

  단계: tree / tune / match / eval  (scripts: experiments/rag/climb_run.sh)
  source env.sh && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore experiments/rag/climb_exp.py tree --dataset docx_corpus --leaves ours
결과: experiments/rag/out/climb/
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
from rag import budget as B, chunks as C, experiment as X, index as I, metrics as M  # noqa: E402
from rag import tune as T  # noqa: E402
from rag.datasets import load  # noqa: E402

OUT = HERE / "out" / "climb"
CH_ROOT, IX_ROOT, RS_ROOT = OUT / "chunks", OUT / "index", OUT / "results"
DELTAS, EPSS = [0.0, 0.01, 0.02, 0.03], [0.0, 0.01, 0.02]
MAXTOK, TOPL = 4096, 200
K13 = ["evrec_top5", "evrec_1024", "evrec_2048", "evrec_4096", "evfull_1024", "evfull_2048", "evfull_4096", "doc_1024", "doc_2048",
       "ev_mrr10", "doc_mrr10", "doc_hit5", "ev_f1_5"]
log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)  # noqa: E731


def our_name(ds):
    if ds.name == "qasper":
        return "tw_l" + json.loads((HERE / "out" / "qasper_indoc.json").read_text())["_tune"]["best"]
    bud = json.loads((ROOT / "results/main/summary_budget.json").read_text())
    return next(r["name"] for r in bud if r["dataset"] == ds.name and r["name"].startswith("tw_"))


def leaf_source(ds, leaves):
    """→ (청크 이름, chunks_root, index_root)."""
    if leaves == "ours":
        return our_name(ds), C.CHUNKS_DIR, I.INDEX_DIR
    if leaves == "struct_small":                     # 2×2 분리 실험: struct 잎을 우리 잎 평균 크기에 맞춤
        return json.loads((OUT / f"match_small_{ds.name}.json").read_text())["name"], CH_ROOT, IX_ROOT
    m = json.loads((OUT / f"match_{ds.name}.json").read_text())
    return m["struct"]["name"], CH_ROOT, IX_ROOT


# ---------- 트리 ----------

def build_tree(rows, V, hp):
    n = len(rows)
    nodes = [{"lo": i, "hi": i, "parent": None, "tok": rows[i]["n_tokens"]} for i in range(n)]
    Mv = [float(max(r["n_tokens"], 1)) for r in rows]
    Sv = [Mv[i] * V[i].astype(np.float64) for i in range(n)]
    secs, cur, ck = [], [], None
    for i, r in enumerate(rows):
        hs = hp.get(r["doc_id"], ([], []))[0]
        key = (r["doc_id"], bisect.bisect_right(hs, r["start"]) - 1)
        if cur and key != ck:
            secs.append(cur); cur = []
        cur.append(i); ck = key
    secs.append(cur)
    sse = lambda m, s: m - float(s @ s) / m  # noqa: E731
    for s in secs:
        top = list(s)
        while len(top) > 1:
            best, bk = None, 0
            for k in range(len(top) - 1):
                x, y = top[k], top[k + 1]
                d = sse(Mv[x] + Mv[y], Sv[x] + Sv[y]) - sse(Mv[x], Sv[x]) - sse(Mv[y], Sv[y])
                if best is None or d < best:
                    best, bk = d, k
            x, y = top[bk], top[bk + 1]
            nodes.append({"lo": nodes[x]["lo"], "hi": nodes[y]["hi"], "parent": None, "tok": nodes[x]["tok"] + nodes[y]["tok"],
                          "kind": "절" if len(top) == 2 else "덩어리"})
            Mv.append(Mv[x] + Mv[y]); Sv.append(Sv[x] + Sv[y])
            nodes[x]["parent"] = nodes[y]["parent"] = len(nodes) - 1
            top[bk:bk + 2] = [len(nodes) - 1]
    return nodes


def cmd_tree(ds, leaves):
    p = OUT / "trees" / f"{ds.name}_{leaves}.pkl"
    if p.exists():
        log(f"트리 있음 {p.name}, 건너뜀"); return
    from common.models import load_embedder, make_encode
    name, cr, ir = leaf_source(ds, leaves)
    rows, V = I.load_vectors(ds, name, cr, ir)
    nodes = build_tree(rows, V, CH.heading_paths(ds))
    n = len(rows)
    inner = [v for v in range(n, len(nodes)) if nodes[v]["tok"] <= MAXTOK]
    log(f"{ds.name}/{leaves}({name}): 잎 {n:,}, 위 칸 {len(nodes) - n:,}(임베딩 {len(inner):,})")
    texts = [ds.docs[rows[nodes[v]["lo"]]["doc_id"]][rows[nodes[v]["lo"]]["start"]:rows[nodes[v]["hi"]]["end"]] for v in inner]
    enc = make_encode(load_embedder())
    Ein, _ = I.embed(texts, enc, log=log) if texts else (np.zeros((0, V.shape[1])), 0)
    Ein = np.asarray(Ein, dtype=np.float32)
    Ein /= np.maximum(np.linalg.norm(Ein, axis=1, keepdims=True), 1e-12)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(pickle.dumps({"name": name, "nodes": nodes, "inner": inner, "E_inner": Ein, "corpus_hash": C.corpus_hash(ds.docs)}))
    log(f"트리 저장 {p.name}")


# ---------- 채점 ----------

class Method:
    """잎(청크) + 선택적 트리. δ = None이면 정적."""

    def __init__(self, ds, name, cr, ir, tree=None):
        self.rows, V = I.load_vectors(ds, name, cr, ir)
        self.V = np.ascontiguousarray(V, dtype=np.float32)
        self.name = name
        n = len(self.rows)
        if tree is None:
            self.nodes = [{"lo": i, "hi": i, "parent": None, "tok": r["n_tokens"]} for i, r in enumerate(self.rows)]
            self.E = self.V
        else:
            assert tree["name"] == name
            self.nodes = tree["nodes"]
            self.E = np.zeros((len(self.nodes), self.V.shape[1]), dtype=np.float32)
            self.E[:n] = self.V
            self.ok = np.zeros(len(self.nodes), dtype=bool); self.ok[:n] = True
            if tree["inner"]:
                self.E[tree["inner"]] = tree["E_inner"]; self.ok[tree["inner"]] = True
        self.n = n
        self.spans = {}

    def span(self, v):
        if v not in self.spans:
            nd = self.nodes[v]
            if v < self.n:
                self.spans[v] = C.row_spans(self.rows[v])
            else:
                sp = []
                for i in range(nd["lo"], nd["hi"] + 1):
                    sp += C.row_spans(self.rows[i])
                self.spans[v] = M.merge(sp)
        return self.spans[v]

    def orders(self, ds, qs, qpos, QV):
        out = {}
        if ds.name == "qasper":
            bd = {}
            for i, r in enumerate(self.rows):
                bd.setdefault(r["doc_id"], []).append(i)
            for q in qs:
                ids = np.array(bd[q.doc_id]); s = self.V[ids] @ QV[qpos[q.qid]].astype(np.float32)
                out[q.qid] = [int(x) for x in ids[np.lexsort((ids, -s))][:TOPL]]
        else:
            import faiss
            ix = faiss.IndexFlatIP(self.V.shape[1]); ix.add(self.V)
            _, TOP = ix.search(np.ascontiguousarray(QV[[qpos[q.qid] for q in qs]], dtype=np.float32), TOPL)
            for q, t in zip(qs, TOP):
                out[q.qid] = [int(x) for x in t if x >= 0]
        return out


def climb(m, order, qv, delta, eps, Bud):
    nodes = m.nodes; cos = {}
    c = lambda v: cos.setdefault(v, float(m.E[v] @ qv) if (v < m.n or m.ok[v]) else -9.0)  # noqa: E731
    items, used, covered = [], 0, set()
    for li, leaf in enumerate(order):
        if used >= Bud:
            break
        if leaf in covered:
            continue
        cur = leaf
        if delta is not None:
            while nodes[cur]["parent"] is not None:
                P = nodes[cur]["parent"]; NP = nodes[P]
                inside = sum(nodes[it]["tok"] for it in items if NP["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= NP["hi"])
                if c(P) < c(leaf) - delta or used + NP["tok"] - inside > Bud:
                    break
                nxt = next((x for x in order[li + 1:] if x not in covered and not (NP["lo"] <= x <= NP["hi"])), None)
                if nxt is not None and c(P) < c(nxt) + eps:
                    break
                cur = P
        N = nodes[cur]
        ins = [it for it in items if N["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= N["hi"]]
        if ins:
            pos = min(items.index(it) for it in ins); items = [it for it in items if it not in ins]; items.insert(pos, cur)
            used += N["tok"] - sum(nodes[it]["tok"] for it in ins)
        else:
            items.append(cur); used += N["tok"]
        covered |= set(range(N["lo"], N["hi"] + 1))
    return items, covered


def score_method(m, qs, orders, QV, qpos, starts, delta, eps):
    """→ 질문별 점수 목록."""
    out = []
    for q in qs:
        qv = QV[qpos[q.qid]].astype(np.float32); order = orders[q.qid]
        r = {"qid": q.qid, "split": q.split}
        for Tb in B.BUDGETS:
            items, covered = climb(m, order, qv, delta, eps, Tb)
            if Tb == 2048:
                items = items + [x for x in order if x not in covered][: max(0, 10 - len(items))]
            top = [(m.rows[m.nodes[v]["lo"]]["doc_id"], m.span(v)) for v in items]
            x = HC.budget_score(q, top, starts)
            r.update({f"evrec_{Tb}": x[f"evrec_{Tb}"], f"evfull_{Tb}": x[f"evfull_{Tb}"], f"doc_{Tb}": x[f"doc_{Tb}"]})
            if Tb == 2048:
                y = M.score_question(q, top, starts)
                r.update({k: y[k] for k in ("ev_mrr10", "doc_mrr10", "doc_hit5", "ev_f1_5")}); r["evrec_top5"] = x["evrec_top5"]
                r["ret_mean"] = float(np.mean([m.nodes[v]["tok"] for v in items[:10]])) if items else 0.0
                r["tok5"] = sum(m.nodes[v]["tok"] for v in items[:5])
                r["climbed"] = sum(v >= m.n for v in items[:10])
        out.append(r)
    return out


def mean_by(sc, split):
    xs = [x for x in sc if split is None or x["split"] == split]
    return {k: float(np.mean([x[k] for x in xs])) for k in xs[0] if k not in ("qid", "split")}


def tune_score(d):
    return float(np.mean([d["ev_mrr10"], d["evrec_1024"], d["evrec_2048"], d["evrec_4096"]]))


def setup(ds):
    qs = sorted(ds.qs, key=lambda q: q.qid)
    qpos, QV = I.question_vectors(ds, None)
    return qs, qpos, QV, M.token_starts(ds, log=lambda s: None)


def cmd_tune(ds, leaves):
    p = OUT / f"tune_{ds.name}_{leaves}.json"
    if p.exists():
        log(f"튜닝 있음 {p.name}, 건너뜀"); return
    tree = pickle.loads((OUT / "trees" / f"{ds.name}_{leaves}.pkl").read_bytes())
    name, cr, ir = leaf_source(ds, leaves)
    m = Method(ds, name, cr, ir, tree)
    qs, qpos, QV, starts = setup(ds)
    orders = m.orders(ds, qs, qpos, QV)
    dev = [q for q in qs if q.split == "tune"]
    grid = []
    for dl in DELTAS:
        for ep in EPSS:
            sc = score_method(m, dev, orders, QV, qpos, starts, dl, ep)
            d = mean_by(sc, None)
            grid.append({"delta": dl, "eps": ep, "score": tune_score(d), "dev": d})
            log(f"{ds.name}/{leaves} δ={dl} ε={ep}: 점수 {grid[-1]['score']:.4f} 근거MRR {d['ev_mrr10']:.4f} @1k {d['evrec_1024']:.4f} "
                f"@2k {d['evrec_2048']:.4f} @4k {d['evrec_4096']:.4f} 칸평균 {d['ret_mean']:.0f} 올라감 {d['climbed']:.2f}")
    sd = mean_by(score_method(m, dev, orders, QV, qpos, starts, None, None), None)
    best = max(grid, key=lambda g: (g["score"], g["dev"]["ev_mrr10"]))
    allsc = score_method(m, qs, orders, QV, qpos, starts, best["delta"], best["eps"])
    size = float(np.mean([x["ret_mean"] for x in allsc]))
    p.write_text(json.dumps({"dataset": ds.name, "leaves": leaves, "leaf_name": name, "grid": grid, "static_dev": sd, "static_score": tune_score(sd),
                             "best": {"delta": best["delta"], "eps": best["eps"], "score": best["score"]}, "ret_mean_all": size},
                            ensure_ascii=False, indent=1))
    log(f"{ds.name}/{leaves}: 고른 δ={best['delta']} ε={best['eps']} 점수 {best['score']:.4f}(정적 {tune_score(sd):.4f}), 돌려준 칸 평균 {size:.1f}")


# ---------- 크기 맞추기 ----------

class TokMeter(T.Meter):
    def params(self, v):
        if self.chunker in ("fixed", "recursive"):
            return {"chunk_size": int(v), "unit": "token"}
        if self.chunker == "struct":
            return {"max_tokens": int(v)}
        return {"percentile": float(v)}


def cmd_match(ds):
    p = OUT / f"match_{ds.name}.json"
    done = json.loads(p.read_text()) if p.exists() else {}
    from common.models import load_embedder, make_encode, make_token_counter
    target = round(json.loads((OUT / f"tune_{ds.name}_ours.json").read_text())["ret_mean_all"])
    enc = C.memo_encode(make_encode(load_embedder())); count = make_token_counter()
    starts = M.token_starts(ds, log=lambda s: None)
    sem = None
    for chunker in ("fixed", "recursive", "struct", "semantic"):
        if chunker in done and done[chunker].get("indexed"):
            log(f"{ds.name}/{chunker} 이미 맞춤, 건너뜀"); continue
        if chunker == "semantic" and sem is None:
            sem = T.SemanticCache(ds.docs, ds.lang, enc)
        meter = TokMeter(ds, chunker, enc, count, sem); meter.target = target
        lo, hi, integer, lo_min, hi_max = {"fixed": (int(target * 0.8), int(target * 1.3), True, 16, 20000),
                                           "recursive": (int(target * 0.9), int(target * 2.5), True, 16, 40000),
                                           "struct": (int(target * 0.9), int(target * 3.0), True, 16, 40000),
                                           "semantic": (30.0, 99.0, False, 0.0, 100.0)}[chunker]
        v, mval, tries = T.search(meter.mean, lo, hi, target, integer, lo_min, hi_max, lambda s: log(f"  {chunker} {s}"))
        params = meter.params(v)
        name = C.build(ds, chunker, params, encode=enc, count=count, root=CH_ROOT, log_every=0)
        rows = C.load_chunks(ds, name, root=CH_ROOT)
        mean = float(np.mean([r["n_tokens"] for r in rows]))
        X.run_config(ds, {"name": name, "corpus_hash": C.corpus_hash(ds.docs), "target": target, "chunker": chunker}, enc, starts,
                     chunks_root=CH_ROOT, index_root=IX_ROOT, results_root=RS_ROOT, log=lambda s: None)
        done[chunker] = {"name": name, "params": params, "mean": mean, "target": target, "error": (mean - target) / target, "indexed": True}
        p.write_text(json.dumps(done, ensure_ascii=False, indent=1))
        log(f"{ds.name}/{chunker}: {name} 평균 {mean:.1f}(목표 {target}, {done[chunker]['error']:+.1%})")


def cmd_match_small(ds):
    """struct max_tokens를 우리 잎(tree_ward 청크) 코퍼스 평균 크기에 맞춤 → 청킹·임베딩·검색."""
    p = OUT / f"match_small_{ds.name}.json"
    if p.exists():
        log(f"{p.name} 있음, 건너뜀"); return
    from common.models import load_embedder, make_encode, make_token_counter
    target = round(float(np.mean([r["n_tokens"] for r in C.load_chunks(ds, our_name(ds))])))
    enc = C.memo_encode(make_encode(load_embedder())); count = make_token_counter()
    meter = TokMeter(ds, "struct", enc, count); meter.target = target
    v, _, _ = T.search(meter.mean, int(target * 0.9), int(target * 3.0), target, True, 16, 40000, lambda s: log(f"  struct {s}"))
    params = meter.params(v)
    name = C.build(ds, "struct", params, encode=enc, count=count, root=CH_ROOT, log_every=0)
    mean = float(np.mean([r["n_tokens"] for r in C.load_chunks(ds, name, root=CH_ROOT)]))
    X.run_config(ds, {"name": name, "corpus_hash": C.corpus_hash(ds.docs), "target": target, "chunker": "struct"}, enc,
                 M.token_starts(ds, log=lambda s: None), chunks_root=CH_ROOT, index_root=IX_ROOT, results_root=RS_ROOT, log=lambda s: None)
    p.write_text(json.dumps({"name": name, "params": params, "mean": mean, "target": target}, ensure_ascii=False, indent=1))
    log(f"{ds.name}/struct_small: {name} 평균 {mean:.1f}(목표 {target})")


def cmd_factorial(ds):
    """2×2: 잎(struct 같은 크기 / Ward) × 올라가기(없음 / 있음). 효과와 상호작용, 질문 단위 부트스트랩 95% 구간."""
    p = OUT / f"factorial_{ds.name}.json"
    if p.exists():
        log(f"{p.name} 있음, 건너뜀"); return
    qs, qpos, QV, starts = setup(ds)
    cells = {}
    for leaves in ("struct_small", "ours"):
        t = json.loads((OUT / f"tune_{ds.name}_{leaves}.json").read_text())
        tree = pickle.loads((OUT / "trees" / f"{ds.name}_{leaves}.pkl").read_bytes())
        name, cr, ir = leaf_source(ds, leaves)
        m = Method(ds, name, cr, ir, tree)
        orders = m.orders(ds, qs, qpos, QV)
        for climb_on in (False, True):
            dl, ep = (t["best"]["delta"], t["best"]["eps"]) if climb_on else (None, None)
            sc = score_method(m, qs, orders, QV, qpos, starts, dl, ep)
            cells[(leaves, climb_on)] = {x["qid"]: x for x in sc if x["split"] == "eval"}
            log(f"{ds.name} {leaves} 올라가기={climb_on}: " + " ".join(f"{k} {100 * np.mean([x[k] for x in cells[(leaves, climb_on)].values()]):.1f}"
                                                                      for k in ("evrec_2048", "ev_mrr10")))
    ids = sorted(cells[("ours", True)]); rng = np.random.default_rng(0); idx = rng.integers(0, len(ids), size=(2000, len(ids)))
    out = {"cells": {}, "effects": {}, "leaf_mean": {}}
    for lv in ("struct_small", "ours"):
        name, cr, ir = leaf_source(ds, lv)
        out["leaf_mean"][lv] = float(np.mean([r["n_tokens"] for r in C.load_chunks(ds, name, root=cr)]))
    for k in K13 + ["ret_mean"]:
        a = {c: np.array([cells[c][i][k] for i in ids]) for c in cells}
        S0, S1, W0, W1 = a[("struct_small", False)], a[("struct_small", True)], a[("ours", False)], a[("ours", True)]
        out["cells"][k] = {"struct": S0.mean(), "struct+climb": S1.mean(), "ward": W0.mean(), "ward+climb": W1.mean()}
        eff = {"ward": (W0 + W1 - S0 - S1) / 2, "climb": (S1 + W1 - S0 - W0) / 2, "interaction": (W1 - W0) - (S1 - S0), "full_vs_struct": W1 - S0}
        out["effects"][k] = {n: {"diff": float(v.mean()), "lo": float(np.percentile(v[idx].mean(1), 2.5)), "hi": float(np.percentile(v[idx].mean(1), 97.5))}
                             for n, v in eff.items()}
    out["cells"] = {k: {c: float(v) for c, v in d.items()} for k, d in out["cells"].items()}
    out["n_eval"] = len(ids)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    log(f"저장 {p.name}")


# ---------- 평가 ----------

def cmd_eval(ds):
    p = OUT / f"eval_{ds.name}.json"
    if p.exists():
        log(f"평가 있음 {p.name}, 건너뜀"); return
    qs, qpos, QV, starts = setup(ds)
    match = json.loads((OUT / f"match_{ds.name}.json").read_text())
    tune5 = json.loads((OUT / f"tune_{ds.name}_ours.json").read_text())
    tune6 = json.loads((OUT / f"tune_{ds.name}_struct.json").read_text())
    tr5 = pickle.loads((OUT / "trees" / f"{ds.name}_ours.pkl").read_bytes())
    tr6 = pickle.loads((OUT / "trees" / f"{ds.name}_struct.pkl").read_bytes())
    plan = [("fixed", match["fixed"]["name"], CH_ROOT, IX_ROOT, None, None, None),
            ("recursive", match["recursive"]["name"], CH_ROOT, IX_ROOT, None, None, None),
            ("semantic", match["semantic"]["name"], CH_ROOT, IX_ROOT, None, None, None),
            ("struct", match["struct"]["name"], CH_ROOT, IX_ROOT, None, None, None),
            ("우리 정적", tune5["leaf_name"], C.CHUNKS_DIR, I.INDEX_DIR, tr5, None, None),
            ("5 우리 질문시점", tune5["leaf_name"], C.CHUNKS_DIR, I.INDEX_DIR, tr5, tune5["best"]["delta"], tune5["best"]["eps"]),
            ("6 struct잎 질문시점", tune6["leaf_name"], CH_ROOT, IX_ROOT, tr6, tune6["best"]["delta"], tune6["best"]["eps"])]
    res, per = {}, {}
    for lab, name, cr, ir, tree, dl, ep in plan:
        m = Method(ds, name, cr, ir, tree)
        orders = m.orders(ds, qs, qpos, QV)
        sc = score_method(m, qs, orders, QV, qpos, starts, dl, ep)
        per[lab] = {x["qid"]: x for x in sc if x["split"] == "eval"}
        res[lab] = {"name": name, "delta": dl, "eps": ep, "chunk_mean": float(np.mean([r["n_tokens"] for r in m.rows])),
                    "eval": mean_by(sc, "eval"), "all": mean_by(sc, None)}
        e = res[lab]["eval"]
        log(f"{ds.name} {lab}: 근거MRR {e['ev_mrr10']:.4f} 상위5 {e['evrec_top5']:.4f} @1k {e['evrec_1024']:.4f} @2k {e['evrec_2048']:.4f} "
            f"@4k {e['evrec_4096']:.4f} 칸평균 {e['ret_mean']:.0f}")
    rng = np.random.default_rng(0)
    ids = sorted(per["struct"]); idx = rng.integers(0, len(ids), size=(2000, len(ids)))
    boot = {}
    for k in K13:
        dlt = np.array([per["5 우리 질문시점"][i][k] - per["struct"][i][k] for i in ids])
        bs = dlt[idx].mean(1)
        boot[k] = {"diff": float(dlt.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5))}
    p.write_text(json.dumps({"dataset": ds.name, "results": res, "boot_5_minus_struct": boot, "n_eval": len(ids)}, ensure_ascii=False, indent=1))
    log(f"평가 저장 {p.name}")


def cmd_report():
    lines = ["# 질문 시점 구조-코사인 청커 전체 실험(평가 질문, 지표 ×100)\n"]
    K = [("evrec_top5", "상위5"), ("evrec_1024", "@1k"), ("evrec_2048", "@2k"), ("evrec_4096", "@4k"), ("evfull_1024", "포함@1k"),
         ("evfull_2048", "포함@2k"), ("evfull_4096", "포함@4k"), ("doc_1024", "문서@1k"), ("doc_2048", "문서@2k"), ("ev_mrr10", "근거MRR"),
         ("doc_mrr10", "문서MRR"), ("doc_hit5", "문서Hit5"), ("ev_f1_5", "F1@5")]
    for dn in ("docx_corpus", "vectara", "qasper"):
        p = OUT / f"eval_{dn}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        t5 = json.loads((OUT / f"tune_{dn}_ours.json").read_text()); t6 = json.loads((OUT / f"tune_{dn}_struct.json").read_text())
        lines.append(f"\n## {dn} (평가 질문 {r['n_eval']}개) — 5번 δ={t5['best']['delta']} ε={t5['best']['eps']}, 6번 δ={t6['best']['delta']} ε={t6['best']['eps']}, "
                     f"맞춘 크기 {round(t5['ret_mean_all'])}\n")
        lines.append("| 청커 | 청크 평균 | 돌려준 칸 평균 | " + " | ".join(h for _, h in K) + " |")
        lines.append("|---|---|---|" + "---|" * len(K))
        best = {k: max(v["eval"][k] for v in r["results"].values()) for k, _ in K}
        for lab, v in r["results"].items():
            e = v["eval"]
            lines.append(f"| {lab} | {v['chunk_mean']:.0f} | {e['ret_mean']:.0f} | " +
                         " | ".join(("**%.1f**" if abs(e[k] - best[k]) < 5e-4 else "%.1f") % (100 * e[k]) for k, _ in K) + " |")
        b = r["boot_5_minus_struct"]
        lines.append("| 5 − struct (95% 구간) | | | " + " | ".join(f"{100 * b[k]['diff']:+.1f} [{100 * b[k]['lo']:+.1f}, {100 * b[k]['hi']:+.1f}]" for k, _ in K) + " |")
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tree", "tune", "match", "eval", "report", "match_small", "factorial"])
    ap.add_argument("--dataset")
    ap.add_argument("--leaves", default="ours", choices=["ours", "struct", "struct_small"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "report":
        cmd_report(); return
    ds = load(a.dataset)
    {"tree": lambda: cmd_tree(ds, a.leaves), "tune": lambda: cmd_tune(ds, a.leaves), "match": lambda: cmd_match(ds), "eval": lambda: cmd_eval(ds),
     "match_small": lambda: cmd_match_small(ds), "factorial": lambda: cmd_factorial(ds)}[a.cmd]()


if __name__ == "__main__":
    main()
