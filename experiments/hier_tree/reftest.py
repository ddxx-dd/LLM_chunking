"""레퍼런스 10편 후보 비교(2026-11-23): 트리가 원하는 모양(목차)으로 만들어지는지 + 검색이 잘 고르는지.
문서: HiCBench 개발용 20편 중 분야별 10편(질문 111개). 평가 문서는 쓰지 않음.
후보
  트리  base(지금: kNN 그래프 + 다듬기, θ300) / full_knn(끝까지 나누기, 지금 그래프, 다듬기 없음) / full_decay4·full_decay8(끝까지 + 거리 감쇠 폭 칸/4·칸/8)
  잎    unit(단위 = 잎, 합치지 않음) / m200(200토큰 이하 하위 트리를 통째로 합침, 형제끼리는 합치지 않음)
  찍기  leaf(잎 유사도) / path631(잎 0.6 + 부모 0.3 + 조부모 0.1) / path532
  올라가기 none / m05(기존: 칸 평균 ≥ 찍은 잎 − 0.05) / gain50(부모 나뉨 이득 ≤ 문서 중앙값 = 잘 뭉친 칸) / path05(부모 경로 점수 ≥ 찍은 잎 경로 점수 − 0.05) / m05_gain50(둘 다)
결과  out/reftest/summary.md(트리 지표 + ERec 표), out/reftest/<트리>_<잎>/<문서>.txt(트리 그림), out/reftest/results.json
사용  python reftest.py [--docs 2]   (--docs N: 앞 N편만 시범)
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree"):
    sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import cands as K  # noqa: E402
import improve as IM  # noqa: E402
import phase12 as P12  # noqa: E402
import phase8 as P8  # noqa: E402
import quick as Qk  # noqa: E402
import sandbox as SB  # noqa: E402
import toc_clean as TC  # noqa: E402

OUT = HERE / "out/reftest"
REF = ["49_academic_2409", "13_academic_DUDE", "278_law_DUDE", "313_law_BIOAMBER", "267_law_ASIAN", "235_finance_DUDE",
       "252_finance_DUDE", "191_administration_DUDE", "356_manual_DUDE", "393_manual_DUDE"]
BUD = [4096, 2048, 1024]
SCORES = {"leaf": (1.0, 0.0, 0.0), "path631": (0.6, 0.3, 0.1), "path532": (0.5, 0.3, 0.2)}
GATES = ["none", "m05", "gain50", "path05", "m05_gain50"]


# ---------------- 그래프와 트리 ----------------

def graph(Ss, kind):
    if kind == "knn":
        return P8.graph_fast(Ss, 10)
    m = len(Ss); L = max(1.0, m / (4 if kind == "decay4" else 8))
    D = np.abs(np.subtract.outer(np.arange(m), np.arange(m)))
    W = np.maximum(Ss, 0.0) * np.exp(-D / L); np.fill_diagonal(W, 0.0)
    return W


def build_full(S, tk, kind):
    """끝까지 나누기: 단위 하나가 될 때까지 구조 엔트로피 + 꺾이는 점(최소 조각 없음, 다듬기 없음)."""
    nodes = []
    def rec(a, b):
        if b - a == 1:
            nodes.append({"lo": a, "hi": a, "kids": []}); return len(nodes) - 1
        parts = TC.knee_split_min(graph(S[a:b, a:b], kind), tk[a:b], mn=0)
        if parts is None or len(parts) < 2:
            h = (a + b) // 2; parts = [(0, h - a), (h - a, b - a)]
        kids = [rec(a + s, a + e) for s, e in parts if e > s]
        nodes.append({"lo": a, "hi": b - 1, "kids": kids}); return len(nodes) - 1
    return nodes, rec(0, len(S))


def seg_cost(W, segs):
    """구조 엔트로피(2단) 비용: 연속 구간 분할 segs[(s,e)]."""
    d = W.sum(1); vol = d.sum()
    if vol <= 0:
        return 0.0
    P = Qk.pref2(W); D = np.concatenate([[0], np.cumsum(d)])
    dl = np.where(d > 0, d * np.log2(np.maximum(d, 1e-300)), 0.0); DL = np.concatenate([[0], np.cumsum(dl)]); tot = 0.0
    for s, e in segs:
        V = D[e] - D[s]
        if V <= 0:
            continue
        inn = Qk.block(P, np.array([s]), e, np.array([s]), e)[0]; g = max(V - inn, 0.0)
        tot += -(g / vol) * np.log2(V / vol) - ((DL[e] - DL[s]) - V * np.log2(V)) / vol
    return tot


# ---------------- 실행 ----------------
W_ = {}


def _work(args):
    from rag import climb
    from bench import retrieval as BR
    cfg, ks = args; f, texts, texts_all, qas, Q, llama, ltok, gain, gmed = (W_[cfg][k] for k in ("f", "texts", "texts_all", "qas", "Q", "llama", "ltok", "gain", "gmed"))
    nodes = f.nodes; out = {}
    for k in ks:
        q = qas[k]; qv = Q[k]; d = q["_id"]; lv = f.leaves_of[d]
        s = np.full(len(nodes), -9.0); s[lv] = f.E[lv] @ qv
        def ns(v):                                           # 칸의 질문 유사도(칸 벡터, 없으면 잎 평균)
            if v < f.n:
                return s[v]
            if f.ok[v]:
                return float(f.E[v] @ qv)
            lo, hi = nodes[v]["lo"], nodes[v]["hi"]; w = ltok[lo:hi + 1]; return float((s[lo:hi + 1] * w).sum() / max(w.sum(), 1))
        cache = {}
        def nsc(v):
            if v not in cache:
                cache[v] = ns(v)
            return cache[v]
        for sname, (w0, w1, w2) in SCORES.items():
            def anc_tok(v, t):
                u = nodes[v]["parent"]
                while u is not None and nodes[u]["tok"] < t:
                    u = nodes[u]["parent"]
                return u
            def path(v):
                if sname.startswith("sz"):                       # 크기 기준 조상: 300토큰 이상, 1,200토큰 이상
                    p1 = anc_tok(v, 300); p2 = anc_tok(v, 1200)
                    if p2 == p1: p2 = nodes[p1]["parent"] if p1 is not None else None
                else:
                    p1 = nodes[v]["parent"]; p2 = nodes[p1]["parent"] if p1 is not None else None
                ws, val = w0, w0 * nsc(v)
                if p1 is not None:
                    ws += w1; val += w1 * nsc(p1)
                if p2 is not None:
                    ws += w2; val += w2 * nsc(p2)
                return val / ws
            ps = {i: path(i) for i in lv}
            order = sorted(lv, key=lambda i: -ps[i])[:128]
            for gname in GATES:
                def gate(P, cur, anchor):
                    lo, hi = nodes[P]["lo"], nodes[P]["hi"]; w = ltok[lo:hi + 1]
                    mean = float((s[lo:hi + 1] * w).sum() / max(w.sum(), 1))
                    ok_m = mean >= s[anchor] - 0.05
                    ok_g = gain.get(P, 1.0) <= gmed[d]
                    if gname == "m05":
                        return ok_m
                    if gname == "gain50":
                        return ok_g
                    if gname == "path05":
                        return path(P) >= ps[anchor] - 0.05
                    if gname == "m05_gain50":
                        return ok_m and ok_g
                    return False
                for B in BUD:
                    items, over = IM.select_gen(f, order, B, gate)
                    ctx = climb.render(f, texts_all, items, over, llama, B, texts)
                    out.setdefault(f"{sname}|{gname}|{B}", []).append((k, BR.erec("hicbench", [q], [ctx.replace(". ", ".")])[0]))
    return cfg, out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--docs", type=int, default=10); a = ap.parse_args()
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode
    from rag import chunks as C
    from bench import data as D, retrieval as BR
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct"); memo = C.memo_encode(make_encode(load_embedder()))
    docs0, texts, units, _ = SB.load()
    docs = [next(d for d in units if d.startswith(w) and units[d][0]) for w in REF][:a.docs]
    _, qas_all = D.load("hicbench"); qas = [q for q in qas_all if q["_id"] in set(docs)]
    Q = np.asarray(memo([q["input"].lower() for q in qas]), np.float32)
    OUT.mkdir(parents=True, exist_ok=True)
    cfgs = [("base", "base")] + [(t, l) for t in ("full_knn", "full_decay4", "full_decay8") for l in ("unit", "m200")]
    tree_rows = {}; t0 = time.time()
    for tname, lname in cfgs:
        cfg = f"{tname}_{lname}"; per = {}; rng = np.random.default_rng(0); acc = []
        (OUT / cfg).mkdir(exist_ok=True)
        for d in docs:
            us = units[d][0]; V = units[d][1].astype(np.float64); tk = np.array([u["tok"] for u in us]); S = V @ V.T
            if tname == "base":
                nodes, root = IM.build_v(S, V, tk, 300, {}, {}); lv, inner = K.cut(nodes, root, tk, 0)
            else:
                nodes, root = build_full(S, tk, tname.split("_")[1]); lv, inner = K.cut(nodes, root, tk, 0 if lname == "unit" else 200)
            per[d] = (us, lv, inner)
            hd = SB.heads_of(docs0[d], us); at, ious, lm, sz = IM.proxies(us, tk, lv, inner, P12.gold_info(docs0[d], us), rng)
            mix = np.mean([any(lo < h <= hi for h in hd) for lo, hi in lv])
            acc.append((len(lv), np.mean(sz), 100 * at, 100 * np.mean(np.array(ious) >= 0.8) if ious else np.nan, 100 * mix, lm))
            tn, r = IM.to_tree(lv, inner, len(us))
            (OUT / cfg / f"{d[:40]}.txt").write_text("\n".join([f"문서 {d}", f"후보 {cfg}", "", "== 실제 목차 ==", *SB.gold_toc(texts[d], us, tk, hd), "",
                                                                "== 트리 == (✔ 실제 제목에서 시작, ⚠ 잎 안에 다른 절 제목)", *SB.draw(texts[d], us, tk, tn, r, hd)]), encoding="utf-8")
        tree_rows[cfg] = np.nanmean(np.array(acc, float), 0).tolist()
        f, ltexts = K.make_forest({d: texts[d] for d in docs}, per, memo, llama)
        # 칸마다 나뉨 이득: (한 덩어리 비용 − 자식으로 나눈 비용) / 한 덩어리 비용, 트리와 같은 그래프로
        kind = "knn" if tname in ("base", "full_knn") else tname.split("_")[1]
        gain, gmed = {}, {}
        for d in docs:
            us, lv, _ = per[d]; base_i = min(f.leaves_of[d]); S = units[d][1].astype(np.float64); S = S @ S.T
            kids = {}
            for v in range(f.n, len(f.nodes)):
                if f.nodes[v]["doc"] == d and f.nodes[v]["parent"] is not None or (f.nodes[v]["doc"] == d):
                    pass
            for v in range(len(f.nodes)):
                p = f.nodes[v]["parent"]
                if p is not None and f.nodes[v]["doc"] == d:
                    kids.setdefault(p, []).append(v)
            gs = []
            for P, ch in kids.items():
                a0 = lv[f.nodes[P]["lo"] - base_i][0]; b0 = lv[f.nodes[P]["hi"] - base_i][1] + 1
                if b0 - a0 < 2:
                    continue
                Wp = graph(S[a0:b0, a0:b0], kind); h1 = seg_cost(Wp, [(0, b0 - a0)])
                segs = sorted((lv[f.nodes[c]["lo"] - base_i][0] - a0, lv[f.nodes[c]["hi"] - base_i][1] + 1 - a0) for c in ch)
                gain[P] = (h1 - seg_cost(Wp, segs)) / max(h1, 1e-12); gs.append(gain[P])
            gmed[d] = float(np.median(gs)) if gs else 0.0
        W_[cfg] = {"f": f, "texts": ltexts, "texts_all": texts, "qas": qas, "Q": Q, "llama": llama,
                   "ltok": np.array([f.nodes[i]["tok"] for i in range(f.n)], float), "gain": gain, "gmed": gmed}
        print(f"[{time.time() - t0:.0f}s] {cfg}: 잎 {f.n:,}, 칸 {len(f.nodes) - f.n:,}", flush=True)
    chunks = [list(range(i, len(qas), 6)) for i in range(6)]
    res = {}
    with get_context("fork").Pool(min(16, 6 * len(cfgs))) as pool:
        for cfg, out in pool.imap_unordered(_work, [(c, ch) for c in W_ for ch in chunks]):
            for key, vals in out.items():
                res.setdefault(cfg, {}).setdefault(key, []).extend(vals)
    for cfg in res:
        for key in res[cfg]:
            res[cfg][key] = [v for _, v in sorted(res[cfg][key])]
    # HiChunk 같은 질문
    hc = {}
    for B in BUD:
        L = [json.loads(l) for l in open(ROOT / f"experiments/hichunk/out/ctx_HC200AM_hicbench_{B}.jsonl")]
        qi = [i for i, q in enumerate(qas_all) if q["_id"] in set(docs)]
        hc[B] = BR.erec("hicbench", qas, [L[i]["context"].replace(". ", ".") for i in qi])
    (OUT / "results.json").write_text(json.dumps({"tree": tree_rows, "erec": res, "hc": {str(b): v for b, v in hc.items()}}, ensure_ascii=False))
    M = ["# 레퍼런스 10편 후보 비교(2026-11-23)\n", f"문서 {len(docs)}편, 질문 {len(qas)}개(HiCBench 개발용). ERec 공정 채점 ×100.\n",
         "## 트리 모양(실제 목차 대비)\n", "| 후보 | 잎 수(문서 평균) | 잎 평균 토큰 | 제목 줄=잎 시작 | 절 IoU≥0.8 | 섞인 잎 | 계층 일치 |", "|---|---|---|---|---|---|---|"]
    for cfg, r in tree_rows.items():
        M.append(f"| {cfg} | {r[0]:.0f} | {r[1]:.0f} | {r[2]:.0f}% | {r[3]:.0f}% | {r[4]:.0f}% | {r[5]:.1f} |")
    M.append("| *HiChunk(참고, 77편)* | | *171* | *66%* | *67%* | *12%* | |")
    M += ["\n## 검색(ERec 4k / 2k / 1k / 평균), 후보 × 찍기 × 올라가기, 평균 높은 순\n", "| 후보 | 찍기 | 올라가기 | 4k | 2k | 1k | 평균 |", "|---|---|---|---|---|---|---|"]
    rows = []
    for cfg in res:
        for sname in SCORES:
            for g in GATES:
                e = [100 * np.mean(res[cfg][f"{sname}|{g}|{B}"]) for B in BUD]; rows.append((np.mean(e), cfg, sname, g, e))
    for m, cfg, sname, g, e in sorted(rows, reverse=True):
        M.append(f"| {cfg} | {sname} | {g} | {e[0]:.1f} | {e[1]:.1f} | {e[2]:.1f} | {m:.1f} |")
    he = [100 * np.mean(hc[B]) for B in BUD]
    M.append(f"| **HiChunk + AM(LLM)** | | | {he[0]:.1f} | {he[1]:.1f} | {he[2]:.1f} | {np.mean(he):.1f} |")
    (OUT / "summary.md").write_text("\n".join(M), encoding="utf-8"); print("\n".join(M))


if __name__ == "__main__":
    main()
