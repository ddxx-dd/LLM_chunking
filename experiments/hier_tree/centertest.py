"""칸 기준 상대화 재귀 분할 시험(2026-11-23): 재귀로 칸에 들어갈 때마다 칸 평균 벡터를 빼고 유사도 → 구조 엔트로피 + 꺾이는 점.
레퍼런스 10편(reftest.REF): 트리 지표 + 나누기 진단(개수 일치, 자른 위치) + 검색(경로 점수 p433 + m05, 잎만 + m05).
"""
import sys, time, collections
from multiprocessing import get_context
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree"): sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)
import cands as K, improve as IM, phase12 as P12, phase8 as P8, sandbox as SB, toc_clean as TC, reftest as RT

def unitv(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)

def build(V, tk, center, theta, refine, H=None, hd=None, diag=None):
    nodes = []; cs = np.concatenate([[0], np.cumsum(tk)])
    def rec(a, b):
        if b - a == 1 or (theta and cs[b] - cs[a] <= theta):
            nodes.append({"lo": a, "hi": b - 1, "kids": []}); return len(nodes) - 1
        Vn = unitv(V[a:b] - V[a:b].mean(0)) if center and b - a > 2 else V[a:b]
        p = TC.knee_split_min(P8.graph_fast(Vn @ Vn.T, 10), tk[a:b], mn=50 if theta else 0)
        if p is None or len(p) < 2:
            h = (a + b) // 2; p = [(0, h - a), (h - a, b - a)]
        if refine:
            p = TC.refine_min(p, Vn, tk[a:b])
        p = [(s, e) for s, e in p if e > s]
        if diag is not None and H:
            inner = [h for h in H if a < h < b]
            if inner and b - a >= 4:
                top = min(hd[h] for h in inner); gold = [h for h in inner if hd[h] == top]
                kc, kg = len(p), len(gold) + 1
                diag["k"]["같음" if kc == kg else ("적음" if kc < kg else "많음")] += 1
                for c in [a + s for s, e in p][1:]:
                    dd = min(abs(c - g) for g in gold); da = min(abs(c - g) for g in H)
                    diag["cut"]["정확" if dd == 0 else ("깊은 단계 제목" if da == 0 else ("1단락" if da == 1 else ("2~3단락" if da <= 3 else "절 한가운데")))] += 1
        kids = [rec(a + s, a + e) for s, e in p]
        nodes.append({"lo": a, "hi": b - 1, "kids": kids}); return len(nodes) - 1
    return nodes, rec(0, len(V))

def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode
    from rag import chunks as C
    from bench import data as D
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct"); memo = C.memo_encode(make_encode(load_embedder()))
    docs0, texts, units, _ = SB.load()
    docs = [next(d for d in units if d.startswith(w) and units[d][0]) for w in RT.REF]
    _, qas_all = D.load("hicbench"); qas = [q for q in qas_all if q["_id"] in set(docs)]
    Q = np.asarray(memo([q["input"].lower() for q in qas]), np.float32)
    CFG = {"지금(θ300)": (False, 300, True, 0), "상대화(θ300)": (True, 300, True, 0),
           "끝까지·200잎": (False, 0, False, 200), "상대화·끝까지·200잎": (True, 0, False, 200)}
    RT.SCORES = {"leaf": (1.0, 0.0, 0.0), "path433": (0.4, 0.3, 0.3)}; RT.GATES = ["m05"]
    rows = {}
    for name, (center, theta, refine, cap) in CFG.items():
        per = {}; acc = []; diag = {"k": collections.Counter(), "cut": collections.Counter()}; rng = np.random.default_rng(0)
        out_dir = HERE / "out/centertest" / name; out_dir.mkdir(parents=True, exist_ok=True)
        for d in docs:
            us = units[d][0]; V = units[d][1].astype(np.float64); tk = np.array([u["tok"] for u in us]); hd = SB.heads_of(docs0[d], us)
            nodes, root = build(V, tk, center, theta, refine, {h for h in hd if h > 0}, hd, diag)
            lv, inner = K.cut(nodes, root, tk, cap); per[d] = (us, lv, inner)
            at, ious, lm, sz = IM.proxies(us, tk, lv, inner, P12.gold_info(docs0[d], us), rng)
            acc.append((np.mean(sz), 100 * at, 100 * np.mean(np.array(ious) >= 0.8), 100 * np.mean([any(lo < h <= hi for h in hd) for lo, hi in lv]), lm))
            tn, r = IM.to_tree(lv, inner, len(us))
            (out_dir / f"{d[:40]}.txt").write_text("\n".join(["== 실제 목차 ==", *SB.gold_toc(texts[d], us, tk, hd), "", "== 트리 ==", *SB.draw(texts[d], us, tk, tn, r, hd)]), encoding="utf-8")
        f, lt = K.make_forest({d: texts[d] for d in docs}, per, memo, llama)
        RT.W_[name] = {"f": f, "texts": lt, "texts_all": texts, "qas": qas, "Q": Q, "llama": llama, "ltok": np.array([f.nodes[i]["tok"] for i in range(f.n)], float), "gain": {}, "gmed": {d: 0 for d in docs}}
        kt, ct = sum(diag["k"].values()), sum(diag["cut"].values())
        rows[name] = (np.mean(acc, 0), {k: 100 * v / kt for k, v in diag["k"].items()}, {k: 100 * v / ct for k, v in diag["cut"].items()})
    res = {}
    chunks = [list(range(i, len(qas), 6)) for i in range(6)]
    with get_context("fork").Pool(16) as pool:
        for cfg, out in pool.imap_unordered(RT._work, [(c, ch) for c in RT.W_ for ch in chunks]):
            for key, vals in out.items(): res.setdefault(cfg, {}).setdefault(key, []).extend(vals)
    print("| 트리 | 잎 평균 | 제목 줄=잎 시작 | 절 IoU≥0.8 | 섞인 잎 | 계층 일치 | 개수 맞음 | 자른 위치 정확 | 절 한가운데 | ERec 잎만 4k/2k/1k | ERec 경로 점수 4k/2k/1k (평균) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for name, (m, kd, cd) in rows.items():
        e = lambda s: [100 * np.mean([v for _, v in sorted(res[name][f"{s}|m05|{B}"])]) for B in (4096, 2048, 1024)]  # noqa: E731
        a, b = e("leaf"), e("path433")
        print(f"| {name} | {m[0]:.0f} | {m[1]:.0f}% | {m[2]:.0f}% | {m[3]:.0f}% | {m[4]:.1f} | {kd.get('같음',0):.0f}% | {cd.get('정확',0):.0f}% | {cd.get('절 한가운데',0):.0f}% | {a[0]:.1f}/{a[1]:.1f}/{a[2]:.1f} | {b[0]:.1f}/{b[1]:.1f}/{b[2]:.1f} ({np.mean(b):.1f}) |")

if __name__ == "__main__":
    main()
