"""구간 글 임베딩 경계(TextTiling 계열) 재귀 트리 시험(2026-11-23).
경계 j(단락 j-1 | j)의 앞 구간 글·뒤 구간 글(한쪽 w토큰, 단락 통째로)을 bge-m3 문장 벡터로 → 유사도 곡선 → 평활(창 3) → 깊이 점수(TextTiling)
→ 칸 안 깊이 분포의 평균 − 표준편차/2 이상인 극대점에서 자름 → 칸 안에서만 재귀, 창 256 → 128 → 64토큰(없으면 더 좁게, 그래도 없으면 멈춤).
레퍼런스 10편: ① 깊이 점수 AUC(창별) ② 트리 지표 ③ 검색(경로 점수 p433 + m05).
"""
import sys, collections
from multiprocessing import get_context
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree"): sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)
import cands as K, improve as IM, phase12 as P12, sandbox as SB, reftest as RT, centertest as CT

WS = [256, 128, 64]

def windows(us, tk, a, b, j, w):
    l, t = j, 0
    while l > a and t < w: l -= 1; t += tk[l]
    r, t = j, 0
    while r < b and t < w: t += tk[r]; r += 1
    return "\n".join(u["text"] for u in us[l:j]), "\n".join(u["text"] for u in us[j:r])

def gap_sims(us, tk, a, b, w, memo):
    js = list(range(a + 1, b))
    if not js: return js, np.zeros(0)
    L, R = zip(*[windows(us, tk, a, b, j, w) for j in js])
    E = np.asarray(memo(list(L) + list(R)), np.float64); E /= np.linalg.norm(E, axis=1, keepdims=True)
    return js, np.einsum("ij,ij->i", E[:len(js)], E[len(js):])

def depth(sim):
    s = np.convolve(np.pad(sim, 1, mode="edge"), np.ones(3) / 3, mode="valid") if len(sim) >= 3 else sim.copy()
    d = np.zeros(len(s))
    for i in range(len(s)):
        l = i
        while l > 0 and s[l - 1] >= s[l]: l -= 1
        r = i
        while r < len(s) - 1 and s[r + 1] >= s[r]: r += 1
        d[i] = (s[l] - s[i]) + (s[r] - s[i])
    return d

def build(us, tk, memo):
    nodes = []; cs = np.concatenate([[0], np.cumsum(tk)])
    def rec(a, b, lev):
        if b - a == 1 or cs[b] - cs[a] <= 64:
            nodes.append({"lo": a, "hi": b - 1, "kids": []}); return len(nodes) - 1
        cuts = []
        for w in WS[min(lev, 2):]:
            if cs[b] - cs[a] < 2 * w and w != WS[-1]: continue
            js, sim = gap_sims(us, tk, a, b, w, memo)
            if len(js) < 3: break
            d = depth(sim); th = d.mean() - d.std() / 2
            cand = [i for i in range(len(d)) if d[i] > 0 and d[i] >= th and (i == 0 or d[i] >= d[i - 1]) and (i == len(d) - 1 or d[i] >= d[i + 1])]
            cand = sorted(cand, key=lambda i: -d[i]); keep = []
            for i in cand:                                     # 최소 간격: 조각 ≥ w/2 토큰
                j = js[i]
                if all(abs(cs[j] - cs[k]) >= w / 2 for k in keep) and cs[j] - cs[a] >= w / 2 and cs[b] - cs[j] >= w / 2: keep.append(j)
            if keep: cuts = sorted(keep); break
        if not cuts:
            nodes.append({"lo": a, "hi": b - 1, "kids": []}); return len(nodes) - 1
        bd = [a] + cuts + [b]
        kids = [rec(bd[i], bd[i + 1], lev + 1) for i in range(len(bd) - 1)]
        nodes.append({"lo": a, "hi": b - 1, "kids": kids}); return len(nodes) - 1
    return nodes, rec(0, len(us), 0)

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
    # ① AUC
    pos = collections.defaultdict(list); neg = collections.defaultdict(list)
    for d in docs:
        us = units[d][0]; tk = np.array([u["tok"] for u in us]); H = {h for h in SB.heads_of(docs0[d], us) if h > 0}
        for w in (64, 128, 256):
            js, sim = gap_sims(us, tk, 0, len(us), w, memo); dd = depth(sim)
            for j, s_, de in zip(js, sim, dd):
                (pos if j in H else neg)[f"구간 유사도(낮을수록 경계) {w}토큰"].append(-s_)
                (pos if j in H else neg)[f"깊이 점수 {w}토큰"].append(de)
    print("① 경계 신호 AUC (지금 줄 벡터 방식: 0.60~0.65)")
    for k in pos: print(f"   {k:28s} {np.mean([(p > np.array(neg[k])).mean() + 0.5 * (p == np.array(neg[k])).mean() for p in pos[k]]):.2f}")
    # ②③
    _, qas_all = D.load("hicbench"); qas = [q for q in qas_all if q["_id"] in set(docs)]
    Q = np.asarray(memo([q["input"].lower() for q in qas]), np.float32)
    RT.SCORES = {"leaf": (1.0, 0.0, 0.0), "path433": (0.4, 0.3, 0.3)}; RT.GATES = ["m05"]
    rows = {}
    for name in ("지금(θ300)", "구간 임베딩 경계"):
        per = {}; acc = []; rng = np.random.default_rng(0)
        od = HERE / "out/texttile" / name; od.mkdir(parents=True, exist_ok=True)
        for d in docs:
            us = units[d][0]; V = units[d][1].astype(np.float64); tk = np.array([u["tok"] for u in us]); hd = SB.heads_of(docs0[d], us)
            nodes, root = CT.build(V, tk, False, 300, True) if name.startswith("지금") else build(us, tk, memo)
            lv, inner = K.cut(nodes, root, tk, 300); per[d] = (us, lv, inner)
            at, ious, lm, sz = IM.proxies(us, tk, lv, inner, P12.gold_info(docs0[d], us), rng)
            acc.append((np.mean(sz), 100 * at, 100 * np.mean(np.array(ious) >= .8), 100 * np.mean([any(lo < h <= hi for h in hd) for lo, hi in lv]), lm, len(inner)))
            tn, r = IM.to_tree(lv, inner, len(us))
            (od / f"{d[:40]}.txt").write_text("\n".join(["== 실제 목차 ==", *SB.gold_toc(texts[d], us, tk, hd), "", "== 트리 ==", *SB.draw(texts[d], us, tk, tn, r, hd)]), encoding="utf-8")
        f, lt = K.make_forest({d: texts[d] for d in docs}, per, memo, llama)
        RT.W_[name] = {"f": f, "texts": lt, "texts_all": texts, "qas": qas, "Q": Q, "llama": llama, "ltok": np.array([f.nodes[i]["tok"] for i in range(f.n)], float), "gain": {}, "gmed": {d: 0 for d in docs}}
        rows[name] = np.mean(acc, 0)
    res = {}; chunks = [list(range(i, len(qas), 6)) for i in range(6)]
    with get_context("fork").Pool(12) as pool:
        for cfg, out in pool.imap_unordered(RT._work, [(c, ch) for c in RT.W_ for ch in chunks]):
            for key, vals in out.items(): res.setdefault(cfg, {}).setdefault(key, []).extend(vals)
    print("\n| 트리 | 잎 평균 | 위 칸 수(문서) | 제목 줄=잎 시작 | 절 IoU≥0.8 | 섞인 잎 | 계층 일치 | ERec 잎만 4k/2k/1k | ERec 경로 점수 4k/2k/1k (평균) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, m in rows.items():
        e = lambda s: [100 * np.mean([v for _, v in res[name][f"{s}|m05|{B}"]]) for B in (4096, 2048, 1024)]  # noqa: E731
        a, b = e("leaf"), e("path433")
        print(f"| {name} | {m[0]:.0f} | {m[5]:.0f} | {m[1]:.0f}% | {m[2]:.0f}% | {m[3]:.0f}% | {m[4]:.1f} | {a[0]:.1f}/{a[1]:.1f}/{a[2]:.1f} | {b[0]:.1f}/{b[1]:.1f}/{b[2]:.1f} ({np.mean(b):.1f}) |")

if __name__ == "__main__":
    main()
