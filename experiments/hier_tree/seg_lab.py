"""직관형 분할 실험실(2026-11-23): 레퍼런스 10편에서 트리 모양 + 검색(경로 점수 p433 + m05).
알고리즘(모두 칸 [a,b) 안에서 재귀, 300토큰 이하면 잎):
  global   직관 2: 각 위치 j에서 cos(앞 전체 평균, 뒤 전체 평균) 곡선 → 깊게 떨어진 극소점들에서 자름(TextTiling 깊이 ≥ 평균−σ/2), 없으면 최솟값 하나
  seq      직관 1: 앞에서부터 단위를 넣으며, 다음 2단위 묶음과 현재 묶음 평균의 코사인이 현재 묶음 구성원들의 평균 코사인(자기 응집)보다 낮으면 자르고 새로 시작
  bottomup 설계 B: 이웃 조각 중 Ward 거리가 가장 작은 쌍부터 합치기(문서 하나가 될 때까지)
  base     지금 트리(구조 엔트로피 + 꺾이는 점)
사용: python seg_lab.py [알고리즘들...]
"""
import sys, heapq
from multiprocessing import get_context
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree"): sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)
import cands as K, improve as IM, phase12 as P12, sandbox as SB, reftest as RT, centertest as CT

THETA = 300; MN = 50

def depth(s):
    d = np.zeros(len(s))
    for i in range(len(s)):
        l = i
        while l > 0 and s[l - 1] >= s[l]: l -= 1
        r = i
        while r < len(s) - 1 and s[r + 1] >= s[r]: r += 1
        d[i] = (s[l] - s[i]) + (s[r] - s[i])
    return d

def cuts_global(V, tk, a, b, opt):
    W = V[a:b] * tk[a:b, None]; C = np.cumsum(W, 0); tot = C[-1]; ct = np.cumsum(tk[a:b])
    js = [j for j in range(1, b - a) if ct[j - 1] >= MN and ct[-1] - ct[j - 1] >= MN]
    if not js: return []
    L = C[np.array(js) - 1]; R = tot - L
    s = np.einsum("ij,ij->i", L, R) / np.linalg.norm(L, axis=1) / np.linalg.norm(R, axis=1)
    d = depth(s); th = d.mean() - d.std() / 2
    cand = [i for i in range(len(s)) if d[i] > 0 and d[i] >= th and (i == 0 or s[i] <= s[i - 1]) and (i == len(s) - 1 or s[i] <= s[i + 1])]
    if opt.get("one") or not cand: cand = [int(np.argmin(s))]
    keep = []
    for i in sorted(cand, key=lambda i: -d[i]):
        j = a + js[i]; bd = sorted(keep + [j]); seg = [a] + bd + [b]; c = np.concatenate([[0], np.cumsum(tk)])
        if all(c[seg[t + 1]] - c[seg[t]] >= MN for t in range(len(seg) - 1)): keep.append(j)
    return sorted(keep)

def cuts_seq(V, tk, a, b, opt):
    w = opt.get("look", 2); cuts = []; s = a; c = np.concatenate([[0], np.cumsum(tk)])
    i = a + 1
    while i < b:
        seg = V[s:i] * tk[s:i, None]; m = seg.sum(0); m /= np.linalg.norm(m)
        coh = float(np.average(V[s:i] @ m, weights=tk[s:i]))          # 현재 묶음 자기 응집
        nx = (V[i:i + w] * tk[i:i + w, None]).sum(0); nx /= np.linalg.norm(nx)
        if c[i] - c[s] >= MN and c[b] - c[i] >= MN and float(nx @ m) < coh * opt.get("ratio", 1.0):
            cuts.append(i); s = i
        i += 1
    return cuts

def build_topdown(V, tk, fn, opt):
    nodes = []; c = np.concatenate([[0], np.cumsum(tk)])
    def rec(a, b):
        if b - a == 1 or c[b] - c[a] <= THETA:
            nodes.append({"lo": a, "hi": b - 1, "kids": []}); return len(nodes) - 1
        cuts = fn(V, tk, a, b, opt)
        if not cuts:
            h = (a + b) // 2; cuts = [h]
        bd = [a] + cuts + [b]
        kids = [rec(bd[t], bd[t + 1]) for t in range(len(bd) - 1)]
        nodes.append({"lo": a, "hi": b - 1, "kids": kids}); return len(nodes) - 1
    return nodes, rec(0, len(tk))

def build_bottomup(V, tk, opt):
    n = len(tk); nodes = [{"lo": i, "hi": i, "kids": []} for i in range(n)]
    S = [V[i] * tk[i] for i in range(n)]; N = [float(tk[i]) for i in range(n)]
    seg = list(range(n)); prv = list(range(-1, n - 1)); nxt = list(range(1, n + 1)); alive = [True] * n
    ids = list(range(n))                        # 조각 → 노드 번호
    def cost(i, j):
        mi, mj = S[i] / N[i], S[j] / N[j]
        if opt.get("link") == "cos": return 1 - float(mi @ mj / np.linalg.norm(mi) / np.linalg.norm(mj))
        return N[i] * N[j] / (N[i] + N[j]) * float((mi - mj) @ (mi - mj))
    h = [(cost(i, i + 1), i, i + 1) for i in range(n - 1)]; heapq.heapify(h)
    while h:
        cst, i, j = heapq.heappop(h)
        if not (alive[i] and alive[j]) or nxt[i] != j: continue
        nodes.append({"lo": nodes[ids[i]]["lo"], "hi": nodes[ids[j]]["hi"], "kids": [ids[i], ids[j]]})
        ids[i] = len(nodes) - 1; S[i] = S[i] + S[j]; N[i] += N[j]; alive[j] = False
        nxt[i] = nxt[j]
        if nxt[i] < n: prv[nxt[i]] = i; heapq.heappush(h, (cost(i, nxt[i]), i, nxt[i]))
        if prv[i] >= 0: heapq.heappush(h, (cost(prv[i], i), prv[i], i))
    return nodes, ids[0]

def build_hybrid(V, tk, cap, link="cos", upper="se"):
    """아래: 이웃 묶기로 cap 토큰 이하 의미 덩어리 → 위: 덩어리를 단위로 구조 엔트로피 트리(끝까지)."""
    bn, br = build_bottomup(V, tk, {"link": link}); pieces, _ = K.cut(bn, br, tk.astype(int), cap)
    Pv = np.array([(V[a:b + 1] * tk[a:b + 1, None]).sum(0) for a, b in pieces]); Pv /= np.linalg.norm(Pv, axis=1, keepdims=True)
    Pt = np.array([tk[a:b + 1].sum() for a, b in pieces])
    pn, pr = CT.build(Pv, Pt.astype(int), False, 0, True) if upper == "se" else build_bottomup(Pv, Pt, {"link": "ward"})
    nodes = [{"lo": pieces[nd["lo"]][0], "hi": pieces[nd["hi"]][1], "kids": nd["kids"]} for nd in pn]
    return nodes, pr

ALGS = {"base": None, "global": ("g", {}), "global1": ("g", {"one": True}), "seq": ("s", {}), "seq_look1": ("s", {"look": 1}),
        "seq_r95": ("s", {"ratio": 0.95}), "bottomup": ("b", {}), "bottomup_cos": ("b", {"link": "cos"}),
        "hyb150": ("h", {"cap": 150}), "hyb200": ("h", {"cap": 200}), "hyb300": ("h", {"cap": 300}), "hyb200_wardup": ("h", {"cap": 200, "upper": "ward"}),
        "hyb200_L150": ("h", {"cap": 200, "leaf": 150}), "hyb200_L200": ("h", {"cap": 200, "leaf": 200}), "hyb200_L300": ("h", {"cap": 200, "leaf": 300}),
        "hyb150_L300": ("h", {"cap": 150, "leaf": 300}), "hyb300_L300": ("h", {"cap": 300, "leaf": 300})}

def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode
    from rag import chunks as C
    from bench import data as D
    names = sys.argv[1:] or list(ALGS)
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct"); memo = C.memo_encode(make_encode(load_embedder()))
    docs0, texts, units, _ = SB.load()
    docs = [next(d for d in units if d.startswith(w) and units[d][0]) for w in RT.REF]
    _, qas_all = D.load("hicbench"); qas = [q for q in qas_all if q["_id"] in set(docs)]
    Q = np.asarray(memo([q["input"].lower() for q in qas]), np.float32)
    RT.SCORES = {"path433": (0.4, 0.3, 0.3), "sz433": (0.4, 0.3, 0.3)}; RT.GATES = ["m05"]
    rows = {}
    for name in names:
        per = {}; acc = []; rng = np.random.default_rng(0); P = R = NP = NR = 0
        od = HERE / "out/seg_lab" / name; od.mkdir(parents=True, exist_ok=True)
        for d in docs:
            us = units[d][0]; V = units[d][1].astype(np.float64); tk = np.array([u["tok"] for u in us]).astype(float); hd = SB.heads_of(docs0[d], us); H = {h for h in hd if h > 0}
            if name == "base": nodes, root = CT.build(V, tk.astype(int), False, 300, True)
            else:
                kind, opt = ALGS[name]
                if kind == "h": nodes, root = build_hybrid(V, tk, opt["cap"], upper=opt.get("upper", "se"))
                else: nodes, root = build_bottomup(V, tk, opt) if kind == "b" else build_topdown(V, tk, cuts_global if kind == "g" else cuts_seq, opt)
            lv, inner = K.cut(nodes, root, tk.astype(int), (ALGS[name][1].get("leaf", 0)) if name.startswith("hyb") else THETA); per[d] = (us, lv, inner)
            at, ious, lm, sz = IM.proxies(us, tk.astype(int), lv, inner, P12.gold_info(docs0[d], us), rng)
            tn, r = IM.to_tree(lv, inner, len(us)); pred = {nd["lo"] for nd in tn if nd["lo"] > 0}
            P += sum(any(abs(x - h) <= 1 for h in H) for x in pred); NP += len(pred); R += sum(any(abs(x - h) <= 1 for x in pred) for h in H); NR += len(H)
            acc.append((np.mean(sz), len(inner), 100 * at, 100 * np.mean(np.array(ious) >= .8), 100 * np.mean([any(lo < h <= hi for h in hd) for lo, hi in lv]), lm,
                        np.mean([len(nd["kids"]) for nd in tn if nd["kids"]])))
            (od / f"{d[:40]}.txt").write_text("\n".join(["== 실제 목차 ==", *SB.gold_toc(texts[d], us, tk.astype(int), hd), "", f"== 트리({name}) ==", *SB.draw(texts[d], us, tk.astype(int), tn, r, hd)]), encoding="utf-8")
        f, lt = K.make_forest({d: texts[d] for d in docs}, per, memo, llama)
        RT.W_[name] = {"f": f, "texts": lt, "texts_all": texts, "qas": qas, "Q": Q, "llama": llama, "ltok": np.array([f.nodes[i]["tok"] for i in range(f.n)], float), "gain": {}, "gmed": {d: 0 for d in docs}}
        pr, rc = P / max(NP, 1), R / max(NR, 1); rows[name] = (np.mean(acc, 0), 200 * pr * rc / max(pr + rc, 1e-9))
    res = {}; chunks = [list(range(i, len(qas), 6)) for i in range(6)]
    with get_context("fork").Pool(16) as pool:
        for cfg, out in pool.imap_unordered(RT._work, [(c, ch) for c in RT.W_ for ch in chunks]):
            for key, vals in out.items(): res.setdefault(cfg, {}).setdefault(key, []).extend(vals)
    print("| 알고리즘 | 잎 평균 | 위 칸 | 칸당 자식 | 실제 절 IoU≥0.8 | 제목=잎 시작 | 섞인 잎 | 계층 일치 | ±1줄 F1 | 검색(부모 경로) | 검색(크기 기준 경로) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for name, (m, f1) in rows.items():
        e = [100 * np.mean([v for _, v in res[name][f"path433|m05|{B}"]]) for B in (4096, 2048, 1024)]
        z = [100 * np.mean([v for _, v in res[name][f"sz433|m05|{B}"]]) for B in (4096, 2048, 1024)]
        print(f"| {name} | {m[0]:.0f} | {m[1]:.0f} | {m[6]:.1f} | {m[3]:.0f}% | {m[2]:.0f}% | {m[4]:.0f}% | {m[5]:.1f} | {f1:.0f} | {e[0]:.1f}/{e[1]:.1f}/{e[2]:.1f} ({np.mean(e):.1f}) | {z[0]:.1f}/{z[1]:.1f}/{z[2]:.1f} ({np.mean(z):.1f}) |")

if __name__ == "__main__":
    main()
