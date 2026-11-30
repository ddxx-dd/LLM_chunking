"""목차 트리 정리판(2026-11-19): 사후 보정 없이 한 번의 재귀 분할로 잎과 부모를 모두 만든다.
칸 나누기: ① 칸이 θ 이하면 잎(멈춤) ② 아니면 구조 엔트로피 '꺾이는 점' 개수로 나누되 모든 조각이 MIN 토큰 이상인 연속 분할만 허용(동적계획)
          ③ 나눈 직후 경계 다듬기(경계 문단을 더 닮은 쪽으로, 조각 MIN 이상 유지) ④ 각 조각에서 ①~③ 반복.
θ는 잎 평균 ≈ 180이 되게 고름. 올라가기 = 잎 평균(0.05). 평가: HiCBench 평가 110편 / GutenQA 25권, 공정 채점. 결과 out/toc_clean_<데이터셋>.json
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments/candidates")); sys.path.insert(0, str(HERE))
sys.setrecursionlimit(100000)
import cands as K  # noqa: E402
import phase18 as P18  # noqa: E402
import phase2 as P2  # noqa: E402
import phase8 as P8  # noqa: E402
import quick as Qk  # noqa: E402

OUT = P2.OUT
log = K.log
MIN = 50


def knee_split_min(W, tk, kmax=12, mn=MIN):
    """구조 엔트로피 k-분할(k=1..kmax, 모든 조각 ≥ mn 토큰) → 꺾이는 점 k의 분할. 가능한 k가 없으면 None."""
    m = len(W); d = W.sum(1); vol = d.sum(); c = np.concatenate([[0], np.cumsum(tk)])
    if vol <= 0:
        return None
    P = Qk.pref2(W); D = np.concatenate([[0], np.cumsum(d)])
    dl = np.where(d > 0, d * np.log2(np.maximum(d, 1e-300)), 0.0); DL = np.concatenate([[0], np.cumsum(dl)])
    kmax = min(kmax, m)
    best = np.full((kmax + 1, m + 1), np.inf); best[0, 0] = 0.0; arg = np.zeros((kmax + 1, m + 1), np.int32)
    for j in range(1, kmax + 1):
        for e in range(j, m + 1):
            s = np.arange(j - 1, e); s = s[c[e] - c[s] >= mn]
            if len(s) == 0:
                continue
            V = D[e] - D[s]; inn = Qk.block(P, s, e, s, e); g = np.maximum(V - inn, 0.0); Vs = np.maximum(V, 1e-300)
            cost = np.where(V > 0, -(g / vol) * np.log2(Vs / vol) - ((DL[e] - DL[s]) - V * np.log2(Vs)) / vol, 0.0)
            vals = best[j - 1, s] + cost; t = int(np.argmin(vals)); best[j, e] = vals[t]; arg[j, e] = s[t]
    H = best[1:, m]; ok = np.where(np.isfinite(H))[0] + 1
    ok = ok[ok >= 2]
    if len(ok) == 0:
        return None
    ks = np.concatenate([[1], ok]); Hs = np.concatenate([[H[0]], H[ok - 1]])
    if len(ks) <= 2:
        k = int(ks[-1])
    else:
        x = ks.astype(float); x0, y0, x1, y1 = x[0], Hs[0], x[-1], Hs[-1]
        dist = np.abs((y1 - y0) * x - (x1 - x0) * Hs + x1 * y0 - y1 * x0) / max(np.hypot(y1 - y0, x1 - x0), 1e-12)
        k = int(ks[1 + int(np.argmax(dist[1:]))])
    out, e = [], m
    for j in range(k, 0, -1):
        s0 = int(arg[j, e]); out.append((s0, e)); e = s0
    return out[::-1]


def refine_min(parts, V, tk, mn=MIN):
    parts = [list(p) for p in parts]; w = tk.astype(float)
    cen = lambda a, b: (V[a:b] * w[a:b, None]).sum(0)  # noqa: E731
    for _ in range(20):
        moved = False
        for k in range(len(parts) - 1):
            A, B = parts[k], parts[k + 1]
            u = A[1] - 1
            if A[1] - A[0] > 1 and w[A[0]:A[1] - 1].sum() >= mn:
                ca, cb = cen(A[0], A[1] - 1), cen(B[0], B[1])
                if V[u] @ cb / np.linalg.norm(cb) > V[u] @ ca / max(np.linalg.norm(ca), 1e-12):
                    A[1] -= 1; B[0] -= 1; moved = True; continue
            u = B[0]
            if B[1] - B[0] > 1 and w[B[0] + 1:B[1]].sum() >= mn:
                ca, cb = cen(A[0], A[1]), cen(B[0] + 1, B[1])
                if V[u] @ ca / np.linalg.norm(ca) > V[u] @ cb / max(np.linalg.norm(cb), 1e-12):
                    A[1] += 1; B[0] += 1; moved = True
        if not moved:
            break
    return [tuple(p) for p in parts]


def build(S, V, tk, theta):
    n = len(S); nodes = []; c = np.concatenate([[0], np.cumsum(tk)])
    def rec(a, b):
        if c[b] - c[a] <= theta or b - a == 1:
            nodes.append({"lo": a, "hi": b - 1, "kids": []}); return len(nodes) - 1
        parts = knee_split_min(P8.graph_fast(S[a:b, a:b], 10), tk[a:b])
        if parts is None or len(parts) < 2:                 # 최소 크기를 지키며 나눌 수 없으면 가운데서 둘로(드묾)
            h = (a + b) // 2; parts = [(0, h - a), (h - a, b - a)]
        parts = [(a + s, a + e) for s, e in refine_min(parts, V[a:b], tk[a:b])]
        kids = [rec(s, e) for s, e in parts]
        nodes.append({"lo": a, "hi": b - 1, "kids": kids}); return len(nodes) - 1
    return nodes, rec(0, n)


def make(U, docs, theta, memo, llama, texts_all):
    per = {}
    for d in docs:
        us, V, tk = U[d]; nodes, root = build(Qk.sims(V, "raw"), V, tk, theta)
        lv, inner = K.cut(nodes, root, tk, 0); per[d] = (us, lv, inner)
    f, texts = K.make_forest({d: texts_all[d] for d in docs}, per, memo, llama)
    assert K.check_forest(f) == 0
    return f, texts


def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode, make_token_counter
    from rag import chunks as C, climb
    from bench import data as D, retrieval as BR
    ds = sys.argv[1]
    if ds == "gutenqa25":
        D.NAMES = tuple(D.NAMES) + ("gutenqa25",); D.ERE_BRANCH["gutenqa25"] = "HiCBench"
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    enc = make_encode(load_embedder()); count = make_token_counter(); memo = C.memo_encode(enc)
    docs, qas_all = D.load(ds)
    if ds == "hicbench":
        texts_all, gold, units = pickle.loads((P2.CACHE / "p2_hicbench_nohead.pkl").read_bytes())
        alld = sorted(d for d in units if units[d][0]); dev = sorted(units)[::6][:20]; use = [d for d in alld if d not in dev]
        U = {d: (units[d][0], units[d][1].astype(np.float64), np.array([u["tok"] for u in units[d][0]])) for d in use}
    else:
        texts_all = docs; use = sorted(docs); U = {}
        for d in use:
            us, _ = K.doc_units(docs[d], {"headings": [], "tables": []}, count)
            U[d] = (us, K.unit_vecs(us, memo).astype(np.float64), np.array([u["tok"] for u in us]))
    # θ: 잎 평균 ≈ 180(빠르게: 문서 일부로 이분 탐색)
    sub = use[::max(1, len(use) // 15)]; lo, hi = 150.0, 800.0
    for _ in range(9):
        th = (lo + hi) / 2; sz = []
        for d in sub:
            us, V, tk = U[d]; nodes, root = build(Qk.sims(V, "raw"), V, tk, th); c = np.concatenate([[0], np.cumsum(tk)])
            sz += [c[nd["hi"] + 1] - c[nd["lo"]] for nd in nodes if not nd["kids"]]
        if abs(np.mean(sz) - 180) < 5:
            break
        lo, hi = (th, hi) if np.mean(sz) < 180 else (lo, th)
    f, texts = make(U, use, th, memo, llama, texts_all)
    lt = np.array([f.nodes[i]["tok"] for i in range(f.n)])
    log(f"{ds}: θ {th:.0f}, 잎 {f.n:,}(평균 {lt.mean():.0f}·최소 {lt.min()}·50 미만 {int((lt < 50).sum())}), 위 칸 {len(f.nodes) - f.n:,}")
    ltok = lt.astype(float)
    qi = [i for i, q in enumerate(qas_all) if q["_id"] in set(use)]; qas = [qas_all[i] for i in qi]
    Q = memo([q["input"].lower() for q in qas]); T = {cl: np.array([cl in (q.get("all_classes") or []) for q in qas]) for cl in ("T1", "T2")}
    tag = "hicbench" if ds == "hicbench" else "gutenqa25"; rng = np.random.default_rng(0); r = {"theta": th, "leaf_mean": float(lt.mean())}
    for B in P2.BUDGETS:
        ctx = []
        for k, q in enumerate(qas):
            qv = Q[k].astype(np.float32); order = climb.rank_in_doc(f, q["_id"], qv, 128)
            s_leaf = np.full(f.n, -9.0); ks = f.leaves_of[q["_id"]]; s_leaf[ks] = f.E[ks] @ qv
            items, over = P18.select_rule(f, order, qv, B, "mean", s_leaf, ltok); ctx.append(climb.render(f, texts_all, items, over, llama, B, texts))
        er = np.array(BR.erec(ds, qas, [c.replace(". ", ".") for c in ctx]))
        hl = [json.loads(l) for l in open(ROOT / f"experiments/hichunk/out/ctx_HC200AM_{tag}_{B}.jsonl")]
        hc = np.array(BR.erec(ds, qas, [hl[i]["context"].replace(". ", ".") for i in qi])); d_ = er - hc
        bs = d_[rng.integers(0, len(d_), (5000, len(d_)))].mean(1)
        r[f"@{B}"] = 100 * float(er.mean()); r[f"HC@{B}"] = 100 * float(hc.mean())
        r[f"diff@{B}"] = [100 * float(d_.mean()), 100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))]
        if ds == "hicbench" and B == 4096:
            for cl, mm in T.items():
                r[f"@4096_{cl}"] = 100 * float(er[mm].mean())
    (OUT / f"toc_clean_{ds}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
    log(f"{ds} 정리판: " + " | ".join(f"{B}: {r[f'@{B}']:.1f} (HC {r[f'HC@{B}']:.1f}, 차 {r[f'diff@{B}'][0]:+.1f} [{r[f'diff@{B}'][1]:+.1f},{r[f'diff@{B}'][2]:+.1f}])" for B in P2.BUDGETS)
        + (f" | T1 {r['@4096_T1']:.1f} T2 {r['@4096_T2']:.1f}" if ds == "hicbench" else ""))
    log("ALLDONE")


if __name__ == "__main__":
    main()
