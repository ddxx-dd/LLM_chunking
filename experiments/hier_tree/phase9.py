"""9단계(2026-11-19): "각 문단은 더 닮은 쪽 덩어리에 속한다" — 경계 다듬기 + 작은 덩어리 합치지 않기.
  base    가장 단순한 형태(코사인 kNN 10 그래프 + 구조 엔트로피 재귀, 잎 = 상한 이하 가장 큰 칸, 평균 220 맞춤)
  refine  base 잎의 경계를 다듬음: 경계 양 끝 문단을 앞/뒤 잎 중심(토큰 가중 평균 벡터) 중 더 비슷한 쪽으로, 수렴까지(최대 20회, 잎은 최소 1문단, 최대 2θ)
  natural 잎 = 구조 엔트로피가 '스스로 나눈' 덩어리(더 나눠도 이득 없으면 멈춤), 상한 400토큰 넘는 것만 강제로 더 나눔 → 작은 절을 합치지 않음
  natural+refine 둘 다
부모는 모두 같은 구조 엔트로피 트리(잎 위). 제목 지운 HiCBench, 우리 올라가기(δ 0.01). 결과 out/p9.json
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments/candidates")); sys.path.insert(0, str(HERE))
sys.setrecursionlimit(50000)
import cands as K  # noqa: E402
import phase2 as P2  # noqa: E402
import phase8 as P8  # noqa: E402
import quick as Qk  # noqa: E402

OUT, CACHE = P2.OUT, P2.CACHE
log = K.log
CAP = 400


def tree_natural(S, tk):
    """더 나눠도 구조 엔트로피 이득이 없고 CAP 이하면 잎. 이득 있으면 계속 나눔. CAP 넘는데 이득 없으면 강제 둘로."""
    n = len(S); nodes = []; c = np.concatenate([[0], np.cumsum(tk)])
    def rec(a, b):
        if b - a == 1:
            nodes.append({"lo": a, "hi": a, "kids": []}); return len(nodes) - 1
        W = P8.graph_fast(S[a:b, a:b], 10)
        parts = P8.se_split_k(W, 2) if False else None
        free = _free_split(W)
        if len(free) == 1:
            if c[b] - c[a] <= CAP:
                nodes.append({"lo": a, "hi": b - 1, "kids": []}); return len(nodes) - 1
            free = Qk.se_split(W)                          # 강제 두 갈래(가장 덜 손해)
        kids = [rec(a + s, a + e) for s, e in free]
        nodes.append({"lo": a, "hi": b - 1, "kids": kids}); return len(nodes) - 1
    return nodes, rec(0, n)


def _free_split(W):
    import phase4 as P4
    return P4.se_split_free(W)


def refine(lv, V, tk, cap):
    lv = [list(x) for x in lv]; w = tk.astype(float)
    cen = lambda a, b: (V[a:b + 1] * w[a:b + 1, None]).sum(0)  # noqa: E731
    size = lambda a, b: w[a:b + 1].sum()  # noqa: E731
    for _ in range(20):
        moved = False
        for k in range(len(lv) - 1):
            A, B = lv[k], lv[k + 1]
            u = A[1]                                       # A의 끝 문단 → B?
            if A[1] > A[0] and size(B[0], B[1]) + w[u] <= cap:
                ca = cen(A[0], A[1] - 1); cb = cen(B[0], B[1])
                if V[u] @ cb / np.linalg.norm(cb) > V[u] @ ca / max(np.linalg.norm(ca), 1e-12):
                    A[1] -= 1; B[0] -= 1; moved = True; continue
            u = B[0]                                       # B의 첫 문단 → A?
            if B[1] > B[0] and size(A[0], A[1]) + w[u] <= cap:
                ca = cen(A[0], A[1]); cb = cen(B[0] + 1, B[1])
                if V[u] @ ca / np.linalg.norm(ca) > V[u] @ cb / max(np.linalg.norm(cb), 1e-12):
                    A[1] += 1; B[0] += 1; moved = True
        if not moved:
            break
    return [tuple(x) for x in lv]


def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode, make_token_counter
    from rag import chunks as C
    from bench import data as D, retrieval as BR
    import nohead as N
    variants = sys.argv[1].split(",")
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    enc = make_encode(load_embedder()); count = make_token_counter(); memo = C.memo_encode(enc)
    ds = "hicbench"; docs0, qas = D.load(ds)
    texts_all, gold, units = pickle.loads((CACHE / f"p2_{ds}_nohead.pkl").read_bytes())
    Q = memo([q["input"].lower() for q in qas])
    T = {cl: np.array([cl in (q.get("all_classes") or []) for q in qas]) for cl in ("T1", "T2")}
    res = {}
    for var in variants:
        t0 = time.time(); trees = {}
        for d in sorted(units):
            us, V, hl = units[d]
            if not us:
                continue
            V = V.astype(np.float64); S = Qk.sims(V, "raw"); tk = np.array([u["tok"] for u in us])
            nodes, root = tree_natural(S, tk) if var.startswith(("natural", "natcut")) else P8.tree_scaled(S, "base")
            trees[d] = (us, nodes, root, tk, V)
        if var.startswith("natural"):
            th = 0
        elif var.startswith("natcut"):                     # 자연 트리에서 같은 부모 안에서만 합쳐 목표 크기(natcut220 → 평균 220)로
            tgt = float(var.split("+")[0][6:])
            th, _ = K.match_theta([(n_, r_, t_) for _, n_, r_, t_, _ in trees.values()], tgt)
        else:
            th, _ = K.match_theta([(n_, r_, t_) for _, n_, r_, t_, _ in trees.values()], P2.TARGET)
        per = {}; first = tot = 0
        for d, (us, nodes, root, tk, V) in trees.items():
            lv, inner = K.cut(nodes, root, tk, th)
            if var.endswith("refine"):
                lv = refine(lv, V, tk, 2 * max(th, CAP))
            per[d] = (us, lv, inner)
            st = {u["main"][0]: i for i, u in enumerate(us)}; gh = {st[a] for a in gold[d] if a in st}
            ls = {a for a, _ in lv}; first += len(gh & ls); tot += len(gh)
        f, texts = K.make_forest(texts_all, per, memo, llama)
        assert K.check_forest(f) == 0
        lt = np.array(count(texts))
        r = {"leaves": f.n, "leaf_tok_mean": float(lt.mean()), "leaf_tok_median": float(np.median(lt)), "inner": len(f.nodes) - f.n,
             "head_at_leaf_start": 100 * first / max(tot, 1), "build_s": time.time() - t0}
        log(f"{var}: 잎 {f.n:,}(평균 {lt.mean():.0f}·중앙 {np.median(lt):.0f}), 제목 줄이 잎 맨 앞 {r['head_at_leaf_start']:.0f}%, 위 칸 {r['inner']:,}")
        chunks = {}
        for i in range(f.n):
            chunks.setdefault(f.docs[i], []).append({"text": texts[i]})
        for B in P2.BUDGETS:
            r[f"flat@{B}"] = 100 * float(np.mean(BR.erec(ds, qas, BR.flat_contexts(chunks, qas, Q, memo, llama, B))))
            er = np.array(BR.erec(ds, qas, BR.climb_contexts(f, texts, texts_all, qas, Q, P2.DELTA, None, llama, B)[0]))
            r[f"climb@{B}"] = 100 * float(er.mean()); np.save(OUT / f"erec9_{var}_{B}.npy", er)
            if B == 4096:
                for cl, m in T.items():
                    r[f"climb@4096_{cl}"] = 100 * float(er[m].mean())
        res[var] = r
        (OUT / f"p9_{'_'.join(variants).replace('+', '')}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        log(f"{var}: " + ", ".join(f"{k} {v:.1f}" for k, v in r.items() if "@" in k))
    log("ALLDONE")


if __name__ == "__main__":
    main()
