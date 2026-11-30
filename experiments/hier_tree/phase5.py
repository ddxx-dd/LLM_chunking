"""5단계(2026-11-19): 한 그래프 + 순서 제약 구조 엔트로피 하나로 잎과 모든 부모를 만든다.
그래프(문단 = 점):
  의미 간선   quick.graph(보정 코사인 kNN 10 + 이웃 간선)
  이웃 간선   제목이 시작하는 경계(수준 l)를 넘는 이웃 간선은 × (l−1)/L (L = 문서 최대 수준; 최상위 제목은 0 = 의미 간선만 넘음)
  같은 절 간선 모든 수준의 절(크기 m) 안 모든 쌍에 w = (문서 평균 의미 차수)/(L·(m−1)) → 깊은 절을 함께 쓸수록 누적되어 강해짐(파라미터 없음)
트리: 위에서부터 연속 구간 구조 엔트로피 최소 분할(동적계획 정확해) 재귀(quick.se_split), 잎 = 상한 이하 가장 큰 칸(평균 220 맞춤), 부모 = 나누며 생긴 칸 그대로.
변형: unified(의미+구조) / structonly(구조 간선 + 이웃만) ; 제목 지운 판은 구조 간선이 없어 의미만(= 기존 sentropy 자체 트리).
사용: python phase5.py hicbench <headed|nohead> <unified,structonly>   결과 out/p5_<데이터셋>_<모드>.json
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
import quick as Qk  # noqa: E402

OUT, CACHE = P2.OUT, P2.CACHE
log = K.log


def struct_graph(S, hl, variant):
    n = len(S)
    Wsem = Qk.graph(S)
    if n < 2 or not (hl > 0).any():
        return Wsem
    L = int(hl.max()); anc = []; stack = []
    for j in range(n):
        if hl[j] > 0:
            while stack and stack[-1][0] >= hl[j]:
                stack.pop()
            stack.append((int(hl[j]), j))
        anc.append([h for _, h in stack])                   # 단위 j가 속한 모든 제목(위 → 아래)
    W = Wsem.copy() if variant == "unified" else np.zeros_like(Wsem)
    if variant == "structonly":
        for i in range(n - 1):
            W[i, i + 1] = W[i + 1, i] = Wsem[i, i + 1]
    for j in range(1, n):                                  # 제목 경계를 넘는 이웃 간선 약화
        if hl[j] > 0:
            f = (hl[j] - 1) / L
            W[j - 1, j] *= f; W[j, j - 1] *= f
    dbar = Wsem.sum(1).mean()
    members = {}
    for j, a in enumerate(anc):
        for h in a:
            members.setdefault(h, []).append(j)
    for h, idx in members.items():                         # 모든 수준의 절: 함께 속한 절이 깊을수록 간선이 누적되어 강해짐
        idx = np.array(idx); m = len(idx)
        if m < 2:
            continue
        w = dbar / (L * (m - 1))                            # 수준마다 문단당 구조 간선 합 = 평균 의미 차수 / L
        blk = W[np.ix_(idx, idx)] + w; np.fill_diagonal(blk, 0.0); W[np.ix_(idx, idx)] = blk
    return W


def tree_from_W(W):
    n = len(W); nodes = []
    def rec(a, b):
        if b - a == 1:
            nodes.append({"lo": a, "hi": a, "kids": []}); return len(nodes) - 1
        parts = Qk.se_split(W[a:b, a:b])
        if len(parts) == 1:                                  # 간선이 전혀 없는 구간(부피 0): 가운데서 둘로
            h = (b - a) // 2; parts = [(0, h), (h, b - a)]
        kids = [rec(a + s, a + e) for s, e in parts]
        nodes.append({"lo": a, "hi": b - 1, "kids": kids}); return len(nodes) - 1
    return nodes, rec(0, n)


def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode, make_token_counter
    from rag import chunks as C
    from bench import data as D, retrieval as BR
    ds, mode, variants = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    enc = make_encode(load_embedder()); count = make_token_counter(); memo = C.memo_encode(enc)
    docs0, qas = D.load(ds)
    texts_all, gold, units = pickle.loads((CACHE / f"p2_{ds}_{mode}.pkl").read_bytes())
    Q = memo([q["input"].lower() for q in qas])
    rp = OUT / f"p5_{ds}_{mode}.json"; res = json.loads(rp.read_text()) if rp.exists() else {}
    for var in variants:
        if "climb@1024" in res.get(var, {}):
            continue
        t0 = time.time(); trees = {}
        for d in sorted(units):
            us, V, hl = units[d]
            if not us:
                continue
            S = Qk.sims(V.astype(np.float64), "corr"); tk = np.array([u["tok"] for u in us])
            nodes, root = tree_from_W(struct_graph(S, np.asarray(hl), var))
            trees[d] = (us, nodes, root, tk)
        th, _ = K.match_theta([(n_, r_, t_) for _, n_, r_, t_ in trees.values()], P2.TARGET)
        per = {}
        for d, (us, nodes, root, tk) in trees.items():
            lv, inner = K.cut(nodes, root, tk, th); per[d] = (us, lv, inner)
        f, texts = K.make_forest(texts_all, per, memo, llama)
        assert K.check_forest(f) == 0
        lt = np.array(count(texts))
        r = {"cut": int(th), "leaves": f.n, "inner": len(f.nodes) - f.n, "leaf_tok_mean": float(lt.mean()), "leaf_tok_median": float(np.median(lt)), "build_s": time.time() - t0}
        log(f"{ds} {mode} {var}: 잎 {f.n:,}(평균 {lt.mean():.0f}·중앙 {np.median(lt):.0f}), 위 칸 {r['inner']:,}, {r['build_s']:.0f}s")
        chunks = {}
        for i in range(f.n):
            chunks.setdefault(f.docs[i], []).append({"text": texts[i]})
        for B in P2.BUDGETS:
            r[f"flat@{B}"] = 100 * float(np.mean(BR.erec(ds, qas, BR.flat_contexts(chunks, qas, Q, memo, llama, B))))
            er = np.array(BR.erec(ds, qas, BR.climb_contexts(f, texts, texts_all, qas, Q, P2.DELTA, None, llama, B)[0]))
            r[f"climb@{B}"] = 100 * float(er.mean()); np.save(OUT / f"erec5_{ds}_{mode}_{var}_{B}.npy", er)
        res[var] = r; rp.write_text(json.dumps(res, ensure_ascii=False, indent=1))
        log(f"{ds} {mode} {var}: " + ", ".join(f"{k} {v:.1f}" for k, v in r.items() if "@" in k))
    log("ALLDONE")


if __name__ == "__main__":
    main()
