"""4단계 확인(2026-11-19): 구조 엔트로피 하나로 잎과 부모를 모두 만든다.
sentropy 트리(제목 있음: 제목 뼈대 + 본문 sentropy)에서 자식이 3개 이상인 칸은, 자식들을 한 점으로 묶은 그래프(가중치 = 블록 합)에
같은 순서 제약 구조 엔트로피 분할을 적용해 중간 칸을 만든다(나누는 게 이득일 때만, 강제 분할 없음). 잎은 바꾸지 않는다
(묶음이 잎 상한 이하면 만들지 않음). 비교: 같은 잎에서 묶기 없음(phase2) / Ward 병합 조립(phase3).
사용: python phase4.py hicbench <nohead|headed> sentropy:corr   결과 out/p4_<데이터셋>_<모드>.json/.md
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


def se_split_free(A):
    """강제 분할 없는 판: 최소 분할이 하나면 그대로 [(0,m)]."""
    m = len(A); d = A.sum(1); vol = d.sum()
    if vol <= 0 or m < 2:
        return [(0, m)]
    P = Qk.pref2(A); D = np.concatenate([[0], np.cumsum(d)])
    dl = np.where(d > 0, d * np.log2(np.maximum(d, 1e-300)), 0.0); DL = np.concatenate([[0], np.cumsum(dl)])
    best = np.full(m + 1, np.inf); best[0] = 0.0; arg = np.zeros(m + 1, np.int32)
    for e in range(1, m + 1):
        s = np.arange(0, e); V = D[e] - D[s]; inn = Qk.block(P, s, e, s, e); g = np.maximum(V - inn, 0.0)
        Vs = np.maximum(V, 1e-300)
        cost = np.where(V > 0, -(g / vol) * np.log2(Vs / vol) - ((DL[e] - DL[s]) - V * np.log2(Vs)) / vol, 0.0)
        vals = best[s] + cost; j = int(np.argmin(vals)); best[e] = vals[j]; arg[e] = s[j]
    out, e = [], m
    while e > 0:
        s = int(arg[e]); out.append((s, e)); e = s
    return out[::-1]


def regroup(nodes, root, W, tk, th):
    c = np.concatenate([[0], np.cumsum(tk)]); new = [dict(nd, kids=list(nd["kids"])) for nd in nodes]
    size = lambda v: c[new[v]["hi"] + 1] - c[new[v]["lo"]]  # noqa: E731
    def fix(v):
        ks = new[v]["kids"]
        for k in ks:
            fix(k)
        if len(ks) < 3:
            return
        A = np.array([[Qk.block(PW, new[a]["lo"], new[a]["hi"] + 1, new[b]["lo"], new[b]["hi"] + 1) for b in ks] for a in ks])
        parts = se_split_free(A)
        if len(parts) <= 1 or len(parts) == len(ks):
            return
        out = []
        for s, e in parts:
            grp = ks[s:e]
            if len(grp) == 1:
                out.append(grp[0]); continue
            new.append({"lo": new[grp[0]]["lo"], "hi": new[grp[-1]]["hi"], "kids": grp}); g = len(new) - 1
            if size(g) <= th:                              # 잎을 바꾸지 않도록: 상한 이하 묶음은 만들지 않음
                new.pop(); out.extend(grp); continue
            fix(g); out.append(g)
        new[v]["kids"] = out
    PW = Qk.pref2(W)
    fix(root)
    return new, root


def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode, make_token_counter
    from rag import chunks as C
    from bench import data as D, retrieval as BR
    ds, mode, cfg = sys.argv[1], sys.argv[2], sys.argv[3]
    algo, sk = cfg.split(":")
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    enc = make_encode(load_embedder()); count = make_token_counter(); memo = C.memo_encode(enc)
    docs0, qas = D.load(ds)
    texts_all, gold, units = pickle.loads((CACHE / f"p2_{ds}_{mode}.pkl").read_bytes())
    t0 = time.time(); trees, Ws = {}, {}
    for d in sorted(units):
        us, V, hl = units[d]
        if not us:
            continue
        S = P2.sims2(V.astype(np.float64), None, sk); tk = np.array([u["tok"] for u in us])
        nodes, root = (P2.headed_tree(algo, S, tk, V.astype(np.float64), hl, None) if mode == "headed"
                       else P2.body_tree(algo, S, tk, V.astype(np.float64), None))
        trees[d] = (us, nodes, root, tk); Ws[d] = Qk.graph(S)
    th, _ = K.match_theta([(n_, r_, t_) for _, n_, r_, t_ in trees.values()], P2.TARGET)
    per, ninner0, ninner1 = {}, 0, 0
    for d, (us, nodes, root, tk) in trees.items():
        lv0, in0 = K.cut(nodes, root, tk, th)
        nodes2, root2 = regroup(nodes, root, Ws[d], tk, th)
        lv, inner = K.cut(nodes2, root2, tk, th)
        assert lv == lv0, f"{d}: 잎이 바뀜"
        ninner0 += len(in0); ninner1 += len(inner); per[d] = (us, lv, inner)
    f, texts = K.make_forest(texts_all, per, memo, llama)
    assert K.check_forest(f) == 0
    lt = np.array(count(texts))
    r = {"cut": int(th), "leaves": f.n, "inner_before": ninner0, "inner": len(f.nodes) - f.n, "leaf_tok_mean": float(lt.mean()), "build_s": time.time() - t0}
    log(f"{ds} {mode} {cfg} 묶기: 잎 {f.n:,}(평균 {lt.mean():.0f}), 위 칸 {ninner0:,} → {r['inner']:,}, {r['build_s']:.0f}s")
    Q = memo([q["input"].lower() for q in qas])
    for B in P2.BUDGETS:
        er = np.array(BR.erec(ds, qas, BR.climb_contexts(f, texts, texts_all, qas, Q, P2.DELTA, None, llama, B)[0]))
        r[f"climb@{B}"] = 100 * float(er.mean()); np.save(OUT / f"erec4_{ds}_{mode}_{algo}_{sk}_{B}.npy", er)
    (OUT / f"p4_{ds}_{mode}.json").write_text(json.dumps({cfg: r}, ensure_ascii=False, indent=1))
    log(f"{ds} {mode} {cfg}: " + ", ".join(f"{k} {v:.1f}" for k, v in r.items() if "@" in k))
    log("ALLDONE")


if __name__ == "__main__":
    main()
