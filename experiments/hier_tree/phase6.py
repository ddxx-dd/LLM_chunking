"""6단계(2026-11-19): "쪼개서 찾고, 합쳐서 쌓는다" — 잎 = 순서 제약 구조 엔트로피(보정 유사도), 부모 = 잎들의 인접 병합.
병합 기준: ward(토큰 가중 Ward, 단위 벡터 평균) / cham(같은 그래프에서 Chameleon식 상대 연결도 × 상대 근접도)
제목이 있으면 병합 제약: 제목 사이 본문 안에서만 먼저 합치고, 제목 계층(장 > 절 > 소절)을 따라 위로(= 기존 통합 계층과 같은 제약).
정리: _lay = 크기 층(θ·4^k)으로 접어 여러 갈래(층이 같은 칸은 부모에 흡수). 잎은 모든 변형에서 같다.
사용: python phase6.py hicbench <headed|nohead> <ward,ward_lay,cham,cham_lay>   결과 out/p6_<데이터셋>_<모드>.json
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
import nohead as N  # noqa: E402
import phase2 as P2  # noqa: E402
import quick as Qk  # noqa: E402

OUT, CACHE = P2.OUT, P2.CACHE
log = K.log


def merge_leaves(lv, V, tk, PW, crit, nodes):
    """잎 구간 목록 lv(단위 [lo,hi]) → 인접 병합 이진 트리 노드를 nodes에 추가하고 뿌리 번호 반환."""
    ids = []
    for lo, hi in lv:
        nodes.append({"lo": lo, "hi": hi, "kids": []}); ids.append(len(nodes) - 1)
    if len(ids) == 1:
        return ids[0]
    if crit == "ward":
        M = [float(tk[lo:hi + 1].sum()) for lo, hi in lv]; S = [V[lo:hi + 1].T @ tk[lo:hi + 1].astype(float) for lo, hi in lv]
        def cost(i, j):
            sse = lambda m, s: m - float(s @ s) / m  # noqa: E731
            return sse(M[i] + M[j], S[i] + S[j]) - sse(M[i], S[i]) - sse(M[j], S[j])
    else:
        rng = [(lo, hi + 1) for lo, hi in lv]
        def cost(i, j):                                  # Chameleon: 상대 연결도 × 상대 근접도(클수록 합침 → 음수 비용)
            (a, b), (c, e) = rng[i], rng[j]
            cut = Qk.block(PW, a, b, c, e)
            ia, ib = Qk.block(PW, a, b, a, b) / 2, Qk.block(PW, c, e, c, e) / 2
            na, nb = b - a, e - c
            ri = cut / max((ia + ib) / 2, 1e-9)
            ea = ia / max(na * (na - 1) / 2, 1); eb = ib / max(nb * (nb - 1) / 2, 1)
            rc = (cut / (na * nb)) / max((na * ea + nb * eb) / (na + nb), 1e-9)
            return -(ri * rc)
    cl = list(range(len(ids))); key = list(ids)
    c = [cost(cl[k], cl[k + 1]) for k in range(len(cl) - 1)]
    while len(cl) > 1:
        k = int(np.argmin(c)); i, j = cl[k], cl[k + 1]
        nodes.append({"lo": nodes[key[i]]["lo"], "hi": nodes[key[j]]["hi"], "kids": [key[i], key[j]]}); v = len(nodes) - 1
        if crit == "ward":
            M.append(M[i] + M[j]); S.append(S[i] + S[j])
        else:
            rng.append((rng[i][0], rng[j][1]))
        key.append(v); cl[k:k + 2] = [len(key) - 1]; del c[k]
        if k > 0:
            c[k - 1] = cost(cl[k - 1], cl[k])
        if k < len(cl) - 1:
            c[k] = cost(cl[k], cl[k + 1])
    return key[cl[0]]


def build(lv, V, tk, hl, PW, crit, headed):
    nodes = []
    n = len(tk)
    if not headed or not (hl > 0).any():
        return nodes, merge_leaves(lv, V, tk, PW, crit, nodes)
    ls = {lo for lo, _ in lv}
    heads = [j for j in range(n) if hl[j] > 0 and j in ls]        # 잎 안에 묻힌 작은 제목은 무시(잎은 바꾸지 않음)
    starts = sorted(set([0] + heads)); ends = starts[1:] + [n]
    body = {}
    for a, b in zip(starts, ends):
        sub = [x for x in lv if x[0] >= a and x[1] < b]
        assert sub and sub[0][0] == a and sub[-1][1] == b - 1, "잎이 제목 본문을 넘음"
        body[a] = merge_leaves(sub, V, tk, PW, crit, nodes)
    def hb(i_from, i_to, end):
        out, i = [], i_from
        while i < i_to:
            j = heads[i]; k = i + 1
            while k < i_to and hl[heads[k]] > hl[j]:
                k += 1
            e = heads[k] if k < i_to else end
            kids = [body[j]] + hb(i + 1, k, e)
            if len(kids) == 1:
                out.append(kids[0])
            else:
                nodes.append({"lo": j, "hi": e - 1, "kids": kids}); out.append(len(nodes) - 1)
            i = k
        return out
    top = ([body[0]] if 0 not in heads else []) + hb(0, len(heads), n)
    if len(top) == 1:
        return nodes, top[0]
    nodes.append({"lo": 0, "hi": n - 1, "kids": top}); return nodes, len(nodes) - 1


def layer_keep(nodes, root, tk, th):
    """크기 층 정리(잎 보존판): 잎(자식 없음)은 층 0, 안쪽 칸은 층 max(1, ⌈log4(크기/θ)⌉). 부모와 층이 같은 안쪽 칸은 부모에 흡수."""
    import math
    c = np.concatenate([[0], np.cumsum(tk)])
    def L(v):
        if not nodes[v]["kids"]:
            return 0
        t = c[nodes[v]["hi"] + 1] - c[nodes[v]["lo"]]
        return max(1, math.ceil(math.log(max(t, 1) / th, 4))) if t > th else 1
    new = []
    def tops(v, lp):
        if L(v) < lp or not nodes[v]["kids"]:
            return [keep(v)]
        return [x for k in nodes[v]["kids"] for x in tops(k, lp)]
    def keep(v):
        if not nodes[v]["kids"]:
            new.append({"lo": nodes[v]["lo"], "hi": nodes[v]["hi"], "kids": []}); return len(new) - 1
        ks = [x for k in nodes[v]["kids"] for x in tops(k, L(v))]
        new.append({"lo": nodes[v]["lo"], "hi": nodes[v]["hi"], "kids": ks}); return len(new) - 1
    r = keep(root)
    return new, r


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
    headed = mode == "headed"
    # 공통 잎: sentropy:corr (phase3과 같은 잎)
    trees, info = {}, {}
    for d in sorted(units):
        us, V, hl = units[d]
        if not us:
            continue
        V = V.astype(np.float64); S = P2.sims2(V, None, "corr"); tk = np.array([u["tok"] for u in us])
        nodes, root = P2.headed_tree("sentropy", S, tk, V, np.asarray(hl), None) if headed else P2.body_tree("sentropy", S, tk, V, None)
        trees[d] = (us, nodes, root, tk); info[d] = (V, tk, np.asarray(hl), Qk.pref2(Qk.graph(S)))
    th, _ = K.match_theta([(n_, r_, t_) for _, n_, r_, t_ in trees.values()], P2.TARGET)
    leaves = {d: K.cut(nodes, root, tk, th)[0] for d, (us, nodes, root, tk) in trees.items()}
    log(f"{ds} {mode}: 공통 잎 상한 {th}, 잎 {sum(len(x) for x in leaves.values()):,}")
    Q = memo([q["input"].lower() for q in qas])
    rp = OUT / f"p6_{ds}_{mode}.json"; res = json.loads(rp.read_text()) if rp.exists() else {}
    for var in variants:
        if "climb@1024" in res.get(var, {}):
            continue
        t0 = time.time(); crit = var.split("_")[0]; per = {}
        for d in leaves:
            V, tk, hl, PW = info[d]; us = trees[d][0]
            nodes, root = build(leaves[d], V, tk, hl, PW, crit, headed)
            if var.endswith("_lay"):
                nodes, root = layer_keep(nodes, root, tk, th)
            lv, inner = K.cut(nodes, root, tk, 0)         # 지정한 잎(자식 없는 칸)만 잎
            assert lv == leaves[d], f"{d}: 잎이 바뀜"
            per[d] = (us, lv, inner)
        f, texts = K.make_forest(texts_all, per, memo, llama)
        assert K.check_forest(f) == 0
        r = {"cut": int(th), "leaves": f.n, "inner": len(f.nodes) - f.n, "build_s": time.time() - t0}
        log(f"{ds} {mode} {var}: 잎 {f.n:,}, 위 칸 {r['inner']:,}, {r['build_s']:.0f}s")
        for B in P2.BUDGETS:
            er = np.array(BR.erec(ds, qas, BR.climb_contexts(f, texts, texts_all, qas, Q, P2.DELTA, None, llama, B)[0]))
            r[f"climb@{B}"] = 100 * float(er.mean()); np.save(OUT / f"erec6_{ds}_{mode}_{var}_{B}.npy", er)
        res[var] = r; rp.write_text(json.dumps(res, ensure_ascii=False, indent=1))
        log(f"{ds} {mode} {var}: " + ", ".join(f"{k} {v:.1f}" for k, v in r.items() if "@" in k))
    log("ALLDONE")


if __name__ == "__main__":
    main()
