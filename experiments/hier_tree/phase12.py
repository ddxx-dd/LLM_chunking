"""12단계(2026-11-19): 의미 목차 트리 조합 비교 — 레퍼런스 문서(제목 지운 HiCBench 개발 20편)만.
트리 만들기(위에서 아래로): 칸을 나눔 → 방금 생긴 경계를 바로 다듬음(경계 문단을 더 닮은 쪽으로) → 각 칸 안에서 반복(문단 하나까지)
  나누는 기준  sent  = 코사인 kNN(10) 그래프의 순서 제약 구조 엔트로피
               topic = 칸 안 문단(문서 평균 뺀 벡터)을 위치 무관 Ward 군집 → 같은 주제 연속 구간(한 문단 끼어듦 흡수)
  나누는 개수  min   = sent: 엔트로피 최소 / topic: 실루엣 최대
               knee  = sent: 엔트로피–개수 곡선의 꺾이는 점 / topic: 병합 거리 가장 큰 도약(가장 굵은 단위)
  공통: 잎 = 평균 180토큰이 되는 높이에서 자름, 50토큰 미만 잎은 더 닮은 이웃에 합침, 부모 = 트리 칸
기준 base = 현재 최선(sent/min, 잎에서만 다듬기)
평가: ① 검색 — 이 20편에 달린 질문, 우리 올라가기 δ ∈ {0.01, 0.02, 0.03}, 예산 4k·2k·1k(HiChunk+AM 같은 질문)
      ② 트리 품질 — 실제 목차(지운 '#') 대비: 모든 칸 경계 F1(±1 문단), 첫 분할 vs 최상위 제목 F1(±1), L-measure(삼중항 계층 일치, 정밀·재현 조화평균)
      ③ 레퍼런스 5편 트리 출력(1 / 1.1 / 1.1.1, 첫 줄 + ★실제 제목) → out/p12_view.md
결과 out/p12.json, out/p12.md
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
import phase10 as P10  # noqa: E402
import phase2 as P2  # noqa: E402
import phase8 as P8  # noqa: E402
import phase9 as P9  # noqa: E402
import quick as Qk  # noqa: E402
import semtoc2 as S2  # noqa: E402

OUT = P2.OUT
log = K.log
REFS = ("278_law", "235_finance", "356_manual", "13_academic", "124_administration")


def split_parts(S, Xc, tk, a, b, crit, cnt):
    m = b - a
    if crit == "sent":
        W = P8.graph_fast(S[a:b, a:b], 10)
        parts = Qk.se_split(W) if cnt == "min" else P8.se_split_adapt(W)
    else:
        if m < 4:
            parts = [(0, m)]
        else:
            from scipy.cluster.hierarchy import linkage
            X = Xc[a:b]; Z = linkage(X, method="ward")
            r = S2.choose_k(Z, X, "sil" if cnt == "min" else "gap", 2, 12)
            if r:
                st = S2.runs(r[1], X, tk[a:b], "1"); parts = [(s, (st[i + 1] if i + 1 < len(st) else m)) for i, s in enumerate(st)]
            else:
                parts = [(0, m)]
        if len(parts) == 1:
            parts = Qk.se_split(P8.graph_fast(S[a:b, a:b], 10))   # 주제로 안 갈리면 구조 엔트로피 강제 두 갈래
    if len(parts) == 1:
        h = m // 2; parts = [(0, h), (h, m)]
    return [(a + s, a + e) for s, e in parts]


def build_tree(S, V, tk, crit, cnt, refine_all):
    n = len(S); nodes = []; Xc = S2.feats(V, "cent")
    def rec(a, b):
        if b - a == 1:
            nodes.append({"lo": a, "hi": a, "kids": []}); return len(nodes) - 1
        parts = split_parts(S, Xc, tk, a, b, crit, cnt)
        if refine_all and len(parts) > 1:
            lv = P9.refine([(s, e - 1) for s, e in parts], V, tk, 10 ** 9)
            parts = [(s, e + 1) for s, e in lv if e >= s]
        kids = [rec(s, e) for s, e in parts]
        nodes.append({"lo": a, "hi": b - 1, "kids": kids}); return len(nodes) - 1
    return nodes, rec(0, n)


def gold_info(text0, us):
    import nohead as N
    _, g = N.strip_heads(text0); st = {u["main"][0]: i for i, u in enumerate(us)}
    heads = sorted((st[a], l) for a, _, l in g if a in st)
    top = min([l for _, l in heads], default=1)
    anc, stack, j = [], [], 0                                # 단위마다 속한 제목 조상(목차 경로)
    hd = dict(heads)
    for i in range(len(us)):
        if i in hd:
            while stack and stack[-1][0] >= hd[i]:
                stack.pop()
            stack.append((hd[i], i))
        anc.append(tuple(h for _, h in stack))
    return [i for i, _ in heads], [i for i, l in heads if l == top], anc


def tree_anc(nodes, root, n):
    par = {}
    for v, nd in enumerate(nodes):
        for k in nd["kids"]:
            par[k] = v
    leaf_of = {}
    for v, nd in enumerate(nodes):
        if not nd["kids"]:
            for i in range(nd["lo"], nd["hi"] + 1):
                leaf_of[i] = v
    anc = []
    for i in range(n):
        path, v = [], leaf_of[i]
        while v in par:
            v = par[v]; path.append(v)
        anc.append(tuple(reversed(path)))
    return anc


def lmeasure(anc_t, anc_g, rng, n_trip=3000):
    n = len(anc_t)
    if n < 3:
        return float("nan")
    def meet(a, i, j):
        k = 0
        for x, y in zip(a[i], a[j]):
            if x != y:
                break
            k += 1
        return k
    agree = tot_g = tot_t = 0
    for _ in range(n_trip):
        i, j, k = rng.integers(0, n, 3)
        if len({i, j, k}) < 3:
            continue
        g1, g2 = meet(anc_g, i, j), meet(anc_g, i, k); t1, t2 = meet(anc_t, i, j), meet(anc_t, i, k)
        if g1 != g2:
            tot_g += 1; agree += (t1 > t2) == (g1 > g2) and t1 != t2
        if t1 != t2:
            tot_t += 1
    r = agree / max(tot_g, 1); p = agree / max(tot_t, 1)
    return 200 * p * r / max(p + r, 1e-9)


def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode, make_token_counter
    from rag import chunks as C
    from bench import data as D, retrieval as BR
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    enc = make_encode(load_embedder()); count = make_token_counter(); memo = C.memo_encode(enc)
    docs0, qas_all = D.load("hicbench")
    texts_all, gold, units = pickle.loads((P2.CACHE / "p2_hicbench_nohead.pkl").read_bytes())
    dev = sorted(units)[::6][:20]
    qas = [q for q in qas_all if q["_id"] in dev]; qidx = [i for i, q in enumerate(qas_all) if q["_id"] in dev]
    Q = memo([q["input"].lower() for q in qas])
    T = {cl: np.array([cl in (q.get("all_classes") or []) for q in qas]) for cl in ("T1", "T2")}
    U = {d: (units[d][0], units[d][1].astype(np.float64), np.array([u["tok"] for u in units[d][0]])) for d in dev}
    G = {d: gold_info(docs0[d], U[d][0]) for d in dev}
    rng = np.random.default_rng(0)
    configs = [("base", "sent", "min", False), ("sent_min", "sent", "min", True), ("sent_knee", "sent", "knee", True),
               ("topic_min", "topic", "min", True), ("topic_knee", "topic", "knee", True)]
    res, views = {}, {}
    for name, crit, cnt, ra in configs:
        t0 = time.time()
        trees = {d: (U[d][0], *build_tree(Qk.sims(U[d][1], "raw"), U[d][1], U[d][2], crit, cnt, ra), U[d][2]) for d in dev}
        th, _ = K.match_theta([(n, r, t) for _, n, r, t in trees.values()], P10.TARGET)
        per, q_all, q_top, lm, depth, nch = {}, np.zeros(4), np.zeros(4), [], [], []
        for d, (us, nodes, root, tk) in trees.items():
            steps = {"refine", "min"}
            lv = P10.leaves_of(nodes, root, tk, th, U[d][1], steps); inner = P10.parents_for(nodes, root, lv)
            per[d] = (us, lv, inner)
            # 품질: 잎 위 칸 경계(잎 경계 포함)·첫 분할·L-measure — 트리를 잎 + 위 칸으로 다시 구성해 계산
            tnodes = [{"lo": a, "hi": b, "kids": []} for a, b in lv]
            for ch in inner:
                ks = [r[1] if r[0] == "L" else len(lv) + r[1] for r in ch]
                tnodes.append({"lo": tnodes[ks[0]]["lo"], "hi": tnodes[ks[-1]]["hi"], "kids": ks})
            troot = len(tnodes) - 1 if inner else 0
            bounds = sorted({nd["lo"] for nd in tnodes if nd["lo"] > 0})
            tops = [tnodes[k]["lo"] for k in tnodes[troot]["kids"]] if tnodes[troot]["kids"] else []
            ga, gt, anc_g = G[d]
            q_all += S2.prf(bounds, ga, 1); q_top += S2.prf(tops, gt, 1)
            lm.append(lmeasure(tree_anc(tnodes, troot, len(us)), anc_g, rng))
            depth.append(max(len(x) for x in tree_anc(tnodes, troot, len(us)))); nch.append(len(tnodes[troot]["kids"]))
            if d.startswith(REFS):
                views[(name, d)] = (tnodes, troot, lv)
        f, texts = K.make_forest(texts_all, per, memo, llama)
        assert K.check_forest(f) == 0
        lt = np.array(count(texts))
        def f1(a):
            p = a[0] / max(a[1], 1); r = a[3] / max(a[2], 1); return 200 * p * r / max(p + r, 1e-9)
        r = {"leaves": f.n, "leaf_mean": float(lt.mean()), "inner": len(f.nodes) - f.n, "depth": float(np.mean(depth)), "root_children": float(np.mean(nch)),
             "F1_all_pm1": f1(q_all), "F1_top_pm1": f1(q_top), "Lmeasure": float(np.nanmean(lm))}
        for dl in (0.01, 0.02, 0.03):
            for B in P2.BUDGETS:
                er = np.array(BR.erec("hicbench", qas, BR.climb_contexts(f, texts, texts_all, qas, Q, dl, None, llama, B)[0]))
                r[f"d{dl}@{B}"] = 100 * float(er.mean())
                if B == 4096:
                    for cl, m in T.items():
                        r[f"d{dl}@4096_{cl}"] = 100 * float(er[m].mean())
        res[name] = r; (OUT / "p12.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        log(f"{name}: " + ", ".join(f"{k} {v:.1f}" for k, v in r.items()) + f" ({time.time() - t0:.0f}s)")
    # HiChunk: 같은 20편·같은 질문
    recs = {json.loads(l)["doc"]: json.loads(l) for l in open(ROOT / "experiments/hichunk/out/splits_hicbench.jsonl")}
    hq_all, hq_top, hlm, hdep, hnch = np.zeros(4), np.zeros(4), [], [], []
    for d in dev:
        us = U[d][0]; t = texts_all[d]; starts = np.array([u["main"][0] for u in us]); pos, hb = 0, []
        for txt, lvl in recs[d]["splits"]:
            key = txt.strip()[:40]
            if not key:
                continue
            k = t.find(key, max(0, pos - 5))
            if k < 0:
                continue
            pos = k + 1; hb.append((int(np.searchsorted(starts, k, side="right") - 1), int(lvl)))
        hb = sorted({u: l for u, l in hb}.items())
        anc, stack = [], []
        hd = dict(hb)
        for i in range(len(us)):
            if i in hd:
                while stack and stack[-1][0] >= hd[i]:
                    stack.pop()
                stack.append((hd[i], i))
            anc.append(tuple(h for _, h in stack))
        ga, gt, anc_g = G[d]
        hq_all += S2.prf([u for u, _ in hb if u > 0], ga, 1)
        top = min([l for _, l in hb], default=1); hq_top += S2.prf([u for u, l in hb if l == top and u > 0], gt, 1)
        hlm.append(lmeasure(anc, anc_g, rng)); hdep.append(max(len(x) for x in anc)); hnch.append(sum(1 for _, l in hb if l == top))
    def f1(a):
        p = a[0] / max(a[1], 1); r = a[3] / max(a[2], 1); return 200 * p * r / max(p + r, 1e-9)
    hr = {"depth": float(np.mean(hdep)), "root_children": float(np.mean(hnch)), "F1_all_pm1": f1(hq_all), "F1_top_pm1": f1(hq_top), "Lmeasure": float(np.nanmean(hlm))}
    for B in P2.BUDGETS:
        er = np.array([json.loads(l)["erec"] for l in open(ROOT / f"experiments/hichunk/out/ctx_HC200AM_hicbench_{B}.jsonl")])[qidx]
        hr[f"AM@{B}"] = 100 * float(er.mean())
        if B == 4096:
            for cl, m in T.items():
                hr[f"AM@4096_{cl}"] = 100 * float(er[m].mean())
    res["HiChunk"] = hr; (OUT / "p12.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    log("HiChunk: " + ", ".join(f"{k} {v:.1f}" for k, v in hr.items()))
    # 레퍼런스 트리 출력
    L = ["# 의미 목차 트리 — 레퍼런스 5편(제목 지운 입력). ★n = 실제 제목(수준 n)\n"]
    for (name, d), (tnodes, troot, lv) in views.items():
        if name not in ("base", "sent_knee", "topic_knee"):
            continue
        us = U[d][0]; t = texts_all[d]; st = [u["main"][0] for u in us]; tk = U[d][2]
        import nohead as N
        _, g = N.strip_heads(docs0[d]); gl = {a: l for a, _, l in g}
        L.append(f"\n## [{name}] {d[:45]}  (잎 {len(lv)})\n```")
        def show(v, label, dep):
            nd = tnodes[v]; s = st[nd["lo"]]; first = t[s:us[nd["lo"]]["main"][1]].strip().replace("\n", " ")[:50]
            hs = [gl[st[j]] for j in range(nd["lo"], nd["hi"] + 1) if st[j] in gl]
            L.append(f"{'  ' * dep}{label} [{int(tk[nd['lo']:nd['hi'] + 1].sum())}토큰{', 잎' if not nd['kids'] else ''}] {('★' + str(gl[s]) + ' ') if s in gl else ''}{first}"
                     + (f"   (안에 실제 제목 {len(hs)}개)" if hs and not nd['kids'] else ""))
            if nd["kids"] and dep < 3:
                for i, k in enumerate(nd["kids"]):
                    show(k, f"{label}.{i + 1}" if label else f"{i + 1}", dep + 1)
        show(troot, "", 0)
        L.append("```")
    (OUT / "p12_view.md").write_text("\n".join(L), encoding="utf-8")
    log("ALLDONE")


if __name__ == "__main__":
    main()
