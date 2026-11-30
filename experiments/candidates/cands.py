"""새 청킹 알고리즘 후보 한꺼번에 비교(experiments 전용, 2026-11-18).

공통 조건(구조 만드는 방식만 다르게):
  단위   = section_struct.struct_units(문단, 400토큰 넘는 문단은 줄·문장으로) — 모든 후보 같음
  잎     = 단위 트리에서 상한 이하인 가장 큰 칸. 상한은 후보마다 잎 평균이 current(약 215토큰)와 같아지게 이분 탐색(크기 맞춤),
           struct 기반 기준선은 공식 틀의 크기 맞춤 상한(sizes.json)
  질문 시점 = rag.climb(관련도 δ + 예산 + 넘침, 기회비용 ε 끔) — 모든 후보 같은 규칙, δ ∈ {.01,.02,.03}은 Qasper 검증에서만 고름
  평가 = 공식 틀 ERec(src/bench), 예산 1,024·2,048·4,096, Qasper 검증(튜닝)·시험, HiCBench 전체
후보(손잡이 = 잎 상한 θ 400 하나, 벌점 판만 β 하나 더):
  persist      경계 지속성: 여러 창 크기(1·2·4·8 단위)의 내용 변화 순위 평균 + 제목 증거(수준) 평균 → 강한 경계부터 위에서 나눔(분할 트리)
  persist_c    위에서 제목 증거 뺀 판(내용만)
  clus_cos     이웃 단위 군집(가중 중심 코사인 가장 큰 이웃부터 합침), 제목 무시
  clus_2ph     같은 군집, 합치는 순서만 "제목 없는 경계 먼저 → 낮은 수준 제목 → 높은 수준 제목"(가중치 없이 순서로만)
  louvain      유사도 그래프(이웃 + 문서 안 kNN 5) 모듈성 군집(Louvain 단계 = 계층), 군집을 연속 구간으로 나눔, 제목 무시
  ward_pen     이웃 Ward 합치기 + 제목을 넘을 때 벌점(β = 2 × 문서 초기 ΔSSE 중앙값 × 제목 수준 무게) — 비교용 벌점식
  refine       struct 잎에서 시작해 경계 단위를 더 가까운 쪽 청크로 옮기기 3회 → 통합 계층(지금 방식 트리)
기준: current(지금 StructClimb: Ward 잎 + 통합 계층), struct_tree(struct 잎 + 통합 계층), struct 평면
결과 experiments/candidates/out/{results.json, results.md}
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.setrecursionlimit(20000)
OUT = HERE / "out"
RAW = "--raw" in sys.argv          # 크기 맞추지 않은 원래 판(자르기 상한 400 그대로, struct 상한 400) → results_raw.json
THETA, LAM = 400, 42.1697
BUDGETS = [4096, 2048, 1024]
DELTAS = [0.01, 0.02, 0.03]
SCALES = [1, 2, 4, 8]
log = lambda *a: print(time.strftime("[%H:%M:%S]"), *a, flush=True)  # noqa: E731


# ---------- 단위 ----------

def doc_units(text, srec, count):
    from chunking import section_struct as SS
    us = SS.struct_units(text, srec, count, "en", THETA)
    heads = sorted(srec["headings"], key=lambda h: h["start"])
    lv = SS.levels_of(text, heads) if heads else []
    lvl = {h["start"]: l for h, l in zip(heads, lv)}
    hl = [lvl.get(u["main"][0], 0) if u.get("head") else 0 for u in us]
    return us, np.array(hl)


def unit_vecs(us, enc):
    V = np.asarray(enc([u["text"] for u in us]), dtype=np.float64)
    return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)


# ---------- 단위 트리 만들기(노드 = {lo, hi(포함), kids}) ----------

def tree_divisive(strength, m):
    """경계 강도(길이 m-1, 경계 j = 단위 j-1|j)로 강한 경계부터 나누는 이진 트리."""
    nodes = []
    def build(a, b):                                    # [a, b)
        if b - a == 1:
            nodes.append({"lo": a, "hi": a, "kids": []}); return len(nodes) - 1
        j = a + 1 + int(np.argmax(strength[a:b - 1]))  # 경계 a+1 … b-1 → strength 인덱스 j-1
        l, r = build(a, j), build(j, b)
        nodes.append({"lo": a, "hi": b - 1, "kids": [l, r]}); return len(nodes) - 1
    root = build(0, m)
    return nodes, root


def strength_persist(V, hl, content_only):
    m = len(V)
    if m < 2:
        return np.zeros(0)
    rs = []
    for w in SCALES:
        d = np.zeros(m - 1)
        for j in range(1, m):
            L = V[max(0, j - w):j].mean(0); R = V[j:min(m, j + w)].mean(0)
            d[j - 1] = 1 - L @ R / max(np.linalg.norm(L) * np.linalg.norm(R), 1e-12)
        rs.append((np.argsort(np.argsort(d)) + 1) / len(d))          # 순위 백분위(0~1]
    sc = np.mean(rs, 0)
    if content_only:
        return sc
    lmax = max(int(hl.max()), 1)
    sh = np.array([(lmax + 1 - hl[j]) / lmax if hl[j] > 0 else 0.0 for j in range(1, m)])
    return (sc + sh) / 2


def tree_agglo(V, tok, barrier, linkage, pen=None):
    """이웃 군집 합치기. 고르는 순서 = (barrier 작은 것 먼저, 그다음 비용 작은 것). linkage cos(가중 중심 코사인) | ward(ΔSSE).
    pen(길이 m-1): 경계마다 비용에 더할 값(ward_pen만)."""
    m = len(V)
    nodes = [{"lo": i, "hi": i, "kids": []} for i in range(m)]
    if m == 1:
        return nodes, 0
    M = [float(max(t, 1)) for t in tok]; S = [M[i] * V[i] for i in range(m)]
    cl = list(range(m))                                   # 현재 군집(노드 번호), 원문 순서
    bar = list(barrier[1:]) if barrier is not None else [0] * (m - 1)   # 군집 사이 경계 = 오른쪽 군집 첫 단위의 경계
    pn = list(pen) if pen is not None else [0.0] * (m - 1)
    def cost(a, b, k):
        if linkage == "cos":
            return -float(S[a] @ S[b]) / max(np.linalg.norm(S[a]) * np.linalg.norm(S[b]), 1e-12)
        sse = lambda Mx, Sx: Mx - float(Sx @ Sx) / Mx  # noqa: E731
        return sse(M[a] + M[b], S[a] + S[b]) - sse(M[a], S[a]) - sse(M[b], S[b]) + pn[k]
    c = [cost(cl[k], cl[k + 1], k) for k in range(m - 1)]
    while len(cl) > 1:
        k = min(range(len(c)), key=lambda i: (bar[i], c[i]))
        a, b = cl[k], cl[k + 1]
        nodes.append({"lo": nodes[a]["lo"], "hi": nodes[b]["hi"], "kids": [a, b]}); v = len(nodes) - 1
        M.append(M[a] + M[b]); S.append(S[a] + S[b])
        cl[k:k + 2] = [v]; del bar[k]; del pn[k]; del c[k]
        if k > 0:
            c[k - 1] = cost(cl[k - 1], cl[k], k - 1)
        if k < len(cl) - 1:
            c[k] = cost(cl[k], cl[k + 1], k)
    return nodes, cl[0]


def tree_louvain(V):
    import networkx as nx
    m = len(V)
    nodes = [{"lo": i, "hi": i, "kids": []} for i in range(m)]
    if m < 3:
        if m == 1:
            return nodes, 0
        nodes.append({"lo": 0, "hi": 1, "kids": [0, 1]}); return nodes, 2
    sim = V @ V.T
    G = nx.Graph(); G.add_nodes_from(range(m))
    for i in range(m - 1):
        G.add_edge(i, i + 1, weight=max(float(sim[i, i + 1]), 1e-3))
    for i in range(m):
        for j in np.argsort(-sim[i])[1:6]:
            if sim[i, j] > 0:
                G.add_edge(i, int(j), weight=float(sim[i, j]))
    levels = list(nx.community.louvain_partitions(G, weight="weight", resolution=1.0, seed=0))   # 고운 → 굵은
    def runs(part):                                       # 군집 → 연속 구간들
        lab = np.empty(m, int)
        for ci, com in enumerate(part):
            for u in com:
                lab[u] = ci
        out, s = [], 0
        for i in range(1, m + 1):
            if i == m or lab[i] != lab[s]:
                out.append((s, i - 1)); s = i
        return out
    cur = list(range(m))                                  # 현재 층의 노드(아래부터)
    for part in levels:
        new = []
        for lo, hi in runs(part):
            kids = [x for x in cur if nodes[x]["lo"] >= lo and nodes[x]["hi"] <= hi]
            if len(kids) == 1:
                new.append(kids[0]); continue
            nodes.append({"lo": lo, "hi": hi, "kids": kids}); new.append(len(nodes) - 1)
        cur = new
    if len(cur) > 1:
        nodes.append({"lo": 0, "hi": m - 1, "kids": cur}); cur = [len(nodes) - 1]
    return nodes, cur[0]


# ---------- 단위 트리 → 잎·위 칸 ----------

def cut(nodes, root, tok, theta=THETA):
    """400토큰 이하인 가장 큰 칸 = 잎. 위 칸 = 400 넘는 칸(자식이 하나뿐이면 건너뜀). → (잎 단위 구간, 위 칸 [(잎 lo, 잎 hi, 자식 참조)])."""
    ctok = np.concatenate([[0], np.cumsum(tok)])
    leaves, inner = [], []
    def emit(v):
        nd = nodes[v]; t = ctok[nd["hi"] + 1] - ctok[nd["lo"]]
        if t <= theta or not nd["kids"]:
            leaves.append((nd["lo"], nd["hi"])); return ("L", len(leaves) - 1)
        ch = [emit(k) for k in nd["kids"]]
        if len(ch) == 1:
            return ch[0]
        inner.append(ch); return ("I", len(inner) - 1)
    emit(root)
    return leaves, inner


def match_theta(trees, target, lo=30, hi=3000):
    """trees: [(nodes, root, tok)] → 잎 평균(단위 토큰 합)이 target에 가장 가까운 자르기 상한(이분 탐색, 평균은 상한에 단조 증가)."""
    def mean_at(th):
        sizes = []
        for nodes, root, tk in trees:
            c = np.concatenate([[0], np.cumsum(tk)])
            sizes += [c[b + 1] - c[a] for a, b in cut(nodes, root, tk, th)[0]]
        return float(np.mean(sizes))
    best = None
    for _ in range(25):
        mid = (lo + hi) // 2; m = mean_at(mid)
        if best is None or abs(m - target) < abs(best[1] - target):
            best = (mid, m)
        if abs(m - target) / target < 0.01 or hi - lo <= 1:
            break
        lo, hi = (mid, hi) if m < target else (lo, mid)
    return best


# ---------- 숲(Forest) 조립 ----------

def make_forest(docs, per_doc, enc_lower, tok, cap=4096, cap_count=None, pg_only=False):
    """cap: 칸 글 임베딩 한도(기본 Llama 4,096토큰). cap_count가 있으면 그 토크나이저(bge-m3)로 센 길이가 cap 이하인 칸만 임베딩(11-24)."""
    """per_doc[d] = (단위 목록, 잎 단위 구간, 위 칸 자식 참조) → hierarchy.Forest + 잎 글."""
    from chunking.hierarchy import Forest
    L, inner_all, base = [], [], {}
    for d in sorted(per_doc):
        us, leaves, inner = per_doc[d]; base[d] = len(L)
        for a, b in leaves:
            L.append((d, us[a]["main"][0], us[b]["main"][1]))
    n = len(L)
    texts = [docs[d][s:e] for d, s, e in L]
    lt = [len(x) for x in tok(texts, add_special_tokens=False)["input_ids"]] if texts else []
    nodes = [{"lo": i, "hi": i, "parent": None, "tok": lt[i], "kind": "leaf", "doc": L[i][0]} for i in range(n)]
    for d in sorted(per_doc):
        us, leaves, inner = per_doc[d]; ib = len(nodes)
        ref = lambda r: base[d] + r[1] if r[0] == "L" else ib + r[1]  # noqa: E731
        for ch in inner:                                   # 자식이 먼저 만들어지므로 순서대로 추가
            kids = [ref(r) for r in ch]
            v = len(nodes)
            nodes.append({"lo": nodes[kids[0]]["lo"] if kids[0] < v else None, "hi": None, "parent": None, "tok": 0, "kind": "chunk", "doc": d, "_kids": kids})
        for v in range(ib, len(nodes)):
            kids = nodes[v]["_kids"]
            nodes[v]["lo"] = min(nodes[k]["lo"] for k in kids); nodes[v]["hi"] = max(nodes[k]["hi"] for k in kids)
            for k in kids:
                nodes[k]["parent"] = v
        for v in range(ib, len(nodes)):                    # 토큰 = 자식 합(잎부터 위로; 자식 번호 < 부모 번호)
            nodes[v]["tok"] = sum(nodes[k]["tok"] for k in nodes[v]["_kids"])
    for v in range(n, len(nodes)):
        nodes[v].pop("_kids", None)
    V = np.asarray(enc_lower([t.lower() for t in texts]), dtype=np.float32)
    E = np.zeros((len(nodes), V.shape[1]), np.float32); E[:n] = V
    ok = np.zeros(len(nodes), bool); ok[:n] = True
    span = lambda v: docs[L[nodes[v]["lo"]][0]][L[nodes[v]["lo"]][1]:L[nodes[v]["hi"]][2]]  # noqa: E731
    if cap_count is None:
        inn = [v for v in range(n, len(nodes)) if nodes[v]["tok"] <= cap]
    else:
        cand = list(range(n, len(nodes)))
        if pg_only:                                        # 11-24: 경로 점수에 쓰는 칸(잎의 부모·조부모)만 임베딩(결과 동일, 이진 트리 계산량 절약)
            need = set()
            for i in range(n):
                p = nodes[i]["parent"]
                if p is not None: need.add(p); need.add(nodes[p]["parent"])
            cand = [v for v in cand if v in need]
        ct = cap_count([span(v) for v in cand]) if cand else []
        inn = [v for v, c in zip(cand, ct) if c <= cap]
    if inn:
        if cap_count is None:
            X = np.asarray(enc_lower([docs[L[nodes[v]["lo"]][0]][L[nodes[v]["lo"]][1]:L[nodes[v]["hi"]][2]].lower() for v in inn]), np.float32)
        else:                                              # 긴 칸(Llama 4,096토큰 초과)은 2개씩 나눠 임베딩(GPU 메모리)
            short = [v for v in inn if nodes[v]["tok"] <= 4096]; long_ = [v for v in inn if nodes[v]["tok"] > 4096]
            X = np.zeros((len(inn), E.shape[1]), np.float32); pos = {v: k for k, v in enumerate(inn)}
            if short: X[[pos[v] for v in short]] = np.asarray(enc_lower([span(v).lower() for v in short]), np.float32)
            for a in range(0, len(long_), 2):
                grp = long_[a:a + 2]; X[[pos[v] for v in grp]] = np.asarray(enc_lower([span(v).lower() for v in grp]), np.float32)
        E[inn] = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12); ok[inn] = True
    f = Forest(nodes, n, E, ok, [x[0] for x in L], [x[1] for x in L], [x[2] for x in L])
    return f, texts


def check_forest(f):
    nodes = f.nodes; bad = 0
    kids = {}
    for v, nd in enumerate(nodes):
        if nd["parent"] is not None:
            kids.setdefault(nd["parent"], []).append(v)
    for v in range(f.n, len(nodes)):
        ks = sorted(kids.get(v, []), key=lambda k: nodes[k]["lo"])
        okc = ks and nodes[ks[0]]["lo"] == nodes[v]["lo"] and nodes[ks[-1]]["hi"] == nodes[v]["hi"] and \
            all(nodes[a]["hi"] + 1 == nodes[b]["lo"] for a, b in zip(ks, ks[1:])) and len({f.docs[i] for i in range(nodes[v]["lo"], nodes[v]["hi"] + 1)}) == 1
        bad += not okc
    return bad


# ---------- 실행 ----------

def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode, make_token_counter
    from rag import chunks as C
    from bench import chunkers as BC, data as D, retrieval as BR
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    enc = make_encode(load_embedder()); count = make_token_counter()
    memo = C.memo_encode(enc); lmemo = C.memo_encode(enc)
    OUT.mkdir(parents=True, exist_ok=True)
    rp = OUT / ("results_raw.json" if RAW else "results.json")
    res = json.loads(rp.read_text()) if rp.exists() else {}
    data = {ds: D.load(ds) for ds in ("qasper_dev", "qasper", "hicbench")}
    CANDS = ["current", "struct_tree", "persist", "persist_c", "clus_cos", "clus_2ph", "louvain", "ward_pen", "refine"]
    for cand in CANDS:
        if cand in res and all(ds in res[cand] for ds in data):
            log(f"{cand} 있음, 건너뜀"); continue
        res[cand] = {}
        forests = {}
        for ds, (docs, qas) in data.items():
            srecs = BC.srecs_of(docs); t0 = time.time()
            target = None if RAW or cand == "current" else res["current"][ds]["leaf_tok_mean"]
            if cand in ("current", "struct_tree", "refine"):
                if cand == "current":
                    leaves = BC.chunk_docs("ours", {"lam": LAM, "theta": THETA}, docs, srecs, count, memo)
                else:
                    sz = json.loads((ROOT / "experiments/official/out/chunkers/sizes.json").read_text())
                    mx = sz[{"qasper_dev": "qasper_dev", "qasper": "qasper_all", "hicbench": "HiCBench"}[ds]]["struct"][0]   # 크기 맞춤 struct 상한
                    leaves = BC.chunk_docs("struct", THETA if RAW else mx, docs, srecs, count)
                    if cand == "refine":
                        leaves = refine_leaves(docs, srecs, leaves, count, memo)
                f, texts = BR.build_structclimb(docs, srecs, leaves, lmemo, llama)
            else:
                per, trees = {}, {}
                for d in sorted(docs):
                    us, hl = doc_units(docs[d], srecs[d], count)
                    if not us:
                        continue
                    V = unit_vecs(us, memo); tk = np.array([u["tok"] for u in us])
                    if cand.startswith("persist"):
                        nodes, root = tree_divisive(strength_persist(V, hl, cand == "persist_c"), len(us))
                    elif cand == "clus_cos":
                        nodes, root = tree_agglo(V, tk, None, "cos")
                    elif cand == "clus_2ph":
                        lmax = max(int(hl.max()), 1)
                        bar = np.array([0 if h == 0 else lmax + 1 - h for h in hl])      # 높은 수준 제목일수록 나중에
                        nodes, root = tree_agglo(V, tk, bar, "cos")
                    elif cand == "louvain":
                        nodes, root = tree_louvain(V)
                    elif cand == "ward_pen":
                        Mw = np.maximum(tk, 1).astype(float)
                        d0 = [Mw[i] * Mw[i + 1] / (Mw[i] + Mw[i + 1]) * float(np.sum((V[i] - V[i + 1]) ** 2)) for i in range(len(us) - 1)]
                        med = float(np.median(d0)) if d0 else 0.0; lmax = max(int(hl.max()), 1)
                        pen = [2.0 * med * ((lmax + 1 - hl[j]) / lmax if hl[j] > 0 else 0.0) for j in range(1, len(us))]
                        nodes, root = tree_agglo(V, tk, None, "ward", pen)
                    trees[d] = (us, nodes, root, tk)
                th = THETA if RAW else match_theta([(n_, r_, t_) for _, n_, r_, t_ in trees.values()], target)[0]   # 잎 평균을 current에 맞춤(원래 판은 400 그대로)
                for d, (us, nodes, root, tk) in trees.items():
                    leaves, inner = cut(nodes, root, tk, th)
                    per[d] = (us, leaves, inner)
                f, texts = make_forest(docs, per, lmemo, llama)
            bad = check_forest(f) if cand not in ("current", "struct_tree", "refine") else 0
            build = time.time() - t0
            forests[ds] = (f, texts)
            lt = np.array(count(texts))
            res[cand][ds] = {"cut_theta": int(th) if cand not in ("current", "struct_tree", "refine") else None, "leaves": f.n, "inner": len(f.nodes) - f.n, "leaf_tok_mean": float(lt.mean()), "leaf_tok_median": float(np.median(lt)),
                             "build_s": build, "bad_nodes": int(bad)}
            log(f"{cand} {ds}: 잎 {f.n:,}(평균 {lt.mean():.0f}·중앙 {np.median(lt):.0f}토큰), 위 칸 {len(f.nodes) - f.n:,}, 문제 {bad}, {build:.0f}s")
        # 평가
        for ds, (docs, qas) in data.items():
            f, texts = forests[ds]; Q = lmemo([q["input"].lower() for q in qas])
            chunks = {}
            for i in range(f.n):
                chunks.setdefault(f.docs[i], []).append({"text": texts[i]})
            for B in BUDGETS:
                res[cand][ds][f"flat@{B}"] = 100 * float(np.mean(BR.erec(ds, qas, BR.flat_contexts(chunks, qas, Q, lmemo, llama, B))))
                if ds == "qasper_dev":
                    g = {dl: 100 * float(np.mean(BR.erec(ds, qas, BR.climb_contexts(f, texts, docs, qas, Q, dl, None, llama, B)[0]))) for dl in DELTAS}
                    res[cand].setdefault("delta", {})[str(B)] = max(g, key=g.get)
                dl = res[cand]["delta"][str(B)]
                ctx, fo, _ = BR.climb_contexts(f, texts, docs, qas, Q, dl, None, llama, B)
                er = BR.erec(ds, qas, ctx)
                res[cand][ds][f"climb@{B}"] = 100 * float(np.mean(er))
                if ds == "hicbench":
                    for cl in ("T1", "T2"):
                        res[cand][ds][f"climb@{B}_{cl}"] = 100 * float(np.mean([e for e, q in zip(er, qas) if cl in (q.get("all_classes") or [])]))
            log(f"{cand} {ds}: " + ", ".join(f"{k} {v:.1f}" for k, v in res[cand][ds].items() if "@" in k and "_" not in k))
        rp.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    report(res)
    log("ALLDONE")


def refine_leaves(docs, srecs, leaves, count, memo):
    """struct 잎 경계에서 끝 단위를 더 가까운(코사인) 이웃 청크로 옮기기 3회(크기 ≤ θ, 청크는 최소 한 단위)."""
    out = {}
    for d in sorted(docs):
        us, _ = doc_units(docs[d], srecs[d], count)
        if not us:
            out[d] = leaves.get(d, []); continue
        st = {u["main"][0]: i for i, u in enumerate(us)}
        bounds = sorted({st[c["start"]] for c in leaves[d] if c["start"] in st} | {0})
        V = unit_vecs(us, memo); tk = np.array([u["tok"] for u in us])
        segs = [[a, b] for a, b in zip(bounds, bounds[1:] + [len(us)])]
        for _ in range(3):
            moved = False
            for k in range(len(segs) - 1):
                A, Bs = segs[k], segs[k + 1]
                cA = V[A[0]:A[1]].sum(0); cB = V[Bs[0]:Bs[1]].sum(0)
                u = A[1] - 1                                      # A의 끝 단위 → B로?
                if A[1] - A[0] > 1 and tk[Bs[0]:Bs[1]].sum() + tk[u] <= THETA:
                    if V[u] @ cB / max(np.linalg.norm(cB), 1e-12) > V[u] @ (cA - V[u]) / max(np.linalg.norm(cA - V[u]), 1e-12):
                        A[1] -= 1; Bs[0] -= 1; moved = True; continue
                u = Bs[0]                                         # B의 첫 단위 → A로?
                if Bs[1] - Bs[0] > 1 and tk[A[0]:A[1]].sum() + tk[u] <= THETA:
                    if V[u] @ cA / max(np.linalg.norm(cA), 1e-12) > V[u] @ (cB - V[u]) / max(np.linalg.norm(cB - V[u]), 1e-12):
                        A[1] += 1; Bs[0] += 1; moved = True
            if not moved:
                break
        t = docs[d]
        out[d] = [{"start": us[a]["main"][0], "end": us[b - 1]["main"][1], "text": t[us[a]["main"][0]:us[b - 1]["main"][1]]} for a, b in segs if b > a]
    return out


def report(res):
    L = ["# 새 청킹 알고리즘 후보 비교(ERec ×100, 같은 단위·같은 올라가기 규칙, " + ("크기 맞추지 않은 원래 판: 자르기 상한 400" if RAW else "잎 평균 크기를 current에 맞춘 판") + ")\n",
         "| 후보 | 잎 평균 토큰(Q/H) | Qasper 시험 평면 4k/2k/1k | Qasper 시험 올라가기 4k/2k/1k | HiCBench 평면 4k/2k/1k | HiCBench 올라가기 4k/2k/1k | H 올라가기 4k T1/T2 |",
         "|---|---|---|---|---|---|---|"]
    for c, r in res.items():
        q, h = r.get("qasper", {}), r.get("hicbench", {})
        g = lambda x, p: "/".join(f"{x.get(f'{p}@{B}', float('nan')):.1f}" for B in BUDGETS)  # noqa: E731
        L.append(f"| {c} | {q.get('leaf_tok_mean', 0):.0f}/{h.get('leaf_tok_mean', 0):.0f} | {g(q, 'flat')} | {g(q, 'climb')} | {g(h, 'flat')} | {g(h, 'climb')} | "
                 f"{h.get('climb@4096_T1', float('nan')):.1f}/{h.get('climb@4096_T2', float('nan')):.1f} |")
    (OUT / ("results_raw.md" if RAW else "results.md")).write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
