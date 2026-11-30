"""최종 청커(2026-11-24 확정): 문장 단위 → 라운드 트리 → 잎(200토큰 이하 가장 큰 칸) → 여러 문서 숲.

1. 문장 단위: 줄마다 확정 문장 분리기(src/preprocess/sentences.split: 영어 nltk + 학술 약어, 한국어 Kiwi)로 나누고,
   단위 = 문장 시작 ~ 다음 문장 시작(사이 공백·줄바꿈 포함)이라 원문을 빈틈없이 덮는다.
2. 라운드 트리: 라운드마다 각 조각이 양옆 중 더 닮은 이웃(조각 평균 벡터 코사인)을 가리키고, 가리킴으로 이어진 조각을
   한꺼번에 합친다(경계 = 이웃 유사도의 골짜기). 조각이 하나 남을 때까지 반복, 라운드 하나 = 트리 한 단계. 손잡이 없음.
3. 잎: 위에서 내려오며 cap(기본 200 bge-m3 토큰) 이하인 가장 큰 칸. 위 칸 = cap을 넘는 칸(자식이 하나면 건너뜀).
4. 숲: 잎 글(소문자)을 임베딩하고, 잎의 부모·조부모 칸만 칸 글 전체(소문자, bge-m3 토큰 embed_max 이하)를 임베딩한다.
   칸 토큰(tok) = 문맥 예산을 재는 토크나이저(Llama) 기준.
실험판(experiments/hier_tree/improve.py 숲 round200e8 = grid.sent_units 'src' + bu_lab.rounds 'ptr' + cands.cut + cands.make_forest pg_only)과
결과가 같음을 experiments/hier_tree/src_check.py로 대조했다.
"""
import re

import numpy as np

from chunking.hierarchy import Forest

CAP = 200            # 잎 상한(bge-m3 토큰)
EMBED_MAX = 8190     # 칸 글 임베딩 한도(bge-m3 최대 입력)


def sentence_units(text, count_tokens, lang="en"):
    """글 → 단위 목록 [{"main": (시작, 끝), "text", "tok"}]. 줄 경계는 그대로 두고 줄 안에서만 문장을 나눈다."""
    from preprocess.sentences import split
    starts, pos = [], 0
    for line in text.split("\n"):
        cur = 0
        for snt in (split(line, lang) if line.strip() else []):
            k = line.find(snt, cur)
            if k < 0:                                   # 분리기가 공백을 정리해 돌려주므로 단어 순서로 위치를 찾음
                mt = re.compile(r"\s+".join(re.escape(w) for w in snt.split())).search(line, cur)
                k = mt.start() if mt else -1
            if k < 0:
                k = cur                                 # 분리기가 글을 바꾼 드문 경우: 현재 위치에서 시작
            starts.append(pos + k)
            cur = k + max(1, len(snt.split()[0]) if snt.split() else 1)
        pos += len(line) + 1
    starts = sorted(set(starts))
    if not starts:
        return []
    starts[0] = 0
    us = [{"main": (a, b)} for a, b in zip(starts, starts[1:] + [len(text)]) if text[a:b].strip()]
    for u in us:
        u["text"] = text[u["main"][0]:u["main"][1]].strip()
    for u, t in zip(us, count_tokens([u["text"] for u in us])):
        u["tok"] = int(t)
    return us


def unit_vectors(units, encode):
    """단위 글(원래 대소문자) 임베딩, 단위 길이로 정규화."""
    V = np.asarray(encode([u["text"] for u in units]), dtype=np.float64)
    return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)


def rounds(V, tok):
    """라운드 트리. V: 단위 벡터(정규화), tok: 단위 토큰 수 → (nodes, root). nodes[v] = {lo, hi(단위 번호, 포함), kids, sim}.
    조각 벡터 = 토큰 가중 합(코사인은 방향만 보므로 평균과 같다)."""
    tok = np.asarray(tok, dtype=float)
    n = len(tok)
    nodes = [{"lo": i, "hi": i, "kids": [], "sim": 1.0} for i in range(n)]
    seg = list(range(n))
    S = [V[i] * tok[i] for i in range(n)]
    while len(seg) > 1:
        m = len(seg)
        U = np.array([x / np.linalg.norm(x) for x in S])
        adj = np.einsum("ij,ij->i", U[:-1], U[1:])       # adj[i] = 조각 i, i+1 유사도
        best = []
        for i in range(m):
            left = adj[i - 1] if i > 0 else -9
            right = adj[i] if i < m - 1 else -9
            best.append(i - 1 if left > right else i + 1)
        link = [best[i] == i + 1 or best[i + 1] == i for i in range(m - 1)]   # 둘 중 하나라도 서로를 가리키면 합침
        if not any(link):
            link[int(np.argmax(adj))] = True
        new_seg, new_S, i = [], [], 0
        while i < m:
            j = i
            while j < m - 1 and link[j]:
                j += 1
            if j == i:
                new_seg.append(seg[i]); new_S.append(S[i])
            else:
                kids = seg[i:j + 1]
                nodes.append({"lo": nodes[kids[0]]["lo"], "hi": nodes[kids[-1]]["hi"], "kids": kids, "sim": float(np.min(adj[i:j]))})
                new_seg.append(len(nodes) - 1); new_S.append(sum(S[i:j + 1]))
            i = j + 1
        seg, S = new_seg, new_S
    return nodes, seg[0]


def cut(nodes, root, tok, cap=CAP):
    """cap 이하인 가장 큰 칸 = 잎, 위 칸 = cap을 넘는 칸(자식이 하나뿐이면 건너뜀).
    → (잎 단위 구간 [(lo, hi)], 위 칸 [자식 참조 목록]; 참조 = ("L", 잎 번호) / ("I", 위 칸 번호), 자식이 부모보다 먼저 나옴)."""
    ctok = np.concatenate([[0], np.cumsum(tok)])
    leaves, inner = [], []

    def emit(v):
        nd = nodes[v]
        if ctok[nd["hi"] + 1] - ctok[nd["lo"]] <= cap or not nd["kids"]:
            leaves.append((nd["lo"], nd["hi"]))
            return ("L", len(leaves) - 1)
        ch = [emit(k) for k in nd["kids"]]
        if len(ch) == 1:
            return ch[0]
        inner.append(ch)
        return ("I", len(inner) - 1)
    emit(root)
    return leaves, inner


def doc_tree(text, encode, count_tokens, lang="en", cap=CAP):
    """문서 하나 → (단위, 잎 구간, 위 칸). 글이 비면 None."""
    us = sentence_units(text, count_tokens, lang)
    if not us:
        return None
    V = unit_vectors(us, encode)
    tk = np.array([u["tok"] for u in us])
    nodes, root = rounds(V, tk)
    leaves, inner = cut(nodes, root, tk, cap)
    return us, leaves, inner


def build_forest(texts, per_doc, encode, count_tokens, budget_tok, embed_max=EMBED_MAX):
    """per_doc[d] = doc_tree 결과 → (Forest, 잎 글 목록).
    encode: 글 목록 → 벡터(bge-m3), count_tokens: bge-m3 토큰 수(임베딩 한도 판정), budget_tok: 문맥 예산 토크나이저(Llama, 칸 tok)."""
    L, base = [], {}
    for d in sorted(per_doc):
        us, leaves, _ = per_doc[d]
        base[d] = len(L)
        for a, b in leaves:
            L.append((d, us[a]["main"][0], us[b]["main"][1]))
    n = len(L)
    leaf_texts = [texts[d][s:e] for d, s, e in L]
    lt = [len(x) for x in budget_tok(leaf_texts, add_special_tokens=False)["input_ids"]] if leaf_texts else []
    nodes = [{"lo": i, "hi": i, "parent": None, "tok": lt[i], "kind": "leaf", "doc": L[i][0]} for i in range(n)]
    for d in sorted(per_doc):
        _, _, inner = per_doc[d]
        ib = len(nodes)
        ref = lambda r: base[d] + r[1] if r[0] == "L" else ib + r[1]  # noqa: E731
        for ch in inner:
            nodes.append({"lo": None, "hi": None, "parent": None, "tok": 0, "kind": "chunk", "doc": d, "_kids": [ref(r) for r in ch]})
        for v in range(ib, len(nodes)):
            kids = nodes[v]["_kids"]
            nodes[v]["lo"] = min(nodes[k]["lo"] for k in kids)
            nodes[v]["hi"] = max(nodes[k]["hi"] for k in kids)
            for k in kids:
                nodes[k]["parent"] = v
        for v in range(ib, len(nodes)):                 # 자식 번호 < 부모 번호라 순서대로 합하면 됨
            nodes[v]["tok"] = sum(nodes[k]["tok"] for k in nodes[v]["_kids"])
    for v in range(n, len(nodes)):
        nodes[v].pop("_kids", None)
    dim_src = np.asarray(encode([t.lower() for t in leaf_texts]), dtype=np.float32)
    E = np.zeros((len(nodes), dim_src.shape[1]), np.float32)
    E[:n] = dim_src
    ok = np.zeros(len(nodes), bool)
    ok[:n] = True
    span = lambda v: texts[L[nodes[v]["lo"]][0]][L[nodes[v]["lo"]][1]:L[nodes[v]["hi"]][2]]  # noqa: E731
    need = set()                                        # 경로 점수에 쓰는 칸 = 잎의 부모·조부모
    for i in range(n):
        p = nodes[i]["parent"]
        if p is not None:
            need.add(p); need.add(nodes[p]["parent"])
    cand = [v for v in range(n, len(nodes)) if v in need]
    ct = count_tokens([span(v) for v in cand]) if cand else []
    inn = [v for v, c in zip(cand, ct) if c <= embed_max]
    if inn:
        X = np.zeros((len(inn), E.shape[1]), np.float32)
        pos = {v: k for k, v in enumerate(inn)}
        short = [v for v in inn if nodes[v]["tok"] <= 4096]
        long_ = [v for v in inn if nodes[v]["tok"] > 4096]
        if short:
            X[[pos[v] for v in short]] = np.asarray(encode([span(v).lower() for v in short]), np.float32)
        for a in range(0, len(long_), 2):               # 긴 칸은 2개씩(GPU 메모리)
            grp = long_[a:a + 2]
            X[[pos[v] for v in grp]] = np.asarray(encode([span(v).lower() for v in grp]), np.float32)
        E[inn] = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        ok[inn] = True
    return Forest(nodes, n, E, ok, [x[0] for x in L], [x[1] for x in L], [x[2] for x in L]), leaf_texts
