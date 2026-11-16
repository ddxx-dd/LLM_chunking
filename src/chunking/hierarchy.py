"""통합 계층(최종 청커 StructClimb의 ②, 2026-11-16 experiments/rag/combo16.py Builder에서 이식).

잎(①, chunking.tree_ward)이 주어지면 문서마다 하나의 트리를 만든다.
  절 안  같은 절(같은 가장 깊은 제목 아래)의 이웃 칸을 묶어 이진 트리를 쌓는다. 맨 위 = 그 절 본문 칸(kind "section").
         merge="ward"     합쳤을 때 Ward ΔSSE(크기 가중 벡터 흩어짐 증가)가 가장 작은 이웃 쌍부터(동률이면 앞쪽).
         merge="position" 토큰 합이 절반이 되는 곳에서 둘로 나누기를 되풀이(코사인 없음, 대조용).
  절 위  scope="unified"이면 제목 계층을 따라 제목 칸(kind "heading") = 그 제목 본문 칸 + 하위 제목 칸들(자식 하나면 만들지 않음,
         구간이 이어지지 않으면 만들지 않고 셈). scope="section"이면 절 안 트리까지만.
여러 문서는 숲(Forest)으로 묶고 칸 번호는 전역(잎 0..n-1이 먼저, 그 뒤 위 칸). 질문 시점 선택은 rag.climb.

크기 단위: 칸 크기 tok = 잎 토큰 수의 합. 잎 토큰은 호출하는 쪽이 정한다(예: 예산 단위인 생성 모델 토크나이저).
임베딩: 크기가 embed_max 이하인 위 칸만 원문 연속 구간(첫 잎 시작 ~ 끝 잎 끝)을 embed로 임베딩(lowercase면 소문자로). 나머지는 ok=False.
"""
import bisect

import numpy as np

KINDS = ("leaf", "chunk", "section", "heading")


def heading_tree(text, srec):
    """구조 기록 → (제목 시작 위치 목록, 부모 제목 번호 목록(-1 = 없음)). 수준은 section_struct.levels_of 규칙."""
    from chunking.section_struct import levels_of
    heads = sorted(srec.get("headings", []), key=lambda h: h["start"])
    lv = levels_of(text, heads)
    par, stack = [], []
    for i, l in enumerate(lv):
        while stack and stack[-1][0] >= l:
            stack.pop()
        par.append(stack[-1][1] if stack else -1)
        stack.append((l, i))
    return [h["start"] for h in heads], par


class Forest:
    """nodes[v] = {"lo", "hi"(잎 번호, 포함), "parent", "tok", "kind", "doc"}. 잎은 0..n-1. E[v]는 칸 벡터(ok[v]일 때만 유효)."""

    def __init__(self, nodes, n, E, ok, docs, starts, ends, noncontig=0):
        self.nodes, self.n, self.E, self.ok = nodes, n, E, ok
        self.docs, self.starts, self.ends = docs, starts, ends       # 잎마다 문서 id·원문 위치
        self.noncontig = noncontig
        self.leaves_of = {}
        for i, d in enumerate(docs):
            self.leaves_of.setdefault(d, []).append(i)

    def span(self, v):
        nd = self.nodes[v]
        return self.docs[nd["lo"]], self.starts[nd["lo"]], self.ends[nd["hi"]]


def _join(nodes, kids, kind):
    v = len(nodes)
    nodes.append({"lo": nodes[kids[0]]["lo"], "hi": nodes[kids[-1]]["hi"], "parent": None,
                  "tok": sum(nodes[k]["tok"] for k in kids), "kind": kind, "doc": nodes[kids[0]]["doc"]})
    for k in kids:
        nodes[k]["parent"] = v
    return v


def _section_tree(nodes, ids, V, merge):
    """잎 번호 목록(한 절, 원문 순서) → 뿌리 칸 번호."""
    if len(ids) == 1:
        return ids[0]
    if merge == "position":
        def split(xs):
            if len(xs) == 1:
                return xs[0]
            tot = sum(nodes[i]["tok"] for i in xs); acc, k = 0, len(xs) - 1
            for j, i in enumerate(xs[:-1]):
                acc += nodes[i]["tok"]
                if acc >= tot / 2:
                    k = j + 1
                    break
            return _join(nodes, [split(xs[:k]), split(xs[k:])], "chunk")
        return split(list(ids))
    if merge != "ward":
        raise ValueError(f"merge는 ward 또는 position: {merge!r}")
    M = {i: float(max(nodes[i]["tok"], 1)) for i in ids}
    S = {i: M[i] * V[i].astype(np.float64) for i in ids}
    sse = lambda m, s: m - float(s @ s) / m  # noqa: E731
    top = list(ids)
    while len(top) > 1:
        best, bk = None, 0
        for j in range(len(top) - 1):
            a, b = top[j], top[j + 1]
            d = sse(M[a] + M[b], S[a] + S[b]) - sse(M[a], S[a]) - sse(M[b], S[b])
            if best is None or d < best:
                best, bk = d, j
        a, b = top[bk], top[bk + 1]
        v = _join(nodes, [a, b], "chunk")
        M[v] = M[a] + M[b]; S[v] = S[a] + S[b]
        top[bk:bk + 2] = [v]
    return top[0]


def _add_headings(nodes, roots, par):
    """roots: {제목 번호(-1 = 첫 제목 앞): 그 절 본문 뿌리} (한 문서). → 이어지지 않아 만들지 않은 제목 칸 수."""
    kids_of = {}
    for h, p in enumerate(par):
        kids_of.setdefault(p, []).append(h)
    memo, skipped = {}, 0

    def build(h):
        nonlocal skipped
        if h in memo:
            return memo[h]
        ch = [roots[h]] if h in roots else []
        for c in kids_of.get(h, []):
            v = build(c)
            if v is not None:
                ch.append(v)
        ch.sort(key=lambda v: nodes[v]["lo"])
        if not ch:
            memo[h] = None
        elif len(ch) == 1:
            memo[h] = ch[0]
        elif all(nodes[x]["hi"] + 1 == nodes[y]["lo"] for x, y in zip(ch, ch[1:])):
            memo[h] = _join(nodes, ch, "heading")
        else:
            skipped += 1; memo[h] = None
        return memo[h]
    for h in kids_of.get(-1, []):
        build(h)
    return skipped


def build_forest(texts, srecs, leaves, leaf_vecs, leaf_tokens, embed, scope="unified", merge="ward", embed_max=4096, lowercase=False):
    """texts·srecs: {문서: 글·구조}. leaves: [(문서, 시작, 끝)] — 문서별로 모여 있고 문서 안 원문 순서여야 함.
    leaf_vecs (n, d) 잎 벡터(길이 1), leaf_tokens: 잎 크기(예산 단위). embed: 글 목록 → (m, d) 벡터.
    scope "unified"(제목 계층까지) | "section"(절 안까지). merge "ward" | "position"."""
    if scope not in ("unified", "section"):
        raise ValueError(f"scope는 unified 또는 section: {scope!r}")
    n = len(leaves)
    V = np.asarray(leaf_vecs, dtype=np.float32)
    if V.shape[0] != n or len(leaf_tokens) != n:
        raise ValueError("잎·벡터·토큰 수가 다름")
    docs = [d for d, _, _ in leaves]
    starts = [s for _, s, _ in leaves]
    ends = [e for _, _, e in leaves]
    seen, prev = set(), None
    for i, d in enumerate(docs):                     # 문서별로 모여 있고 안에서는 원문 순서
        if d != prev:
            if d in seen:
                raise ValueError(f"문서 {d!r}의 잎이 흩어져 있음")
            seen.add(d); prev = d
        elif starts[i] < ends[i - 1]:
            raise ValueError(f"문서 {d!r}의 잎이 원문 순서가 아님(잎 {i})")
    nodes = [{"lo": i, "hi": i, "parent": None, "tok": int(leaf_tokens[i]), "kind": "leaf", "doc": docs[i]} for i in range(n)]
    skipped = 0
    by_doc = {}
    for i, d in enumerate(docs):
        by_doc.setdefault(d, []).append(i)
    for d, ids in by_doc.items():
        hstarts, par = heading_tree(texts[d], srecs.get(d, {"headings": []}))
        secs = {}
        for i in ids:
            secs.setdefault(bisect.bisect_right(hstarts, starts[i]) - 1, []).append(i)
        roots = {}
        for h, sid in secs.items():
            r = _section_tree(nodes, sid, V, merge)
            if r >= n:
                nodes[r]["kind"] = "section"
            roots[h] = r
        if scope == "unified":
            skipped += _add_headings(nodes, roots, par)
    E = np.zeros((len(nodes), V.shape[1]), dtype=np.float32); E[:n] = V
    ok = np.zeros(len(nodes), dtype=bool); ok[:n] = True
    inner = [v for v in range(n, len(nodes)) if nodes[v]["tok"] <= embed_max]
    if inner:
        tx = []
        for v in inner:
            d, s, e = docs[nodes[v]["lo"]], starts[nodes[v]["lo"]], ends[nodes[v]["hi"]]
            tx.append(texts[d][s:e].lower() if lowercase else texts[d][s:e])
        X = np.asarray(embed(tx), dtype=np.float32)
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        E[inner] = X; ok[inner] = True
    return Forest(nodes, n, E, ok, docs, starts, ends, skipped)


def check(forest, texts, srecs):
    """불변식 검사 → 문제 수 사전(모두 0이어야 함): 자식 구간이 이어짐, 토큰 = 자식 합, 절 칸·덩어리 칸은 한 절 안, 문서 섞임 없음."""
    nodes, n = forest.nodes, forest.n
    kids = {}
    for v, nd in enumerate(nodes):
        if nd["parent"] is not None:
            kids.setdefault(nd["parent"], []).append(v)
    key = []
    hcache = {}
    for i in range(n):
        d = forest.docs[i]
        if d not in hcache:
            hcache[d] = heading_tree(texts[d], srecs.get(d, {"headings": []}))[0]
        key.append((d, bisect.bisect_right(hcache[d], forest.starts[i]) - 1))
    bad = {"구간": 0, "토큰": 0, "절 섞임": 0, "문서 섞임": 0, "자식 없음": 0}
    for v in range(n, len(nodes)):
        nd = nodes[v]; ks = sorted(kids.get(v, []), key=lambda k: nodes[k]["lo"])
        if not ks:
            bad["자식 없음"] += 1; continue
        if not (nodes[ks[0]]["lo"] == nd["lo"] and nodes[ks[-1]]["hi"] == nd["hi"]
                and all(nodes[a]["hi"] + 1 == nodes[b]["lo"] for a, b in zip(ks, ks[1:]))):
            bad["구간"] += 1
        if sum(nodes[k]["tok"] for k in ks) != nd["tok"]:
            bad["토큰"] += 1
        if len({forest.docs[i] for i in range(nd["lo"], nd["hi"] + 1)}) != 1:
            bad["문서 섞임"] += 1
        if nd["kind"] != "heading" and len({key[i] for i in range(nd["lo"], nd["hi"] + 1)}) != 1:
            bad["절 섞임"] += 1
    return bad
