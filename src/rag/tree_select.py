"""최종 청커의 질문 시점 선택(2026-11-24 확정): 같은 비중 경로 점수 + 칸 평균 우선순위 담기(문서 전체 칸 제외).

- 경로 점수(잎 i) = (잎 유사도 + 부모 칸 유사도 + 조부모 칸 유사도) / (있는 개수). 문서 전체(뿌리) 칸은 빼고,
  임베딩이 없는 칸의 유사도는 그 칸 안 잎 유사도의 토큰 가중 평균.
- 담기: 모든 잎을 경로 점수로 줄 세움 → 최고 후보를 꺼내 예산에 들면 담고 그 부모(뿌리 제외)를 후보로 넣음.
  부모의 점수 = 칸 안 잎 경로 점수의 토큰 가중 평균. 이미 다 담긴 후보는 건너뛰고, 예산이 차면 멈춤. 문턱 없음.
- 문맥: 담은 순서대로 칸 글을 '\\n\\n'으로 이어 예산 토큰에서 자름(rag.climb.render).
실험판(experiments/hier_tree/improve.py 규칙 p333_bfnr)과 결과가 같음을 experiments/hier_tree/src_check.py로 대조했다.
"""
import heapq

import numpy as np


def path_scores(forest, leaves, qv):
    """leaves: 한 문서의 잎 번호, qv: 질문 벡터(정규화) → {잎: 경로 점수}."""
    nodes = forest.nodes
    s = {i: float(forest.E[i] @ qv) for i in leaves}
    tok = {i: nodes[i]["tok"] for i in leaves}
    cache = {}

    def cell(v):
        if v in s:
            return s[v]
        if v not in cache:
            if forest.ok[v]:
                cache[v] = float(forest.E[v] @ qv)
            else:
                lo, hi = nodes[v]["lo"], nodes[v]["hi"]
                w = np.array([tok[i] for i in range(lo, hi + 1)], float)
                cache[v] = float(np.dot([s[i] for i in range(lo, hi + 1)], w) / w.sum())
        return cache[v]

    out = {}
    for i in leaves:
        p1 = nodes[i]["parent"]
        p2 = nodes[p1]["parent"] if p1 is not None else None
        if p2 is not None and nodes[p2]["parent"] is None:
            p2 = None
        if p1 is not None and nodes[p1]["parent"] is None:
            p1 = None
        xs = [s[i]] + [cell(u) for u in (p1, p2) if u is not None]
        out[i] = sum(xs) / len(xs)
    return out


def select(forest, leaves, scores, budget):
    """칸 평균 우선순위 담기(뿌리 제외) → 담은 칸 목록(담은 순서, 나중에 담은 부모가 자식을 대체)."""
    nodes = forest.nodes
    covered, items, used = set(), [], 0.0

    def tok(i):
        return nodes[i]["tok"]

    def cell_score(v):
        lo, hi = nodes[v]["lo"], nodes[v]["hi"]
        w = np.array([tok(i) for i in range(lo, hi + 1)], float)
        return float(np.dot([scores[i] for i in range(lo, hi + 1)], w) / w.sum())

    h = [(-scores[i], i) for i in leaves]
    heapq.heapify(h)
    while h and used < budget:
        _, v = heapq.heappop(h)
        lo, hi = nodes[v]["lo"], nodes[v]["hi"]
        if all(i in covered for i in range(lo, hi + 1)):
            continue
        add = sum(tok(i) for i in range(lo, hi + 1) if i not in covered)
        if used + add > budget:
            continue
        items = [it for it in items if not (lo <= nodes[it]["lo"] and nodes[it]["hi"] <= hi)] + [v]
        used += add
        covered |= set(range(lo, hi + 1))
        p = nodes[v]["parent"]
        if p is not None and nodes[p]["parent"] is not None:
            heapq.heappush(h, (-cell_score(p), p))
    return items


def retrieve(forest, doc, qv, budget, texts, tokenizer, leaf_texts=None):
    """문서 하나에서 질문 벡터로 예산만큼의 문맥 → (문맥 글, 담은 칸)."""
    from rag.climb import render
    leaves = forest.leaves_of[doc]
    items = select(forest, leaves, path_scores(forest, leaves, qv), budget)
    return render(forest, texts, items, None, tokenizer, budget, leaf_texts), items
