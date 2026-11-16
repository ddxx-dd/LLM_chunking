"""공식 틀 검색·문맥·채점(2026-11-16 experiments/official에서 이식).

HiChunk 공식 설정: bge-m3 dense, 청크·질문 소문자화, 문서별 색인, 상위 128, 순위대로 '\\n\\n' 연결 후 생성 모델 토크나이저 예산에서 자름.
평면 청커 = 공식 tree_chunk_retrieval. StructClimb = rag.climb(잎 순위 → 선택 → render).
"""
import numpy as np

from bench import data as D
from bench import hichunk_official as H

TOPK = 128


def flat_contexts(chunks, qas, Q, embed_lower, tokenizer, budget):
    """chunks: {문서: [{"text"}]}, Q: 질문 벡터(소문자 글로 임베딩), embed_lower: 글 → 벡터(소문자 글을 넣음)."""
    flat = [(d, i) for d in sorted(chunks) for i in range(len(chunks[d]))]
    V = embed_lower([chunks[d][i]["text"].lower() for d, i in flat])
    pos = {}
    for k, (d, _) in enumerate(flat):
        pos.setdefault(d, []).append(k)
    out = []
    for qi, q in enumerate(qas):
        ks = pos.get(q["_id"], [])
        order = [int(x) for x in np.argsort(-(V[ks] @ Q[qi]), kind="stable")[:TOPK]] if ks else []
        out.append(H.tree_chunk_retrieval([c["text"] for c in chunks.get(q["_id"], [])], order, tokenizer, budget)[0])
    return out


def build_structclimb(docs, srecs, leaves, embed_lower, tokenizer, scope="unified", merge="ward"):
    """잎 청크({문서: [{"text","start","end"}]}) → (숲, 잎 글 목록). 잎 크기 = 생성 모델 토큰, 잎·칸 벡터 = 소문자 글."""
    from chunking import hierarchy
    order = [(d, c) for d in sorted(leaves) for c in leaves[d]]
    texts = [c["text"] for _, c in order]
    toks = [len(x) for x in tokenizer(texts, add_special_tokens=False)["input_ids"]] if texts else []
    V = embed_lower([t.lower() for t in texts])
    forest = hierarchy.build_forest(docs, srecs, [(d, c["start"], c["end"]) for d, c in order], V, toks, embed_lower,
                                    scope=scope, merge=merge, lowercase=True)
    return forest, texts


def climb_contexts(forest, leaf_texts, docs, qas, Q, delta, eps, tokenizer, budget, overflow=True):
    """→ (문맥 목록, 넘침이 생긴 질문 비율, 담은 칸 수 평균)."""
    from rag import climb
    out, n_over, n_items = [], 0, []
    for qi, q in enumerate(qas):
        qv = Q[qi].astype(np.float32)
        order = climb.rank_in_doc(forest, q["_id"], qv, TOPK)
        items, over = climb.select(forest, order, qv, delta, eps, budget, overflow)
        n_over += over is not None; n_items.append(len(items) + (over is not None))
        out.append(climb.render(forest, docs, items, over, tokenizer, budget, leaf_texts))
    return out, n_over / max(len(qas), 1), float(np.mean(n_items)) if n_items else 0.0


def erec(name, qas, contexts, key=None):
    """질문별 ERec(공식 eval.py 식) 목록."""
    key = key or D.evidence_key(name)
    return [H.evidence_recall(D.ERE_BRANCH[name], q[key], c) for q, c in zip(qas, contexts)]
