"""질문 시점 선택(최종 청커 StructClimb의 ③, 2026-11-16 experiments/rag/climb_exp.climb + experiments/official/climb_over.py에서 이식).

잎을 질문 코사인 순(order)으로 꺼내며, 이미 담은 칸 안의 잎은 건너뛴다. 꺼낸 잎에서 부모 P로 올라갈지:
  ① 관련도   cos(P) ≥ cos(처음 잎) − δ
  ② 기회비용 cos(P) ≥ cos(P 밖의 아직 안 담은 다음 순위 잎) + ε     (ε = None이면 끔 = HIRO식)
  ③ 예산     쓴 양 + P 크기 − P 안에 이미 담은 양 ≤ 예산
  ①②③ 모두 통과 → 올라가 되풀이. ①이나 ②에서 막히면 멈춤.
  넘침(overflow=True, A안): ①②는 통과하고 ③에서만 막혔으며 P가 이미 담은 칸을 감싸지 않으면, P를 넘침 칸으로 담고 선택을 끝낸다.
고른 칸이 이미 담은 칸을 감싸면 그 자리에 들어가 대신한다(예산은 차이만큼). 쓴 양이 예산에 닿으면 끝. δ = None이면 올라가지 않음(평면).
문맥(render): 고른 칸의 원문 연속 구간(잎은 잎 글 그대로)을 순서대로, 넘침 칸은 맨 뒤에 남은 예산만큼 '찾은 잎을 가운데 둔 창'으로,
'\\n\\n'으로 이은 뒤 tokenizer.encode(...)[:예산]으로 자름(HiChunk 공식 문맥 만들기와 같은 마무리).
"""
import numpy as np


def select(forest, order, qv, delta, eps, budget, overflow=True):
    """→ (담을 칸 번호 목록, 넘침 (칸, 찾은 잎) 또는 None). order: 잎 번호(검색 순위), qv: 질문 벡터(길이 1)."""
    nodes = forest.nodes; cos = {}
    c = lambda v: cos.setdefault(v, float(forest.E[v] @ qv) if forest.ok[v] else -9.0)  # noqa: E731
    items, used, covered, over = [], 0, set(), None
    for li, leaf in enumerate(order):
        if used >= budget:
            break
        if leaf in covered:
            continue
        cur, is_over = leaf, False
        if delta is not None:
            while nodes[cur]["parent"] is not None:
                P = nodes[cur]["parent"]; NP = nodes[P]
                if c(P) < c(leaf) - delta:
                    break
                if eps is not None:
                    nxt = next((x for x in order[li + 1:] if x not in covered and not (NP["lo"] <= x <= NP["hi"])), None)
                    if nxt is not None and c(P) < c(nxt) + eps:
                        break
                ins_p = [it for it in items if NP["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= NP["hi"]]
                if used + NP["tok"] - sum(nodes[it]["tok"] for it in ins_p) > budget:
                    if overflow and not ins_p:
                        cur, is_over = P, True
                    break
                cur = P
        if is_over:
            over = (cur, leaf)
            break
        N = nodes[cur]
        ins = [it for it in items if N["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= N["hi"]]
        if ins:
            pos = min(items.index(it) for it in ins); items = [it for it in items if it not in ins]; items.insert(pos, cur)
            used += N["tok"] - sum(nodes[it]["tok"] for it in ins)
        else:
            items.append(cur); used += N["tok"]
        covered |= set(range(N["lo"], N["hi"] + 1))
    return items, over


def node_text(forest, texts, v, leaf_texts=None):
    """칸 글: 잎은 leaf_texts[v](복사본 포함 청크 글, 없으면 원문 구간), 위 칸은 원문 연속 구간."""
    d, s, e = forest.span(v)
    if leaf_texts is not None and v < forest.n:
        return leaf_texts[v]
    return texts[d][s:e]


def render(forest, texts, items, over, tokenizer, budget, leaf_texts=None):
    parts = [node_text(forest, texts, v, leaf_texts) for v in items]
    if over is not None:
        v, leaf = over
        d, base, end = forest.span(v)
        txt = texts[d][base:end]
        ls, le = forest.starts[leaf] - base, forest.ends[leaf] - base
        R = budget - len(tokenizer.encode("\n\n".join(parts + [""]), add_special_tokens=False)) if parts else budget
        if R > 0:
            off = tokenizer(txt, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            k = len(off)
            if k:
                ks = next((i for i, (a, b) in enumerate(off) if b > ls), 0)
                ke = next((i for i, (a, b) in enumerate(off) if b >= le), k - 1)
                s = 0 if k <= R else max(0, min(ks - max(0, R - (ke - ks + 1)) // 2, k - R))
                e = min(k, s + R)
                parts.append(txt[off[s][0]:off[e - 1][1]])
    return tokenizer.decode(tokenizer.encode("\n\n".join(parts))[:budget], skip_special_tokens=True)


def rank_in_doc(forest, doc, qv, topk=None):
    """문서 하나 안에서 잎을 질문 코사인 순으로(동률은 앞 잎 먼저) → 잎 번호 목록."""
    ks = forest.leaves_of.get(doc, [])
    if not ks:
        return []
    s = forest.E[ks] @ qv
    o = np.argsort(-s, kind="stable")
    return [ks[int(x)] for x in (o[:topk] if topk else o)]
