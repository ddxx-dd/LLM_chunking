"""lumberchunker: LumberChunker(Duarte et al., 2024, arXiv 2406.17526) 원 방식 - LLM이 내용이 바뀌는 문단을 고른다(2026-11-07).

원 논문 3.1절·부록 B 그대로:
  1 문서를 문단으로 나누고 문단마다 번호(ID)를 붙인다.
  2 시작 문단부터 차례로 이어 붙여 토큰 수가 θ를 처음 넘을 때까지 묶음 G를 만든다(넘게 만든 문단까지 포함).
  3 LLM에게 G를 주고 "내용이 처음 분명히 바뀌는 문단(첫 문단 제외)"의 ID를 'Answer: ID XXXX' 형식으로 받는다.
  4 그 문단 앞에서 청크를 끝내고, 그 문단부터 다음 묶음을 시작한다. 문서 끝까지 되풀이.
바꾼 점(보고서에 적음)
  - 판단 모델: Gemini 1.0-Pro → 로컬 Gemma(4비트). 지시문은 부록 표 4 그대로, 한국어 데이터셋만 'English' → 'Korean'.
  - 단위: semantic_ward·paragraph와 같은 make_units(문단; θ를 넘는 문단은 줄 → 문장). 크기 θ는 bge-m3 토큰.
  - 남은 글이 θ 안이면 LLM 없이 마지막 청크. 답을 해석할 수 없거나 범위 밖 ID면 θ를 넘게 만든 단위 앞에서 자른다(횟수를 기록).
여러 문서를 한 단계씩 동시에 진행해 LLM에 배치로 묻는다(segment_many). 결과는 단위 번호 범위.
"""
import re

from chunking.semantic_lumber import make_units, unit_starts

THETA = 550
PROMPT = """You will receive as input an {lang} document with paragraphs identified by 'ID XXXX: <text>'.

Task: Find the first paragraph (not the first one) where the content clearly changes compared to the previous paragraphs.

Output: Return the ID of the paragraph with the content shift as in the exemplified format: 'Answer: ID XXXX'.

Additional Considerations: Avoid very long groups of paragraphs. Aim for a good balance between identifying content shifts and keeping groups manageable.

Document:
{doc}"""
LANG = {"en": "English", "ko": "Korean"}
_ANS = re.compile(r"Answer:\s*ID\s*(\d+)", re.I)


def group_end(tokens, s, theta):
    """s부터 이어 붙여 합이 θ를 처음 넘는 단위 m(포함)을 돌려준다. 끝까지 θ 안이면 None."""
    total = 0
    for m in range(s, len(tokens)):
        total += tokens[m]
        if total > theta:
            return m
    return None


def build_prompt(units, s, m, lang="en"):
    doc = "\n".join(f"ID {k:04d}: {units[k]}" for k in range(s, m + 1))
    return PROMPT.format(lang=LANG.get(lang, "English"), doc=doc)


def parse_answer(raw, s, m):
    """LLM 답 → 새 청크가 시작하는 단위 번호(s < k ≤ m). 해석 못 하거나 범위 밖이면 None."""
    hit = _ANS.search(raw or "")
    if not hit:
        return None
    k = int(hit.group(1))
    return k if s < k <= m else None


def segment_many(docs_tokens, docs_units, ask, theta=THETA, lang="en", batch=16, log=None):
    """여러 문서를 동시에 자른다. ask: 지시문 목록 → 답 목록(배치). → ({문서: [(i, j)]}, {문서: 해석 실패 수}, LLM 호출 수)."""
    state = {d: {"s": 0, "out": []} for d in docs_tokens}
    fails = {d: 0 for d in docs_tokens}
    calls = 0
    while True:
        pending = []
        for d, st in state.items():
            toks = docs_tokens[d]
            while st["s"] < len(toks):
                m = group_end(toks, st["s"], theta)
                if m is None:                                   # 남은 글이 θ 안 → 마지막 청크
                    st["out"].append((st["s"], len(toks))); st["s"] = len(toks)
                    break
                if m == st["s"]:                                # 단위 하나가 θ를 넘음 → 혼자 청크
                    st["out"].append((m, m + 1)); st["s"] = m + 1
                    continue
                pending.append((d, st["s"], m))
                break
        if not pending:
            break
        for b in range(0, len(pending), batch):
            part = pending[b:b + batch]
            answers = ask([build_prompt(docs_units[d], s, m, lang) for d, s, m in part])
            calls += len(part)
            for (d, s, m), raw in zip(part, answers):
                k = parse_answer(raw, s, m)
                if k is None:
                    fails[d] += 1
                    k = m                                       # 해석 실패 → θ를 넘게 만든 단위 앞에서 자름(청크는 θ 안)
                state[d]["out"].append((s, k)); state[d]["s"] = k
        if log:
            log(f"  LLM 호출 {calls:,}회, 남은 문서 {sum(st['s'] < len(docs_tokens[d]) for d, st in state.items())}")
    return {d: st["out"] for d, st in state.items()}, fails, calls


def units_of(text, count_tokens, lang="en", theta=THETA, protect=True):
    us = [u for u, _ in make_units(text, count_tokens, lang, theta, protect)]
    return us, count_tokens(us) if us else []


def chunks_from_ranges(text, units, ranges):
    if not units:
        return []
    st = unit_starts(text, units) + [len(text)]
    return [text[st[i]:st[j]].strip() for i, j in ranges]
