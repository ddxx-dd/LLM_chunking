"""paragraph: 문단 단위 구조 기준선(2026-11-07). 의미(임베딩)를 쓰지 않는다.

단위  units.make_units와 같다(문단; θ를 넘는 문단은 줄 → 문장, 표·수식 문단은 한 단위) → semantic_ward와 같은 단위.
묶기  앞에서부터 단위를 차례로 담다가, 다음 단위를 더하면 θ를 넘으면 거기서 자르고 새 청크를 시작한다(탐욕 담기).
      θ를 넘는 단위 하나는 혼자 청크. 매개변수는 θ 하나(겹침 없음).
출처  LumberChunker(Duarte et al., 2024)의 Paragraph-Level 기준선은 문단 하나 = 청크 하나(평균 79토큰, 크기 통제 없음).
      우리는 크기를 다른 청커와 맞추려고 문단을 θ까지 담는다(평균 크기는 θ 이분 탐색으로 맞춤).
청크 글: 원문을 단위 시작 위치에서 잘라 낸 부분(semantic_ward와 같음).
"""
from chunking.units import make_units, unit_starts

THETA = 700


def pack_ranges(tokens, theta=THETA):
    """단위 토큰 수 → 청크 범위 [(i, j)] (j 미포함). 앞에서부터 θ 안에서 최대한 담는다."""
    out, s, total = [], 0, 0
    for i, t in enumerate(tokens):
        if i > s and total + t > theta:
            out.append((s, i))
            s, total = i, 0
        total += t
    if tokens:
        out.append((s, len(tokens)))
    return out


def chunk_raw(text):
    """문단('\\n\\n') 하나 = 청크 하나(2026-11-11 본 기준선; LumberChunker Paragraph-Level 기준선과 같음, 크기 통제·나누기 없음)."""
    from chunking.sentences import paragraphs
    return paragraphs(text)


def chunk(text, count_tokens, lang="en", theta=THETA, return_ranges=False, protect=True):
    """텍스트 → 청크 문자열 목록. count_tokens: 글 목록 → 토큰 수 목록. return_ranges면 (청크, 단위 글, 범위)."""
    units = make_units(text, count_tokens, lang, theta, protect)
    if not units:
        return ([], [], []) if return_ranges else []
    us = [u for u, _ in units]
    ranges = pack_ranges(count_tokens(us), theta)
    st = unit_starts(text, us) + [len(text)]
    chunks = [text[st[i]:st[j]].strip() for i, j in ranges]
    return (chunks, us, ranges) if return_ranges else chunks
