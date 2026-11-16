"""units: 청커 공용 단위 나누기(2026-11-11, semantic_lumber에서 떼어 냄; 코사인 LumberChunker 청커 자체는 삭제, 실험 1 재현은 커밋 a0ba789).

make_units  문단('\\n\\n') 하나 = 단위 하나. θ를 넘는 문단은 줄(chunking.sentences.lines) → 문장(preprocess.sentences.split) →
            (protect=False면) 토큰(단어 경계, token_cut)으로 나눔. protect=True(옛 규칙)면 θ 넘는 표·수식 문단과 문장은 한 단위 그대로.
unit_starts 단위마다 원문 시작 위치.  token_cut  cap보다 긴 글 → cap 이하 조각(bge-m3 토큰, 이어 붙이면 원문).
쓰는 곳: section_struct(구조 기준선), paragraph, semantic_ward, lumberchunker, experiments/chunking의 제목 트리 Ward·구조 Ward.
"""
from chunking.sentences import is_formula, is_table, lines, paragraphs
from preprocess.sentences import split

THETA = 700


def make_units(text, count_tokens, lang="en", theta=THETA, protect=True):
    """텍스트 → [(단위 글, 출처 문단 번호)].
    protect=True(2026-10-27 원래 규칙): θ를 넘는 표·수식 문단은 한 단위, θ를 넘는 문장도 한 단위 그대로.
    protect=False(2026-11-07 본 실험, 사용자 결정): 표·수식 보호 없이 문단 → 줄 → 문장 → 토큰(단어 경계)으로 나눠 모든 단위 ≤ θ
      (experiments/chunking/cap_check.py에서 원문 보존·상한 준수 확인, 순서는 Chroma 2024·Adaptive Chunking 2026의 구분자 순서와 같음)."""
    paras = paragraphs(text)
    out = []
    for pi, (p, t) in enumerate(zip(paras, count_tokens(paras))):
        if t <= theta or (protect and (is_table(p) or is_formula(p))):
            out.append((p, pi))
            continue
        ls = lines(p)
        for ln, t2 in zip(ls, count_tokens(ls)):
            if t2 <= theta:
                out.append((ln, pi))
            elif protect:
                out.extend((s, pi) for s in split(ln, lang))
            else:
                ss = split(ln, lang)
                for s, t3 in zip(ss, count_tokens(ss)):
                    out.extend((x, pi) for x in ([s] if t3 <= theta else token_cut(s, theta, count_tokens)))
    return out


_TOK = None


def token_cut(text, cap, count_tokens):
    """cap보다 긴 글 → cap 이하 조각(이어 붙이면 원문 그대로). bge-m3 토크나이저의 원문 위치에서 자르되 앞이 공백인 토큰 경계(단어 경계)를 고르고,
    없으면 토큰 경계. 잘라 낸 글을 다시 세서 넘으면 한 토큰씩 앞으로(LangChain 분할기는 띄어쓰기 없는 긴 글에서 글자를 바꿔서 쓰지 않음)."""
    global _TOK
    if _TOK is None:
        from common.models import get_tokenizer
        _TOK = get_tokenizer()
    off = _TOK(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    n, out, s0 = len(off), [], 0
    start = lambda k: 0 if k == 0 else (off[k][0] if k < n else len(text))
    while s0 < n:
        e = min(s0 + cap, n)
        if e < n:
            k = e
            while k > s0 + cap // 2 and not text[off[k][0] - 1:off[k][0]].isspace():
                k -= 1
            if k > s0 + cap // 2:
                e = k
        while e - s0 > 1 and count_tokens([text[start(s0):start(e)]])[0] > cap:
            e -= 1
        out.append(text[start(s0):start(e)])
        s0 = e
    return [x for x in out if x.strip()]


def unit_starts(text, units):
    """단위마다 원문 시작 위치. 단위는 원문 글자를 공백만 바꿔 담고 있으므로 공백을 뺀 글자 수로 맞춘다."""
    idx = [i for i, ch in enumerate(text) if not ch.isspace()]
    out, n = [], 0
    for u in units:
        out.append(idx[n])
        n += len("".join(u.split()))
    if n != len(idx):
        raise ValueError("단위 글자가 원문과 다르다")
    return out
