"""fixed: 고정 길이 분할.

unit='char'(실험 1): LangChain CharacterTextSplitter. separator=''(기본)이면 글자 단위로 chunk_size 글자씩 채운다.
  separator를 주면 LangChain 기본 동작대로 그 구분자로 나눈 조각을 chunk_size 글자까지 묶는다.
unit='token'(2026-11-11 본 기준선, 256토큰): bge-m3 토크나이저로 원문을 토큰으로 바꿔 chunk_size 토큰마다 자른다
  (LangChain TokenTextSplitter와 같은 창 나누기; 다만 토큰을 글로 되돌리지 않고 토큰의 원문 시작 위치에서 원문을 잘라 내
  청크 = 원문 그대로, 문장·문단 경계를 보지 않음). 겹침은 chunk_overlap 토큰.
"""
_TOK = None


def _tokenizer():
    global _TOK
    if _TOK is None:
        from common.models import get_tokenizer
        _TOK = get_tokenizer()
        _TOK.model_max_length = 10 ** 9           # 위치만 얻으므로 길이 경고를 끔(글을 자르지 않음)
    return _TOK


def token_windows(text, chunk_size, chunk_overlap=0, tokenizer=None):
    """원문 → chunk_size 토큰 창(겹침 chunk_overlap 토큰)의 원문 조각. 창 경계 = 토큰의 원문 시작 위치(빈틈없이 이어짐)."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap은 chunk_size보다 작아야 함")
    tok = tokenizer or _tokenizer()
    off = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    n = len(off)
    start = lambda k: 0 if k == 0 else (off[k][0] if k < n else len(text))  # noqa: E731
    out, s = [], 0
    while s < n:
        e = min(s + chunk_size, n)
        piece = text[start(s):start(e)].strip()
        if piece:
            out.append(piece)
        if e == n:
            break
        s = e - chunk_overlap
    return out


def chunk(text, chunk_size, chunk_overlap=0, separator="", unit="char"):
    """텍스트 → 청크 문자열 목록."""
    if unit == "token":
        return token_windows(text, chunk_size, chunk_overlap)
    from langchain_text_splitters import CharacterTextSplitter

    sp = CharacterTextSplitter(separator=separator, chunk_size=chunk_size, chunk_overlap=chunk_overlap, length_function=len)
    return sp.split_text(text)
