"""recursive: LangChain RecursiveCharacterTextSplitter 기본 구현 그대로(구분자 '\\n\\n' → '\\n' → ' ' → '').

unit='char'(실험 1): 길이 = 글자 수(LangChain 기본).
unit='token'(2026-11-11 본 기준선, 256토큰): LangChain 공식 방법 from_huggingface_tokenizer와 같은 길이(len(tokenizer.tokenize(글)),
  특수 토큰 없음, bge-m3 토크나이저). 다만 비어 있지 않은 조각은 최소 1토큰(0토큰 제어 문자가 두 청크에 겹쳐 나오는 문제 방지). 분할 규칙은 그대로.
"""
_SPL = {}


def chunk(text, chunk_size, chunk_overlap=0, unit="char"):
    """텍스트 → 청크 문자열 목록."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    if unit == "token":
        key = (chunk_size, chunk_overlap)
        if key not in _SPL:
            from chunking.fixed import _tokenizer
            tok = _tokenizer()
            # from_huggingface_tokenizer와 같은 길이 함수(len(tokenize)), 다만 비어 있지 않은 조각은 최소 1토큰:
            # 0토큰 조각(제어 문자 '\x12' 등, vectara 수식)은 LangChain 합치기에서 겹침 0이어도 다음 청크 앞에 다시 붙어 글자가 두 번 나옴(2026-11-11 실측)
            _SPL[key] = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap,
                                                       length_function=lambda t: max(len(tok.tokenize(t)), 1 if t else 0))
        return _SPL[key].split_text(text)
    return RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap).split_text(text)
