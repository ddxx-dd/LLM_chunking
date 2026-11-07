"""semantic_lumber: LumberChunker(arXiv 2406.17526) 틀에서 LLM 판단을 bge-m3 코사인으로 바꾼 청커(2026-10-27, 옛 advanced_semantic 동적 계획법 판을 대신함).

시험·검증: tests/chunking/lumber_split.py(자르기), split_variants.py(α 비교), lumber_units.py(거대 문단 단위 나누기, out/lumber_units.md)
단위  문단('\\n\\n') 하나 = 단위 하나. θ를 넘는 문단은(표·수식만 있는 문단 제외) 줄(chunking.sentences.lines, 접힌 줄은 이음)로,
      θ를 넘는 줄은 문장(preprocess.sentences.split)으로 나눠 각각 단위로 넣는다. θ를 넘는 문장·표·수식 문단은 단위 하나 그대로.
자르기(반복)
  1 s부터 단위를 모아 토큰 합이 θ를 처음 넘게 만드는 단위 m까지를 그룹 [s, m]으로 (단위 s 혼자 θ 초과 → 혼자 청크 /
    남은 글이 θ 안 → 마지막 청크 / 단위 m 혼자 θ 초과 → [s, m) 청크, s = m)
  2 자리 j = s+1 … m마다 앞 덩어리 [s, j) vs 뒤 덩어리 [j, m]의 점수
      점수(j) = (1 − cos(앞, 뒤)) × [앞 토큰 × 뒤 토큰 / (앞 토큰 + 뒤 토큰)]^α
      덩어리 벡터 = 단위 벡터(단위마다 따로 인코딩)의 토큰 가중 평균. 크기 균형 항이 없으면 양 끝(문단 1개짜리 쪽) 자리가 늘 뽑힌다
  3 점수가 가장 큰 자리에서 항상 자르고 s = j
청크 글: 원문을 단위 시작 위치에서 그대로 잘라 낸 부분(공백·줄바꿈·접힌 줄 그대로). 크기 θ는 bge-m3 토큰(count_tokens).
값: θ 700, α 0.5(2026-10-21 tests/chunking/split_variants.py: α 0은 양 끝 쏠림, 1은 앞쪽 경계를 놓침). 겹침·최소 크기 없음.
"""
import numpy as np

from chunking.sentences import is_formula, is_table, lines, paragraphs
from preprocess.sentences import split

THETA = 700
ALPHA = 0.5


def make_units(text, count_tokens, lang="en", theta=THETA, protect=True):
    """텍스트 → [(단위 글, 출처 문단 번호)].
    protect=True(2026-10-27 원래 규칙): θ를 넘는 표·수식 문단은 한 단위, θ를 넘는 문장도 한 단위 그대로.
    protect=False(2026-11-07 본 실험, 사용자 결정): 표·수식 보호 없이 문단 → 줄 → 문장 → 토큰(단어 경계)으로 나눠 모든 단위 ≤ θ
      (tests/chunking/cap_check.py에서 원문 보존·상한 준수 확인, 순서는 Chroma 2024·Adaptive Chunking 2026의 구분자 순서와 같음)."""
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


def segment(tokens, emb, theta=THETA, alpha=ALPHA):
    """단위별 토큰 수·벡터(길이 1) → 청크 범위 [(i, j)] (j 미포함)."""
    n = len(tokens)
    T = np.asarray(tokens, float)
    tok = np.concatenate([[0], np.cumsum(T)])
    S = np.concatenate([np.zeros((1, emb.shape[1])), np.cumsum(emb.astype(np.float64) * T[:, None], axis=0)])

    def mean(a, b):
        v = (S[b] - S[a]) / max(tok[b] - tok[a], 1e-12)
        return v / (np.linalg.norm(v) + 1e-12)

    out, s = [], 0
    while s < n:
        if T[s] > theta:
            out.append((s, s + 1)); s += 1
            continue
        m = int(np.searchsorted(tok, tok[s] + theta, side="right")) - 1
        if m >= n:
            out.append((s, n)); break
        if T[m] > theta:
            out.append((s, m)); s = m
            continue
        js = np.arange(s + 1, m + 1)
        sims = np.array([mean(s, j) @ mean(j, m + 1) for j in js])
        bal = (tok[js] - tok[s]) * (tok[m + 1] - tok[js]) / (tok[m + 1] - tok[s])
        cut = int(js[np.argmax((1 - sims) * bal ** alpha)])
        out.append((s, cut)); s = cut
    return out


def chunk(text, encode, count_tokens, lang="en", theta=THETA, alpha=ALPHA, return_ranges=False):
    """텍스트 → 청크 문자열 목록. encode: 글 목록 → 길이 1 벡터, count_tokens: 글 목록 → 토큰 수 목록.
    return_ranges면 (청크, 단위 글, 범위)."""
    units = make_units(text, count_tokens, lang, theta)
    if not units:
        return ([], [], []) if return_ranges else []
    us = [u for u, _ in units]
    ranges = segment(count_tokens(us), np.asarray(encode(us), dtype=np.float32), theta, alpha)
    st = unit_starts(text, us) + [len(text)]
    chunks = [text[st[i]:st[j]].strip() for i, j in ranges]
    return (chunks, us, ranges) if return_ranges else chunks
