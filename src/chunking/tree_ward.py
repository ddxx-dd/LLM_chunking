"""tree_ward: 우리 청커(2026-11-13 개선판 C) — 구조 청커(section_struct)의 뼈대 그대로 + 큰 절 안에서만 Ward로 자르기.

구조(section_struct와 같은 코드)
  단위  문단 ≤ θ → 한 단위(넘으면 줄 → 문장 → 토큰), 표(+캡션) ≤ θ → 한 단위(넘으면 행 조각 + 캡션·머리 행 복사), 제목 줄은 다음 단위에 붙임.
  트리  구조 파일 제목 수준(수준이 하나뿐이면 번호 깊이로 보완).
  흐름  절(하위 절 포함) ≤ θ → 통째로 한 청크, 넘으면 하위 절로 내려감. 절 경계를 넘는 합치기 없음.
struct와 다른 점(하나)
  struct가 크기로 채우는 구간(하위 절 없는 큰 절, 큰 절의 머리 부분)을 앞에서부터 θ까지 채우는 대신
  min Σ_청크 [SSE + λ] (청크 ≤ θ, 복사 단위는 청크 맨 앞)로 나눈다 — 자르는 위치와 개수를 의미(문단 임베딩)가 정한다.
  SSE = M − ‖S‖²/M (M = 토큰 수, S = 토큰 가중 bge-m3 벡터 합, Ward 1963; 선형 커널 KCP, Arlot 외 JMLR 2019), 동적 계획법으로 정확한 최적해.
λ   데이터셋마다 개발 질문으로 고른다(scripts/tree_ward_tune.py). θ 기본 400(struct max_tokens와 같음).
근거  소제목을 지운 구간에서 개수를 맞춰 주면 이 식이 TextTiling·정규화 컷·균등·무작위보다 진짜 소제목 경계를 잘 찾음(2026-11-12 tests 검증).
이전 판(제목 트리 합치기, 팔꿈치 λ, θ 1,024)은 git 기록(2026-11-12)에 있다.
"""
import numpy as np

from chunking import section_struct as SS
from preprocess import structure as S

THETA = 400


def dp_ranges(tokens, V, theta, lam, start_only):
    """min Σ [SSE + λ], 단위 둘 이상인 청크 ≤ θ, start_only 단위는 청크 맨 앞에만 → [(i, j)] (정확한 동적 계획법)."""
    n = len(tokens)
    if n == 0:
        return []
    m = np.asarray(tokens, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    Mc = np.concatenate([[0.0], np.cumsum(m)])
    Sc = np.vstack([np.zeros((1, V.shape[1])), np.cumsum(m[:, None] * V, axis=0)])
    SS_ = np.einsum("ij,ij->i", Sc, Sc)
    best = np.full(n + 1, np.inf); best[0] = 0.0
    arg = np.zeros(n + 1, dtype=np.int64)
    lo, last_so = 0, 0
    for j in range(1, n + 1):
        if start_only[j - 1]:
            last_so = j - 1
        while Mc[j] - Mc[lo] > theta and lo < j - 1:
            lo += 1
        i = np.arange(max(lo, last_so), j)
        mass = Mc[j] - Mc[i]
        sse = mass - (SS_[j] + SS_[i] - 2 * (Sc[i] @ Sc[j])) / mass
        cost = best[i] + sse + lam
        k = int(np.argmin(cost))
        best[j], arg[j] = cost[k], i[k]
    out, j = [], n
    while j > 0:
        out.append((int(arg[j]), j)); j = int(arg[j])
    return out[::-1]


def chunk_spans(text, encode, count_tokens, lam, theta=THETA, srec=None, lang="en"):
    """텍스트 → 청크 [{main: (s, e), copies: [(s, e)…], path}] (원문 위치, 복사본 = 캡션·머리 행)."""
    if not text.strip():
        return []
    if srec is None:
        srec = S.for_text(text)
    units = SS.struct_units(text, srec, count_tokens, lang, theta)
    if not units:
        return []
    tok = [u["tok"] for u in units]
    so = [bool(u["copies"]) for u in units]
    is_head = [u["head"] and not u["glued_head"] for u in units]
    root = SS.build_tree(text, srec, units)
    V = None

    def packer(a, b):
        nonlocal V
        if V is None:
            V = np.asarray(encode([u["text"] for u in units]), dtype=np.float64)
            V /= np.linalg.norm(V, axis=1, keepdims=True)
        return [(a + i, a + j) for i, j in dp_ranges(tok[a:b], V[a:b], theta, lam, so[a:b])]

    rg = SS.solve(root, tok, theta, so, SS.para_starts(text, units), is_head, packer=packer)
    assert rg[0][0] == 0 and rg[-1][1] == len(units) and all(x[1] == y[0] for x, y in zip(rg, rg[1:]))
    return [{"main": (units[i]["main"][0], units[j - 1]["main"][1]), "copies": list(units[i]["copies"]), "path": SS.path_of(root, i, j)}
            for i, j in rg]


def chunk_text(text, c):
    return "\n".join([text[a:b] for a, b in c["copies"]] + [text[c["main"][0]:c["main"][1]]])


def chunk(text, encode, count_tokens, lam, theta=THETA, lang="en"):
    return [chunk_text(text, c) for c in chunk_spans(text, encode, count_tokens, lam, theta, lang=lang)]
