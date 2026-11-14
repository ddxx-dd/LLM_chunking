"""개선판 C 시험(tests 전용, 2026-11-13): struct(section_struct)의 뼈대 그대로 + 큰 절 안에서만 Ward.

  - 절(하위 절 포함) ≤ θ → 통째로(struct와 같음), 절 경계를 넘는 합치기 없음(struct와 같음)
  - struct가 크기로 채우는 구간(잎 절 / 큰 절의 머리 부분) → tree_ward.dp_ranges: min Σ[SSE + λ], 각 청크 ≤ θ (개수도 λ가 정함)
단위·트리·처리 순서는 section_struct.solve를 그대로 쓰고 packer만 바꾼다.
"""
import numpy as np

from chunking import section_struct as SS
from chunking import tree_ward as TW


def ranges(text, srec, units, V, lam, theta=400):
    tok = [u["tok"] for u in units]; so = [bool(u["copies"]) for u in units]
    ih = [u["head"] and not u["glued_head"] for u in units]
    tk = np.asarray(tok, float)
    packer = lambda a, b: [(a + i, a + j) for i, j in TW.dp_ranges(tk[a:b].tolist(), V[a:b], theta, lam, so[a:b])]  # noqa: E731
    rg = SS.solve(SS.build_tree(text, srec, units), tok, theta, so, SS.para_starts(text, units), ih, packer=packer)
    assert rg[0][0] == 0 and rg[-1][1] == len(units) and all(x[1] == y[0] for x, y in zip(rg, rg[1:]))
    return rg


def struct_ranges(text, srec, units, theta=400):
    tok = [u["tok"] for u in units]; so = [bool(u["copies"]) for u in units]
    ih = [u["head"] and not u["glued_head"] for u in units]
    return SS.solve(SS.build_tree(text, srec, units), tok, theta, so, SS.para_starts(text, units), ih)
