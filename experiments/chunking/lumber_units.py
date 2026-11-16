"""lumber 코사인 판 + 거대 문단 단위 나누기 시험(tests 전용, 2026-10-27 사용자 결정, 검증 뒤 src/chunking/semantic_lumber.py로 이식).

  source env.sh && PYTHONPATH=src .venv311/bin/python experiments/chunking/lumber_units.py

단위: 문단('\\n\\n') 하나 = 단위 하나. θ를 넘는 문단(표·수식만 있는 문단 제외)은 줄(chunking.sentences.lines, 접힌 줄은 이음)로,
  θ를 넘는 줄은 문장(preprocess.sentences.split)으로 나눠 각각 단위로 넣는다. θ를 넘는 문장·표·수식 문단은 단위 하나 그대로 → lumber가 혼자 청크로.
  제목 줄을 다음 줄에 붙이는 규칙은 쓰지 않는다(사용자 결정).
자르기: lumber_split.py 그대로(θ 700, α 0.5). 청크 글 = 단위를 앞 구분자('\\n\\n' / '\\n' / ' ')로 다시 이은 것.
검증
  1 원문 보존: 청크는 원문을 그대로 잘라 낸 부분(단위 시작 위치로 자름) → 청크마다 원문의 부분 문자열, 이으면 공백만 빼고 원문
  2 크기: θ를 넘는 청크는 단위 하나짜리(표·수식 문단·θ 초과 문장)뿐
  3 시험판과 같음: θ 초과 문단이 없는 문서는 문단 단위 시험판(lumber_split)과 청크가 똑같음
  4 거대 문단: 몇 개가 어떻게 나뉘었고, 청크 경계가 거대 문단 안에 몇 번 생겼는지 + 예시
출력: experiments/chunking/out/lumber_units.md
"""
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
from lumber_split import ALPHA, THETA, lumber_split  # noqa: E402
from chunking.sentences import is_formula, is_table, lines, paragraphs  # noqa: E402
from preprocess.sentences import split  # noqa: E402


def make_units(text, count, lang="en", theta=THETA):
    """텍스트 → [(단위 글, 앞 구분자, 출처 문단 번호)]. 첫 단위의 앞 구분자는 ''."""
    paras = paragraphs(text)
    pt = count(paras)
    out = []
    for pi, (p, t) in enumerate(zip(paras, pt)):
        if t <= theta or is_table(p) or is_formula(p):
            out.append((p, "\n\n", pi))
            continue
        ls = lines(p)
        lt = count(ls)
        for k, (ln, t2) in enumerate(zip(ls, lt)):
            sep = "\n\n" if k == 0 else "\n"
            if t2 <= theta:
                out.append((ln, sep, pi))
                continue
            for i, s in enumerate(split(ln, lang)):
                out.append((s, sep if i == 0 else " ", pi))
    if out:
        out[0] = (out[0][0], "", out[0][2])
    return out


def join(units):
    return "".join(("" if k == 0 else sep) + u for k, (u, sep, _) in enumerate(units))


def starts(text, units):
    """단위마다 원문 시작 위치(공백을 뺀 글자 수로 맞춘다; 단위는 원문 글자를 공백만 바꿔 담고 있다)."""
    idx = [i for i, ch in enumerate(text) if not ch.isspace()]
    out, n = [], 0
    for u, _, _ in units:
        out.append(idx[n])
        n += len("".join(u.split()))
    assert n == len(idx), "단위 글자가 원문과 다름"
    return out


def chunk(text, encode, count, lang="en", theta=THETA, alpha=ALPHA, return_detail=False):
    units = make_units(text, count, lang, theta)
    if not units:
        return ([], units, []) if return_detail else []
    T = count([u for u, _, _ in units])
    E = np.asarray(encode([u for u, _, _ in units]), dtype=np.float32)
    rg, _ = lumber_split(T, E, theta, alpha)
    st = starts(text, units) + [len(text)]
    chunks = [text[st[i]:st[j]].strip() for i, j in rg]          # 청크 = 원문을 그대로 잘라 낸 부분(공백·줄바꿈 그대로)
    return (chunks, units, rg) if return_detail else chunks


def norm(t):
    return " ".join(t.split())


def main():
    from chunking.embeddings import default_encode
    from common.models import make_token_counter
    from preprocess import longbench
    count, encode = make_token_counter(), default_encode()
    rnd = random.Random(0)
    docs = []
    for ds, lang, n in (("vectara", "en", 60), ("docx_corpus", "en", 30), ("allganize", "ko", 15)):
        fs = [f for f in sorted((ROOT / "data" / "clean_text" / ds).glob("*.json")) if not f.name.endswith(".dropped.json")]
        docs += [(ds, lang, f.stem, json.loads(f.read_text(encoding="utf-8"))["text"]) for f in rnd.sample(fs, n)]
    for ds, n in (("narrativeqa", 3),):  # HotpotQA 20편은 2026-10-27 삭제(검증 당시엔 포함)
        docs += [(ds, "en", b["doc_id"], b["text"]) for b in rnd.sample(longbench.documents(ds), n)]
    L = [f"# lumber + 거대 문단 단위 나누기 검증 (θ {THETA}, α {ALPHA})", ""]
    agg = {}
    ex = []
    for ds, lang, d, text in docs:
        chunks, units, rg = chunk(text, encode, count, lang, return_detail=True)
        a = agg.setdefault(ds, dict(문서=0, 문단=0, 거대문단=0, 나뉜거대문단=0, 단위=0, 청크=0, 원문보존실패=0, θ초과청크=0, θ초과청크_단위여럿=0,
                                    거대문단없는문서=0, 시험판과다름=0, 거대문단안경계=0, 토큰=[]))
        paras = paragraphs(text)
        pt = count(paras)
        big = [i for i, t in enumerate(pt) if t > THETA]
        a["문서"] += 1; a["문단"] += len(paras); a["거대문단"] += len(big); a["단위"] += len(units); a["청크"] += len(chunks)
        a["나뉜거대문단"] += sum(1 for i in big if sum(1 for *_, pi in units if pi == i) > 1)
        if "".join("".join(chunks).split()) != "".join(text.split()) or any(c not in text for c in chunks):
            a["원문보존실패"] += 1
        ct = count(chunks)
        a["토큰"] += ct
        for (i, j), t in zip(rg, ct):
            if t > THETA:
                a["θ초과청크"] += 1
                a["θ초과청크_단위여럿"] += j - i > 1
        if not big:
            a["거대문단없는문서"] += 1
            T = count(paras)
            old, _ = lumber_split(T, np.asarray(encode(paras), dtype=np.float32))
            if [norm("\n\n".join(paras[i:j])) for i, j in old] != [norm(c) for c in chunks]:
                a["시험판과다름"] += 1
        for i, j in rg[:-1]:
            if units[j - 1][2] == units[j][2]:              # 자른 자리 앞뒤 단위가 같은 문단에서 나옴 = 거대 문단 안 경계
                a["거대문단안경계"] += 1
                ex.append((ds, d, units[j][1], units[j - 1][0][-120:], units[j][0][:100]))
    L += ["| 데이터셋 | 문서 | 문단 | 거대 문단(θ 초과) | 그중 나뉨 | 단위 | 청크 | 평균·중앙 토큰 | θ 초과 청크(그중 단위 여럿) | 원문 보존 실패 | 거대 문단 없는 문서 → 시험판과 다름 | 거대 문단 안 경계 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for ds, a in agg.items():
        t = np.array(a["토큰"])
        L.append(f"| {ds} | {a['문서']} | {a['문단']:,} | {a['거대문단']} | {a['나뉜거대문단']} | {a['단위']:,} | {a['청크']:,} | {t.mean():.0f} · {np.median(t):.0f} | "
                 f"{a['θ초과청크']} ({a['θ초과청크_단위여럿']}) | {a['원문보존실패']} | {a['거대문단없는문서']} → {a['시험판과다름']} | {a['거대문단안경계']} |")
    L += ["", f"## 거대 문단 안에서 잘린 자리(무작위 15 / {len(ex)}) - 앞 청크 끝 ‖ 다음 청크 시작, [앞 구분자]", ""]
    for ds, d, sep, x, y in rnd.sample(ex, min(15, len(ex))):
        L.append(f"- [{ds} {d[:24]}] [{sep!r}] …`{x}` ‖ `{y}`".replace("\n", " ⏎ "))
    (HERE / "out" / "lumber_units.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
    import os
    os._exit(0)
