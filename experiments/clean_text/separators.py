"""clean_text 구분자 점검(tests 전용, 2026-10-27): '\\n\\n'(문단)·'\\n'(문단 안 줄)·공백이 청커가 쓰기에 알맞게 들어갔는지.

  source env.sh && PYTHONPATH=src .venv311/bin/python experiments/clean_text/separators.py

A 문단 경계: 빈 문단, '\\n'이 3개 이상 연속, 문단 앞뒤 공백·줄바꿈, paras 수 = 문단 수
B 문단 안 '\\n': 종류별로 '\\n'이 있는 문단 비율·줄 수. 줄바꿈 하나하나를 분류
   제목 줄(다음 줄 앞의 짧은 줄, 문장 끝 기호 없음) / 목록·표·참고문헌·목차 줄 / 문장 끝 뒤 줄바꿈 /
   **문장 중간 줄바꿈**(앞 줄이 문장 끝 기호 없이 끝나고 다음 줄이 소문자로 시작 - 문장이 끊긴 것) / 그 밖
C 공백: 탭, '\\r', 두 칸 이상 공백, 줄 끝·줄 앞 공백, 폭 없는 문자·NBSP, 문장부호 앞 공백(' ,' ' .' ' ;' ' :' ' )')
출력: experiments/clean_text/out/separators.md (집계 + 항목별 무작위 예시)
"""
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
END = re.compile(r"[.!?:;)\]\"'”’…。다요까함음임됨]\s*$")
ITEMISH = re.compile(r"^\s*([-•·▪◦*–]|\(?\d{1,3}[.)]|\(?[a-zA-Z][.)]\s|[ivx]{1,4}[.)]|[가-하][.)]|[①-⑳□■○●◇◆※])")
ZW = re.compile(r"[​-‏⁠﻿ ]")
PUNCT_SP = re.compile(r"\S (,|\.(?!\d)|;|:|\))(?=\s|$)")


def classify(prev, nxt, kind):
    if kind in ("list", "table", "references", "toc"):
        return f"{kind} 줄"
    if prev.lstrip().startswith("|") or nxt.lstrip().startswith("|"):
        return "표 줄"
    if ITEMISH.match(nxt):
        return "목록 항목 줄"
    if not END.search(prev) and len(prev.split()) <= 12:
        return "제목 줄(짧은 줄 뒤)"
    if END.search(prev):
        return "문장 끝 뒤 줄바꿈"
    if re.match(r"^\s*[a-z]", nxt):
        return "문장 중간 줄바꿈(!)"
    return "그 밖(앞 줄 문장 끝 없음, 다음 줄 대문자 등)"


def main():
    rnd = random.Random(0)
    L = ["# clean_text 구분자 점검(v6)", ""]
    for ds in ("vectara", "docx_corpus", "allganize"):
        A, B, C = Counter(), defaultdict(Counter), Counter()
        ex = defaultdict(list)
        nparas = Counter()
        for f in sorted((ROOT / "data" / "clean_text" / ds).glob("*.json")):
            if f.name.endswith(".dropped.json"):
                continue
            x = json.loads(f.read_text(encoding="utf-8"))
            t = x["text"]
            P = t.split("\n\n")
            A["문서"] += 1
            A["문단"] += len(P)
            A["paras 수 ≠ 문단 수"] += len(P) != len(x["paras"])
            A["'\\n' 3개 이상 연속"] += len(re.findall(r"\n{3,}", t))
            A["문서 앞뒤 공백·줄바꿈"] += t != t.strip()
            for p, m in zip(P, x["paras"]):
                k = m["kind"]
                nparas[k] += 1
                if not p.strip():
                    A["빈 문단"] += 1
                if p != p.strip():
                    A["문단 앞뒤 공백·줄바꿈"] += 1
                    ex["문단 앞뒤 공백"].append((f.stem, repr(p[:60]) + " … " + repr(p[-40:])))
                lines = p.split("\n")
                if len(lines) > 1:
                    B[k]["줄바꿈 있는 문단"] += 1
                    B[k]["줄바꿈 수"] += len(lines) - 1
                    for a, b in zip(lines, lines[1:]):
                        cls = classify(a, b, k)
                        B[k][cls] += 1
                        if len(ex[f"{k}:{cls}"]) < 400:
                            ex[f"{k}:{cls}"].append((f.stem, f"…{a[-70:]!r} ⏎ {b[:70]!r}"))
                    for l in lines:
                        if not l.strip():
                            C["빈 줄(문단 안)"] += 1
                C["탭"] += p.count("\t")
                C["'\\r'"] += p.count("\r")
                C["두 칸 이상 공백"] += len(re.findall(r"(?<=\S) {2,}(?=\S)", p))
                C["줄 끝 공백"] += len(re.findall(r" +\n", p)) + p.endswith(" ")
                C["줄 앞 공백"] += len(re.findall(r"\n +", p)) + p.startswith(" ")
                C["폭 없는 문자·NBSP"] += len(ZW.findall(p))
                n = len(PUNCT_SP.findall(p))
                C["문장부호 앞 공백"] += n
                if n and len(ex["문장부호 앞 공백"]) < 400:
                    mm = PUNCT_SP.search(p)
                    ex["문장부호 앞 공백"].append((f.stem, repr(p[max(0, mm.start() - 50):mm.end() + 30])))
                if "\t" in p and len(ex["탭"]) < 400:
                    i = p.index("\t"); ex["탭"].append((f.stem, repr(p[max(0, i - 50):i + 40])))
                if re.search(r"(?<=\S) {2,}(?=\S)", p) and len(ex["두 칸 이상 공백"]) < 400:
                    mm = re.search(r"(?<=\S) {2,}(?=\S)", p); ex["두 칸 이상 공백"].append((f.stem, repr(p[max(0, mm.start() - 50):mm.end() + 30])))
        L += [f"## {ds} (문서 {A['문서']}, 문단 {A['문단']:,})", "", "### A 문단 경계", "",
              "| 항목 | 수 |", "|---|---|"] + [f"| {k} | {v:,} |" for k, v in A.items() if k not in ("문서", "문단")]
        L += ["", "### B 문단 안 '\\n'(종류별)", "", "| 종류 | 문단 | '\\n' 있는 문단 | 줄바꿈 | 분류(줄바꿈 수) |", "|---|---|---|---|---|"]
        for k in sorted(nparas, key=lambda k: -nparas[k]):
            b = B[k]
            parts = ", ".join(f"{c} {v:,}" for c, v in b.most_common() if c not in ("줄바꿈 있는 문단", "줄바꿈 수"))
            L.append(f"| {k} | {nparas[k]:,} | {b['줄바꿈 있는 문단']:,} ({b['줄바꿈 있는 문단'] / max(1, nparas[k]):.0%}) | {b['줄바꿈 수']:,} | {parts} |")
        L += ["", "### C 공백", "", "| 항목 | 수 |", "|---|---|"] + [f"| {k} | {v:,} |" for k, v in C.items()]
        L += ["", "### 예시(항목마다 무작위 6개)", ""]
        for key in sorted(ex):
            if key.endswith("목록 줄") or key.endswith("표 줄") or key.endswith("references 줄") or key.endswith("toc 줄"):
                continue
            L.append(f"- **{key}**")
            for d, s in rnd.sample(ex[key], min(6, len(ex[key]))):
                L.append(f"  - [{d[:30]}] {s}")
        L.append("")
    (HERE / "out" / "separators.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(l for l in L if not l.startswith("  - ")))


if __name__ == "__main__":
    main()
