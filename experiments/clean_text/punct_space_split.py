"""문장부호 앞 공백이 문장 분리에 주는 영향(tests 전용, 2026-10-27).

  source env.sh && PYTHONPATH=src .venv311/bin/python experiments/clean_text/punct_space_split.py

문장부호 앞 공백(' ,' ' .' ' ;' ' :' ' )')이 있는 문단(수식 밖 기준)을 데이터셋마다 무작위 N개 골라, 지금 글과 '수식 밖 문장부호 앞 공백을 지운 글'을
같은 공용 문장 분리(chunking.sentences.split_units: 영어 nltk + 보정, 한국어 Kiwi)로 나눠 문장 경계를 비교한다.
경계 비교는 공백을 뺀 글자 위치로 맞춘다. 공백 지우기: 수식 밖에서 낱말 뒤 공백 + [,.;:)] + (공백·끝), 단 '숫자 . 숫자'(소수)는 그대로.
출력: experiments/clean_text/out/punct_space_split.md
"""
import json, random, re, sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chunking.sentences import split_units  # noqa: E402

N = 2000
FR = re.compile(r"\$\$.*?\$\$", re.S)
PS = re.compile(r"(?<=\S) +([,.;:)])(?=\s|$)")


def fix(t):
    out, last = [], 0
    for m in FR.finditer(t):
        out.append(fix_plain(t[last:m.start()])); out.append(m.group(0)); last = m.end()
    out.append(fix_plain(t[last:]))
    return "".join(out)


def fix_plain(t):
    return PS.sub(lambda m: m.group(1) if not (m.group(1) == "." and re.match(r"\s*\d", t[m.end():]) and re.search(r"\d$", t[:m.start()].rstrip())) else m.group(0), t)


def bounds(units):
    pos, out = 0, set()
    for _, u in units[:-1]:
        pos += len("".join(u.split())); out.add(pos)
    return out


def main():
    rnd = random.Random(0)
    L = ["# 문장부호 앞 공백과 문장 분리", ""]
    for ds, lang in (("vectara", "en"), ("docx_corpus", "en"), ("allganize", "ko")):
        cand = []
        for f in sorted((ROOT / "data" / "clean_text" / ds).glob("*.json")):
            if f.name.endswith(".dropped.json"):
                continue
            x = json.loads(f.read_text(encoding="utf-8"))
            for p, m in zip(x["text"].split("\n\n"), x["paras"]):
                if m["kind"] in ("para", "list", "references") and PS.search(FR.sub(" ", p)):
                    cand.append((f.stem, m["kind"], p))
        S = rnd.sample(cand, min(N, len(cand)))
        c, ex = Counter(), {"공백 지우면 생기는 경계(지금은 놓침)": [], "공백 지우면 없어지는 경계(지금은 잘못 자름)": []}
        for d, k, p in S:
            a, b = bounds(split_units(p, lang)), bounds(split_units(fix(p), lang))
            c["문단"] += 1; c["지금 경계"] += len(a); c["고친 뒤 경계"] += len(b)
            if a != b:
                c["경계가 달라진 문단"] += 1
            for name, ks in (("공백 지우면 생기는 경계(지금은 놓침)", b - a), ("공백 지우면 없어지는 경계(지금은 잘못 자름)", a - b)):
                c[name] += len(ks)
                for q in sorted(ks)[:1]:
                    flat = fix(p) if "생기는" in name else p
                    # 공백 뺀 위치 q를 원문 위치로
                    i = n = 0
                    while i < len(flat) and n < q:
                        n += not flat[i].isspace(); i += 1
                    if len(ex[name]) < 300:
                        ex[name].append((d, k, flat[max(0, i - 70):i] + " ‖ " + flat[i:i + 50]))
        L += [f"## {ds} ({lang}) - 후보 문단 {len(cand):,}개 중 {c['문단']:,}개", "", "| 항목 | 수 |", "|---|---|"] + \
             [f"| {k} | {v:,} |" for k, v in c.items()] + [""]
        for name, v in ex.items():
            L += [f"### {name} 예시(무작위 8개 / {len(v)})", ""] + [f"- [{d[:28]} {k}] `{s}`".replace("\n", " ⏎ ") for d, k, s in rnd.sample(v, min(8, len(v)))] + [""]
    (HERE / "out" / "punct_space_split.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
