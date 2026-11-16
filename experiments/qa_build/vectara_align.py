"""vectara 공식 절(Mistral OCR 마크다운) → 우리 clean_text 범위 찾기 방법 비교(tests 전용, 2026-10-28, 읽기만).

  source env.sh && PYTHONPATH=src .venv311/bin/python -W ignore experiments/qa_build/vectara_align.py

정답 범위가 없으므로 방법 중립 기준으로 비교한다. 낱말 = 영문자 2글자 이상(소문자), 공식 절의 $…$ 수식·마크다운 표시는 뺀다.
방법
  NGn  공식 절의 연속 n낱말이 우리 텍스트에 그대로 있는 자리(표지)를 모두 찾고, 절 길이의 1.5배 창에 표지가 가장 많이 모인 곳 →
       첫 표지 ~ 마지막 표지 + n 을 범위로, 걸친 문단 전체로 넓힘. 표지가 5개 미만이면 실패
  HEAD 공식 코퍼스의 절 순서를 써서, 이 절의 제목 줄과 같은 문단 첫 줄(숫자·글자만 비교)부터 다음 공식 절 제목 줄 직전 문단까지.
       제목이 없거나(첫 줄이 '#'가 아님) 우리 텍스트에서 못 찾으면 실패. 다음 절 제목을 못 찾으면 그다음 절 제목, 끝까지 없으면 실패
  HEAD+NGn  HEAD가 되면 HEAD, 아니면 NGn
기준(질문마다)
  절 재현율 = 공식 절 낱말(종류) 중 범위에 있는 비율 / 정밀도 = 범위 낱말(종류) 중 공식 절에 있는 비율
  길이비 = 범위 낱말 수 / 절 낱말 수, 적정 = 0.7~1.5
  정답 포함 = 정답 낱말(불용어 제외) 중 범위에 있는 것 / 문서 전체에 있는 것
출력: experiments/qa_build/out/vectara_align.md
"""
import json
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORD = re.compile(r"[a-z]{2,}")
MATH = re.compile(r"\$\$.*?\$\$|\$[^$]*\$", re.S)
STOP = set("the a an and or of to in on for with by is are was were be been as at from that this these those it its their they them which "
           "who what when where how not no can may must will would should also than then there such other any all each has have had do does "
           "into over under about between more most less if but so we our us".split())
NS = (5, 8, 12)


def toks(t):
    return WORD.findall(MATH.sub(" ", t.lower()))


def ctoks(text):
    """우리 텍스트 낱말 + 글자 시작 위치."""
    return [(m.group(0), m.start()) for m in WORD.finditer(text.lower())]


def para_bounds(text):
    out, pos = [], 0
    for p in text.split("\n\n"):
        out.append((pos, pos + len(p)))
        pos += len(p) + 2
    return out


def widen(bounds, a, b):
    """글자 구간 [a, b)에 걸친 문단 전체 → (시작 문단, 끝 문단)."""
    ps = [i for i, (s, e) in enumerate(bounds) if e > a and s < b]
    return (ps[0], ps[-1]) if ps else None


def ng_index(ct, n):
    """문서 n낱말 → 위치 목록(문서마다 한 번만 만든다)."""
    pos = defaultdict(list)
    words = [w for w, _ in ct]
    for i in range(len(words) - n + 1):
        pos[tuple(words[i:i + n])].append(i)
    return pos


def ng_region(sec, ct, n, bounds, pos):
    L = len(sec)
    if L < n:
        return None
    hits = sorted(p for i in range(L - n + 1) for p in pos.get(tuple(sec[i:i + n]), ()))
    if len(hits) < 5:
        return None
    W = int(1.5 * L) + n
    best, j = (0, 0, 0), 0
    for i in range(len(hits)):
        while hits[i] - hits[j] > W:
            j += 1
        if i - j + 1 > best[0]:
            best = (i - j + 1, j, i)
    a, b = hits[best[1]], hits[best[2]] + n - 1
    return widen(bounds, ct[a][1], ct[b][1] + 1)


def norm_head(line):
    return " ".join(re.findall(r"[a-z0-9]+", MATH.sub(" ", line.lower())))


def head_region(sections, sid, paras):
    titles = [norm_head(s["text"].split("\n", 1)[0]) if s["text"].lstrip().startswith("#") else "" for s in sections]
    idx = next((k for k, s in enumerate(sections) if s["section_id"] == sid), None)
    if idx is None or not titles[idx]:
        return None
    first = [norm_head(p.split("\n", 1)[0]) for p in paras]
    start = next((i for i, f in enumerate(first) if f == titles[idx]), None)
    if start is None:
        return None
    for k in range(idx + 1, len(sections)):
        if titles[k]:
            nxt = next((i for i in range(start + 1, len(first)) if first[i] == titles[k]), None)
            if nxt is not None:
                return (start, nxt - 1)
    return None


def main():
    R = [json.loads(x) for x in (ROOT / "data" / "qa" / "vectara.jsonl").read_text(encoding="utf-8").splitlines()]
    R = sorted((r for r in R if not r.get("excluded")), key=lambda r: r["doc_id"])
    corpus = ROOT / "data" / "raw" / "vectara_pdf" / "_meta" / "corpus"
    res = defaultdict(list)
    fails = defaultdict(list)
    agree = Counter()
    cache = {}
    for r in R:
        d = r["doc_id"]
        if d not in cache:
            x = json.loads((ROOT / "data" / "clean_text" / "vectara" / f"{d}.json").read_text(encoding="utf-8"))
            sections = json.loads((corpus / f"{d}.json").read_text(encoding="utf-8"))["sections"]
            ct = ctoks(x["text"])
            cache = {d: (x["text"], ct, para_bounds(x["text"]), x["text"].split("\n\n"), sections, {n: ng_index(ct, n) for n in NS})}
            if len(res["HEAD"]) % 200 < 6:
                print(f"진행 {len(res['HEAD'])}/{len(R)}", flush=True)
        text, ct, bounds, paras, sections, idx = cache[d]
        sec = toks(r["evidence"]["text"])
        secset = set(sec)
        ans = {w for w in toks(r["answer"]) if w not in STOP}
        docset = {w for w, _ in ct}
        regions = {f"NG{n}": ng_region(sec, ct, n, bounds, idx[n]) for n in NS}
        regions["HEAD"] = head_region(sections, r["evidence"]["section_id"], paras)
        for n in NS:
            regions[f"HEAD+NG{n}"] = regions["HEAD"] or regions[f"NG{n}"]
        for m, g in regions.items():
            if g is None:
                res[m].append(None)
                if len(fails[m]) < 6:
                    fails[m].append((r["qid"][:8], d, r["evidence"]["text"][:90]))
                continue
            rt = toks("\n\n".join(paras[g[0]:g[1] + 1]))
            rs = set(rt)
            a_in, a_doc = len(ans & rs), len(ans & docset)
            res[m].append((len(secset & rs) / max(1, len(secset)), len(secset & rs) / max(1, len(rs)), len(rt) / max(1, len(sec)),
                           a_in / a_doc if a_doc else None))
        if regions["HEAD"] and regions["NG8"]:
            h, g = regions["HEAD"], regions["NG8"]
            inter = max(0, min(h[1], g[1]) - max(h[0], g[0]) + 1)
            agree["둘 다 찾음"] += 1
            agree["문단 겹침 50% 이상"] += inter >= 0.5 * max(h[1] - h[0] + 1, g[1] - g[0] + 1)
    L = ["# vectara 공식 절 → clean_text 범위 찾기 비교", "", f"질문 {len(R)}개(사용), 문서 {len({r['doc_id'] for r in R})}편", "",
         "| 방법 | 찾음 | 절 재현율(중앙) | 정밀도(중앙) | 길이비 적정(0.7~1.5) | 정답 낱말 포함(중앙) | 정답 포함 0.8 미만 |", "|---|---|---|---|---|---|---|"]
    for m in [f"NG{n}" for n in NS] + ["HEAD"] + [f"HEAD+NG{n}" for n in NS]:
        ok = [x for x in res[m] if x]
        aa = [x[3] for x in ok if x[3] is not None]
        L.append(f"| {m} | {len(ok)} ({len(ok) / len(R):.1%}) | {st.median(x[0] for x in ok):.3f} | {st.median(x[1] for x in ok):.3f} | "
                 f"{sum(0.7 <= x[2] <= 1.5 for x in ok) / len(ok):.1%} | {st.median(aa):.3f} | {sum(a < 0.8 for a in aa)} |")
    L += ["", f"HEAD와 NG8이 둘 다 찾은 질문 {agree['둘 다 찾음']}개 중 범위 문단이 50% 이상 겹침 {agree['문단 겹침 50% 이상']}개", "", "## 실패 예시", ""]
    for m in ("NG8", "HEAD", "HEAD+NG8"):
        L += [f"- {m}:"] + [f"  - {q} {d} `{t!r}`" for q, d, t in fails[m]]
    out = HERE / "out" / "vectara_align.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
