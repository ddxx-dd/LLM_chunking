"""영어 문장 분리 보정 시험(tests 전용, 2026-10-27): ',' '.' ';' ':' ')' ']'로 시작하는 문장은 앞 문장에 붙인다.

  source env.sh && PYTHONPATH=src .venv311/bin/python experiments/sent_split/punct_merge.py

왜: punct_space_split.py(experiments/clean_text) 조사에서 문장 분리기가 말줄임표 중간('{ 1 , 2 , . ‖ . . , N }')과 참고문헌 약어 뒤
  ('Rocky Mountain J. Math. ‖ , 48(8)', 'Dillon, F.R. ‖ , & Ebersole')를 자르는 것을 발견(잘린 뒤 조각이 문장부호로 시작).
  clean_text의 문장부호 앞 공백을 지우면 진짜 경계('… X and Y . ‖ Consequently')를 더 많이 잃어서, 글은 두고 분리 결과를 보정한다.
보정 위치(이식 예정): preprocess.sentences.fix_en 앞단(영어만, 한국어는 이런 오류 0건).
  + 앞 문장이 말줄임표('. .', '…')로 끝나고 다음 문장이 대문자로 시작하지 않으면 붙임(1차 시험: '→ . . ‖ x nq q of G'처럼 경계가 말줄임표 끝으로 옮겨지기만 함)
검사
  1 판정 자료(experiments/sent_split/out/v2_labels.json, 사람이 후보 경계마다 진짜인지 표시): 지금 vs 보정의 정밀도·재현율·F1
  2 코퍼스(vectara·docx·NarrativeQA 문단(검증 당시엔 HotpotQA 포함, 2026-10-27 삭제) 무작위 N개씩): 보정으로 사라지는 경계 수와 그 자리 전부 분류(뒤 조각 첫 글자) + 예시
출력: experiments/sent_split/out/punct_merge.md
"""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
from preprocess import sentences as S  # noqa: E402

N = 3000
LEAD = re.compile(r"^[,.;:)\]]")
ELLIPSIS_END = re.compile(r"(?:\.\s*\.|…)\s*$")          # 수식·목록 속 말줄임표('x 1 . . . x n', '1 , 2 , . . . , N')
NEW_START = r"[A-Z][a-z]|I\s+[a-z]{2}|I['’]|[\"“'(]"     # 새 문장 첫머리: 대문자 단어, 대명사 I, 따옴표·괄호(대문자 한 글자 'Z n' 'H q'는 수식 변수)
# 문장부호 머리 뒤에 새 문장이 이어지는 경우('. . Given this view', '... His motives', ': 40  This is more')는 머리만 앞 문장에 붙이고 나머지는 새 문장
HEAD_THEN_NEW = re.compile(r"^((?:\.\s*)+|…\s*|[:;]\s*\d{1,4}(?:[-–]\d{1,4})?\s+)(?=" + NEW_START + ")")   # 대문자 한 글자('Z n', 'H q')는 수식 변수라 새 문장으로 보지 않음
ORIG_FIX = S.fix_en


def boundaries(text, sents):
    """문장 경계 = 다음 문장 첫 글자의 원문 위치. 위치는 공백을 뺀 글자 수로 세어 맞춘다(문장 글은 공백이 정리돼 있음)."""
    idx = [i for i, ch in enumerate(text) if not ch.isspace()]
    out, n = set(), 0
    for st in sents[:-1]:
        n += len("".join(st.split()))
        if n < len(idx):
            out.add(idx[n])
    return out


def merge_lead(sents):
    out = []
    for s in sents:
        m = HEAD_THEN_NEW.match(s) if out else None
        if m and s[m.end():].strip():
            out[-1] = out[-1] + " " + m.group(1).strip()
            out.append(s[m.end():])
        elif out and (LEAD.match(s) or (ELLIPSIS_END.search(out[-1]) and not re.match(NEW_START, s))):
            out[-1] = out[-1] + " " + s
        else:
            out.append(s)
    return out


def fix_en_new(sents):
    return ORIG_FIX(merge_lead(sents))


def split_new(text, lang):
    S.fix_en = fix_en_new
    try:
        return S.split(text, lang)
    finally:
        S.fix_en = ORIG_FIX


def score_labels(L):
    cands = [json.loads(x) for x in (HERE / "out" / "v2_candidates.jsonl").read_text(encoding="utf-8").splitlines()]
    lab = {int(k): v for k, v in json.loads((HERE / "out" / "v2_labels.json").read_text(encoding="utf-8")).items()}
    samples = [json.loads(x) for x in (HERE / "out" / "v2_samples.jsonl").read_text(encoding="utf-8").splitlines()]
    cs = [c for c in cands if c["lang"] == "en" and lab.get(c["id"]) is not None]
    true = {(c["i"], c["pos"]) for c in cs if lab[c["id"]] == 1}
    known = {(c["i"], c["pos"]): lab[c["id"]] for c in cs}
    L += ["## 1 판정 자료(영어)", "", f"판정된 후보 경계 {len(cs)}곳(진짜 {len(true)}곳). 판정 안 된 자리에서 자른 것은 셈에서 뺌.", "",
          "| 방법 | 자른 곳(판정된 것) | 정밀도 | 재현율 | F1 |", "|---|---|---|---|---|"]
    for name, fn in (("지금(nltk + 약어 + 보정)", S.split), ("보정 추가(문장부호로 시작하면 앞 문장에)", split_new)):
        cut = set()
        for i, s in enumerate(samples):
            if s["lang"] != "en":
                continue
            for b in boundaries(s["text"], fn(s["text"], "en")):
                if (i, b) in known:
                    cut.add((i, b))
        tp = len(cut & true)
        p, r = tp / max(1, len(cut)), tp / max(1, len(true))
        L.append(f"| {name} | {len(cut)} | {p:.1%} | {r:.1%} | {2 * p * r / max(1e-9, p + r):.1%} |")
    L.append("")


def corpus(L):
    sys.path.insert(0, str(ROOT / "src"))
    from preprocess import longbench
    rnd = random.Random(0)
    pools = {}
    for ds in ("vectara", "docx_corpus"):
        P = []
        for f in sorted((ROOT / "data" / "clean_text" / ds).glob("*.json")):
            if f.name.endswith(".dropped.json"):
                continue
            x = json.loads(f.read_text(encoding="utf-8"))
            P += [p for p, m in zip(x["text"].split("\n\n"), x["paras"]) if m["kind"] in ("para", "list", "references", "caption", "footnote")]
        pools[ds] = P
    for ds in ("narrativeqa",):
        pools[ds] = [p for b in longbench.documents(ds) for p in re.split(r"\n\s*\n", b["text"]) if p.strip()]
    L += ["## 2 코퍼스에서 보정으로 사라지는 경계", "", "| 데이터셋 | 문단 | 지금 경계 | 사라지는 경계 | 사라지는 경계의 뒤 조각 첫 글자 · 옮겨진 경계 · 새 경계 |", "|---|---|---|---|---|"]
    ex = {}
    for ds, P in pools.items():
        sm = rnd.sample(P, min(N, len(P)))
        a_n = lost = 0
        first = Counter()
        ex[ds] = []
        for p in sm:
            a, b = boundaries(p, S.split(p, "en")), boundaries(p, split_new(p, "en"))
            a_n += len(a)
            for q in sorted(set(b) - set(a)):
                ex.setdefault(ds + " 새 경계", []).append(p[max(0, q - 70):q] + " ‖ " + p[q:q + 45])
            for q in sorted(set(a) - set(b)):
                if any(q < r <= q + 12 and r not in a for r in b):
                    first["옮겨짐(머리만 앞 문장에)"] += 1
                    continue
                lost += 1
                first[p[q:].lstrip()[:1]] += 1
                ex[ds].append(p[max(0, q - 70):q] + " ‖ " + p[q:q + 45])
            new = [r for r in set(b) - set(a) if not any(r - 12 <= q < r and q not in b for q in a)]
            first["(!) 새로 생긴 경계"] += len(new)
        L.append(f"| {ds} | {len(sm):,} | {a_n:,} | {lost:,} ({lost / max(1, a_n):.2%}) | {dict(first.most_common())} |")
    L.append("")
    for ds, v in ex.items():
        L += [f"### {ds}: 사라지는 경계 전부({len(v)})" if len(v) <= 40 else f"### {ds}: 사라지는 경계 무작위 40개 / {len(v)}", ""]
        for s in (v if len(v) <= 40 else rnd.sample(v, 40)):
            L.append(f"- `{s}`".replace("\n", " ⏎ "))
        L.append("")


def main():
    L = ["# 영어 문장 분리 보정: 문장부호로 시작하는 문장은 앞 문장에", ""]
    score_labels(L)
    corpus(L)
    (HERE / "out" / "punct_merge.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
