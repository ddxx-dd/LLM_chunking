"""보정 0(문장부호로 시작하는 조각 붙이기) 엄격 검증(tests 전용, 2026-10-27): 지금 분리기 vs 보정 분리기.

  source env.sh && PYTHONPATH=src .venv311/bin/python experiments/sent_split/punct_merge_eval.py           # 갈리는 자리 뽑기 → out/pm_eval_cands.jsonl
  source env.sh && PYTHONPATH=src .venv311/bin/python experiments/sent_split/punct_merge_eval.py --score   # 판정(out/pm_eval_labels.json)으로 채점 → out/pm_eval.md

원칙
  - 보류 표본(held-out): 규칙을 만들 때 본 문단(punct_merge.py의 시드 0 표본 3,000개씩)을 빼고 시드 1로 데이터셋마다 N개를 새로 뽑는다.
  - 두 분리기는 결과가 같은 자리에서는 맞고 틀림도 같으므로, 우열은 '갈리는 자리'에서만 정해진다. 그 자리를 빠짐없이 모아 판정한다.
    지금만 자른 자리(보정이 붙인 곳)와 보정만 자른 자리(옮겨진 경계)를 각각 '진짜 문장 경계인가'로 판정한다(1 진짜 / 0 아님 / null 애매, 셈에서 뺌).
  - 채점: 갈리는 자리마다 어느 쪽이 맞았는지 → 지금만 맞음 b, 보정만 맞음 c. 부호 검정(이항, 양측)으로 c > b가 우연인지 본다.
    정밀도·재현율은 '같은 자리 + 갈리는 자리'를 합친 차이로 보고: 같은 자리는 양쪽에 똑같이 더해지므로 차이 = 갈리는 자리에서의 차이.
"""
import json
import random
import re
import sys
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
import punct_merge as PM  # noqa: E402
from preprocess import sentences as S  # noqa: E402

N = 6000
OUT = HERE / "out"


def pools():
    from preprocess import longbench
    P = {}
    for ds in ("vectara", "docx_corpus"):
        xs = []
        for f in sorted((ROOT / "data" / "clean_text" / ds).glob("*.json")):
            if f.name.endswith(".dropped.json"):
                continue
            x = json.loads(f.read_text(encoding="utf-8"))
            xs += [(f.stem, p) for p, m in zip(x["text"].split("\n\n"), x["paras"]) if m["kind"] in ("para", "list", "references", "caption", "footnote")]
        P[ds] = xs
    for ds in ("narrativeqa",):  # 검증(out/pm_eval.md)은 HotpotQA 포함, 2026-10-27 원본 삭제
        P[ds] = [(b["id"] if "id" in b else str(i), p) for i, b in enumerate(longbench.documents(ds)) for p in re.split(r"\n\s*\n", b["text"]) if p.strip()]
    return P


def build():
    P = pools()
    dev_rnd, rnd = random.Random(0), random.Random(1)
    cands, stat = [], {}
    for ds, xs in P.items():
        dev = set(dev_rnd.sample([p for _, p in xs], min(3000, len(xs))))      # punct_merge.py와 같은 순서·시드로 개발 표본 재현
        rest = [x for x in xs if x[1] not in dev]
        sm = rnd.sample(rest, min(N, len(rest)))
        nb = 0
        for d, p in sm:
            a, b = PM.boundaries(p, S.split(p, "en")), PM.boundaries(p, PM.split_new(p, "en"))
            nb += len(a)
            for q, who in [(q, "old") for q in sorted(a - b)] + [(q, "new") for q in sorted(b - a)]:
                cands.append({"id": len(cands), "ds": ds, "doc": d, "pos": q, "cut_by": who,
                              "ctx": p[max(0, q - 110):q] + " ‖ " + p[q:q + 70]})
        stat[ds] = {"문단": len(sm), "지금 경계": nb, "갈리는 자리": sum(c["ds"] == ds for c in cands)}
    with open(OUT / "pm_eval_cands.jsonl", "w", encoding="utf-8") as fh:
        for c in cands:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    (OUT / "pm_eval_stat.json").write_text(json.dumps(stat, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stat, ensure_ascii=False))


def sign_test(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def score():
    cands = [json.loads(x) for x in (OUT / "pm_eval_cands.jsonl").read_text(encoding="utf-8").splitlines()]
    raw = {int(k): v for k, v in json.loads((OUT / "pm_eval_labels.json").read_text(encoding="utf-8")).items()}
    stat = json.loads((OUT / "pm_eval_stat.json").read_text(encoding="utf-8"))
    L = ["# 보정 0 엄격 검증(보류 표본, 갈리는 자리 전수 판정)", "",
         "판정: 1 진짜 경계 / 0 아님 / 2 근접(지금 분리기가 진짜 경계 바로 앞 문장부호 머리 앞에서 자름: 'like. ‖ ... sooner', 'attack. ‖ :194 A tank').",
         "엄격 채점은 근접을 '아님'(0), 너그러운 채점은 근접을 '진짜'(1)로 본다. 너그러운 채점이 지금 분리기에 유리하다.", ""]
    for mode, conv in (("엄격(근접 = 아님)", {0: 0, 1: 1, 2: 0}), ("너그러움(근접 = 진짜, 지금 분리기에 유리)", {0: 0, 1: 1, 2: 1})):
        lab = {k: conv[v] for k, v in raw.items() if v is not None}
        L += [f"## {mode}", "",
              "| 데이터셋 | 문단 | 지금 경계 | 갈리는 자리 | 지금만 맞음 b | 보정만 맞음 c | 부호 검정 p | 가짜 경계에서 자름: 지금 → 보정 | 진짜 경계를 놓침: 지금 → 보정 |",
              "|---|---|---|---|---|---|---|---|---|"]
        for ds in list(stat) + ["합계"]:
            cs = [c for c in cands if (ds == "합계" or c["ds"] == ds) and c["id"] in lab]
            b = sum((c["cut_by"] == "old") == (lab[c["id"]] == 1) for c in cs)
            c_ = len(cs) - b
            fp_old = sum(c["cut_by"] == "old" and lab[c["id"]] == 0 for c in cs)
            fp_new = sum(c["cut_by"] == "new" and lab[c["id"]] == 0 for c in cs)
            fn_old = sum(c["cut_by"] == "new" and lab[c["id"]] == 1 for c in cs)
            fn_new = sum(c["cut_by"] == "old" and lab[c["id"]] == 1 for c in cs)
            st = stat.get(ds) or {k: sum(v[k] for v in stat.values()) for k in ("문단", "지금 경계", "갈리는 자리")}
            L.append(f"| {ds} | {st['문단']:,} | {st['지금 경계']:,} | {len(cs)} | {b} | {c_} | {sign_test(b, c_):.2g} | {fp_old} → {fp_new} | {fn_old} → {fn_new} |")
        L.append("")
    L += ["b·c: 갈리는 자리에서 한쪽만 맞은 수(같은 자리는 양쪽이 똑같아 우열에 영향 없음). 부호 검정: b와 c가 반반일 때 이만큼 치우칠 확률(양측).", ""]
    groups = (("보정이 틀린 자리 - 엄격(보정만 자른 가짜 경계 + 지금만 자른 진짜 경계)", lambda c, v: (c["cut_by"] == "new" and v == 0) or (c["cut_by"] == "old" and v == 1)),
              ("근접 - 보정이 근처 진짜 경계를 아예 잃은 곳(보정이 머리 뒤에서도 안 자름)", lambda c, v: v == 2 and not any(
                  x["cut_by"] == "new" and x["ds"] == c["ds"] and x["doc"] == c["doc"] and 0 < x["pos"] - c["pos"] <= 25 for x in cands)))
    for name, cond in groups:
        xs = [c for c in cands if raw.get(c["id"]) is not None and cond(c, raw[c["id"]])]
        L += [f"## {name} ({len(xs)})", ""] + [f"- [{c['id']} {c['ds']} {c['cut_by']}만 자름] `{c['ctx'][-150:]}`".replace("\n", " ⏎ ") for c in xs] + [""]
    (OUT / "pm_eval.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))

if __name__ == "__main__":
    score() if "--score" in sys.argv else build()
