"""docx QA 근거 점검(tests 전용, 2026-10-28, 읽기만): ① 추출형·표의 support가 정답을 뒷받침하나 ② 서술형의 QA 생성 구간(block_ids)에 정답 내용이 다 들어 있나.

  source env.sh && PYTHONPATH=src .venv311/bin/python -W ignore experiments/qa_build/docx_check.py

정답 낱말(불용어 제외, 2글자 이상, 소문자)·정답 숫자가 support / 구간 / 문서 전체에 들어 있는 비율을 센다.
  ① support 덮음 = 정답 낱말 중 support에 있는 비율, 숫자는 정답 숫자가 support에 모두 있나
  ② 구간 덮음 vs 문서 덮음: 문서 전체에는 있는데 구간에는 없는 정답 낱말이 많으면 정답 내용이 구간 밖에 있다는 신호
출력: experiments/qa_build/out/docx_check.md (분포 + 낮은 것 전부)
"""
import json
import re
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qa_build.evidence import around, block_paras, locate  # noqa: E402

W = re.compile(r"[a-z0-9]+(?:[.,'][a-z0-9]+)*")
NUM = re.compile(r"\d+(?:[.,]\d+)*")
STOP = set("the a an and or of to in on for with by is are was were be been as at from that this these those it its their they them "
           "which who whom what when where how not no can may must will would should also than then there such other any all each "
           "has have had do does did into over under about between more most less if but so".split())


def words(t):
    return {w for w in W.findall(t.lower()) if len(w) >= 2 and w not in STOP}


def main():
    R = [json.loads(x) for x in (ROOT / "data" / "qa" / "docx_corpus.jsonl").read_text(encoding="utf-8").splitlines()]
    R = [r for r in R if not r.get("excluded")]
    rows1, rows2 = [], []
    for r in R:
        doc = json.loads((ROOT / "data" / "clean_text" / "docx_corpus" / f"{r['doc_id']}.json").read_text(encoding="utf-8"))
        sup = r["evidence"]["support"]
        aw, nums = words(r["answer"]), {n for n in NUM.findall(r["answer"])}
        if r["qtype"] in ("extractive", "table"):
            sw = words(sup)
            cov = len(aw & sw) / max(1, len(aw))
            nmiss = sorted(n for n in nums if n not in sup)
            rows1.append((cov, nmiss, r))
        else:
            win = block_paras(doc, r["evidence"]["block_ids"])
            ok = bool(win) and any(locate(p, sup) for p, _ in win)
            if not ok:
                win = around(doc, sup)
            wt = "\n\n".join(p for p, _ in win)
            ww, dw = words(wt), words(doc["text"])
            wcov, dcov = len(aw & ww) / max(1, len(aw)), len(aw & dw) / max(1, len(aw))
            outside = sorted((aw & dw) - ww)
            nmiss = sorted(n for n in nums if n not in wt and n in doc["text"])
            rows2.append((wcov, dcov, outside, nmiss, ok, len(wt), r))
    L = ["# docx QA 근거 점검", ""]
    c1 = [x[0] for x in rows1]
    L += [f"## ① 추출형·표 support ({len(rows1)}문제)", "",
          f"정답 낱말 중 support에 있는 비율: 중앙 {st.median(c1):.2f}, 0.5 미만 {sum(x < 0.5 for x in c1)}, 0.3 미만 {sum(x < 0.3 for x in c1)} / "
          f"정답 숫자가 support에 없는 문제 {sum(bool(x[1]) for x in rows1)}", "", "### 낮은 것(낱말 0.5 미만 또는 숫자 빠짐)", ""]
    for cov, nmiss, r in sorted(rows1, key=lambda x: x[0]):
        if cov < 0.5 or nmiss:
            L += [f"- **{r['qid']}** ({r['qtype']}) 낱말 {cov:.2f}, 빠진 숫자 {nmiss}", f"  - Q: {r['question']}", f"  - A: {r['answer']}",
                  f"  - support: {r['evidence']['support']}"]
    w2 = [x[0] for x in rows2]
    L += ["", f"## ② 서술형 QA 생성 구간 ({len(rows2)}문제)", "",
          f"정답 낱말 중 구간에 있는 비율: 중앙 {st.median(w2):.2f}, 0.7 미만 {sum(x < 0.7 for x in w2)} / 구간 밖(문서 다른 곳)에만 있는 정답 낱말이 3개 이상 "
          f"{sum(len(x[2]) >= 3 for x in rows2)} / 구간 밖에만 있는 정답 숫자가 있는 문제 {sum(bool(x[3]) for x in rows2)} / "
          f"block_ids 대신 support 주변을 쓴 문제 {sum(not x[4] for x in rows2)}", "", "### 확인할 것(구간 0.7 미만, 구간 밖 낱말 3개 이상, 구간 밖 숫자)", ""]
    for wcov, dcov, outside, nmiss, ok, n, r in sorted(rows2, key=lambda x: x[0]):
        if wcov < 0.7 or len(outside) >= 3 or nmiss:
            L += [f"- **{r['qid']}** 구간 {wcov:.2f} / 문서 {dcov:.2f}, 구간 밖에만 있는 낱말 {outside[:12]}, 숫자 {nmiss}, "
                  f"{'block_ids' if ok else 'support 주변'} 구간 {n}자", f"  - Q: {r['question']}", f"  - A: {r['answer']}"]
    out = HERE / "out" / "docx_check.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(l for l in L if not l.startswith("  - ")))


if __name__ == "__main__":
    main()
