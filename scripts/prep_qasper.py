"""Qasper(allenai/qasper, CC BY 4.0) → 우리 형식(clean_text·구조 파일·QA). 전처리 없이 Qasper가 준 절·문단 그대로(2026-11-13).

입력: data/raw_bench/qasper/qasper/{validation,test}/0000.parquet (HF refs/convert/parquet)
  source env.sh && PYTHONPATH=src .venv311/bin/python scripts/prep_qasper.py
출력: data/clean_text/qasper/<paper_id>.json, data/structure/qasper/<paper_id>.json, data/qa/qasper.jsonl, data/structure/qasper/_summary.json

글 만들기: 제목(제목 아님, 첫 문단) → "Abstract" 제목 + 초록 → 절마다 "절 이름" 제목 + 문단들, 모두 빈 줄로 구분.
  절 이름 "A ::: B"는 글에는 마지막 이름 "B"만 쓰고 수준 = ':::' 개수 + 1(Qasper가 준 계층 그대로). 문단 글은 공백만 한 칸으로 정리.
  표·그림은 넣지 않음(Qasper 전문에 없음).
질문: 검증 분할 → tune(λ 고르기), 시험 분할 → eval(보고). 코퍼스 = 두 분할 논문 전체(697편, 서로 방해 문서).
근거: 주석자 전원의 근거 문단 합집합(중복 제거). 'FLOAT SELECTED'(표·그림) 근거는 뺌. 문단 하나 = 근거 묶음 하나(묶음 하나가 한 청크에 통째로 들면 맞힘).
  근거 문단을 글에서 찾지 못하면(절 이름 등) 그 근거만 뺌. 남은 근거가 없거나 답 없음 질문은 excluded.
"""
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from common.config import ROOT
from preprocess import structure as S

RAW = ROOT / "data/raw_bench/qasper/qasper"
CLEAN = ROOT / "data/clean_text/qasper"
STRUCT = ROOT / "data/structure/qasper"
QA = ROOT / "data/qa/qasper.jsonl"


def norm(t):
    return re.sub(r"\s+", " ", t or "").strip()


def build(row):
    parts, heads, pos = [], [], {}
    cur = 0

    def add(t, head=None):
        nonlocal cur
        if parts:
            parts.append("\n\n"); cur += 2
        s = cur; parts.append(t); cur += len(t)
        if head is not None:
            heads.append({"start": s, "end": cur, "level": head, "own_line": True})
        else:
            pos.setdefault(t, (s, cur))
    title = norm(row["title"])
    if title:
        add(title)
    ab = norm(row["abstract"])
    if ab:
        add("Abstract", 1); add(ab)
    ft = row["full_text"]
    for name, paras in zip(ft["section_name"], ft["paragraphs"]):
        name = name or ""
        names = [x.strip() for x in name.split(":::")]
        ps = [norm(p) for p in paras if norm(p)]
        if names[-1]:
            add(names[-1], len(names))
        for p in ps:
            add(p)
    return "".join(parts), heads, pos, title


def main():
    for d in (CLEAN, STRUCT):
        d.mkdir(parents=True, exist_ok=True)
    QA.parent.mkdir(parents=True, exist_ok=True)
    stat = Counter(); qrows = []
    for split, tag in (("validation", "tune"), ("test", "eval")):
        df = pd.read_parquet(RAW / split / "0000.parquet")
        for _, row in df.iterrows():
            pid = row["id"]
            text, heads, pos, title = build(row)
            (CLEAN / f"{pid}.json").write_text(json.dumps({"doc_id": pid, "dataset": "qasper", "lang": "en", "title": title, "fmt": "qasper",
                                                            "source": f"allenai/qasper {split}", "text": text}, ensure_ascii=False), encoding="utf-8")
            rec = {"doc_id": pid, "clean_text_sha1": S.sha1(text), "headings": heads, "tables": []}
            (STRUCT / f"{pid}.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
            stat["docs"] += 1; stat["heads"] += len(heads)
            qa = row["qas"]
            for qi, (q, qid) in enumerate(zip(qa["question"], qa["question_id"])):
                stat["q_all"] += 1
                ans = qa["answers"][qi]["answer"]
                evs, answer, why = [], "", None
                for a in ans:
                    if a["unanswerable"]:
                        continue
                    if not answer:
                        answer = a["free_form_answer"] or "; ".join(a["extractive_spans"]) or ("Yes" if a["yes_no"] else "No" if a["yes_no"] is not None else "")
                    for e in a["evidence"]:
                        e = norm(e)
                        if not e:
                            continue
                        if e.startswith("FLOAT SELECTED"):
                            stat["ev_float"] += 1; continue
                        if e in pos:
                            if pos[e] not in evs:
                                evs.append(pos[e])
                        else:
                            stat["ev_notfound"] += 1
                if not answer and all(a["unanswerable"] for a in ans):
                    why = "답 없음"
                elif not evs:
                    why = "글 근거 없음(표·그림만 또는 못 찾음)"
                evs.sort()
                r = {"qid": qid, "dataset": "qasper", "question": norm(q), "answer": answer, "doc_id": pid, "qtype": "", "split": tag,
                     "evidence": {"kind": "paragraphs", "spans": [list(x) for x in evs], "text": [text[s:e] for s, e in evs],
                                  "groups": [[i] for i in range(len(evs))]}, "excluded": why or False}
                qrows.append(r); stat["q_" + ("used_" + tag if not why else "ex_" + why)] += 1
    QA.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in qrows), encoding="utf-8")
    (STRUCT / "_summary.json").write_text(json.dumps(dict(stat), ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(dict(stat), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
