"""공식 벤치마크 데이터(HiChunk 형식) 만들기·읽기(2026-11-16 experiments/official에서 이식).

데이터셋(이름 → data/bench/<이름>.jsonl + <이름>_docs.json):
  qasper      Qasper 시험 분할 416편, 답 있는 질문 1,372개. 문서 글 = HiChunk process_train_data.ipynb 규칙
              (제목\\n초록\\n'#'*수준 절이름\\n문단…, ':::'로 이어진 절이름은 마지막 이름·깊이). HiChunk의 qasper_all 파일은 미공개 → 재구성.
              answers = 답 있는 주석자마다 하나(free_form / extractive를 ', '로 / Yes·No), evidences = 답 있는 주석자 근거 합집합,
              evidences_first = 첫 답 있는 주석자 근거(주 지표; 원 논문 고정 200 수치에 더 가까움).
  qasper_dev  같은 규칙의 검증 분할(손잡이 튜닝 전용).
  hicbench    data/raw_bench/hicbench의 docs/HiCBench/*.txt, qas/HiCBench.jsonl 그대로(130편, 1,200문항, all_classes T1/T2).
              주의: index 필드가 중복(고유 659) → 질문 대응은 파일 순서로.
구조(StructClimb·struct용): 줄 맨 앞 '#'{1,6}+공백 줄 중 HEAD_MAX자 이하를 제목으로, 수준 = '#' 개수.
"""
import json
import re

from common.config import ROOT

DIR = ROOT / "data" / "bench"
RAW = ROOT / "data" / "raw_bench"
NAMES = ("qasper", "qasper_dev", "hicbench")
HEAD_MAX = 150                                   # 우리 Docling 제목 규칙과 같은 상한(structure.HEADING_MAX)
HEAD_RE = re.compile(r"^(#{1,6})[ \t]+\S.*$", re.M)
ERE_BRANCH = {"qasper": "qasper_all", "qasper_dev": "qasper_all", "hicbench": "HiCBench"}   # 공식 eval.py의 ERec 갈래


def qasper_answer(a):
    if a["free_form_answer"]:
        return a["free_form_answer"]
    if len(a["extractive_spans"]):
        return ", ".join(a["extractive_spans"])
    if a["yes_no"] is not None:
        return "Yes" if a["yes_no"] else "No"
    return ""


def _qasper(split):
    import pandas as pd
    df = pd.read_parquet(RAW / "qasper" / "qasper" / split / "0000.parquet")
    docs, qas = {}, []
    for _, r in df.iterrows():
        t = (r["title"] or "") + "\n" + (r["abstract"] or "")
        ft = r["full_text"]
        for name, paras in zip(ft["section_name"], ft["paragraphs"]):
            paras = list(paras)
            if name:
                titles = [x.strip() for x in name.split(":::")]
                t += "\n" + "#" * len(titles) + " " + titles[-1] + "\n" + "\n".join(paras)
            else:
                t += "\n" + "\n".join(paras)
        docs[r["id"]] = t
        for q, ans in zip(r["qas"]["question"], r["qas"]["answers"]):
            ok = [a for a in ans["answer"] if not a["unanswerable"]]
            if not ok:
                continue
            qas.append({"input": q, "answers": [x for x in dict.fromkeys(qasper_answer(a) for a in ok) if x],
                        "evidences": list(dict.fromkeys(e for a in ok for e in a["evidence"])),
                        "evidences_first": list(ok[0]["evidence"]), "all_classes": None, "_id": r["id"]})
    return docs, [{**q, "index": i} for i, q in enumerate(qas)]


def _hicbench():
    src = RAW / "hicbench" / "extracted" / "dataset"
    docs = {f.stem: f.read_text(encoding="utf-8") for f in sorted((src / "docs" / "HiCBench").glob("*.txt"))}
    qas = [json.loads(l) for l in open(src / "qas" / "HiCBench.jsonl", encoding="utf-8") if l.strip()]
    return docs, qas


def build(name, force=False):
    """data/bench에 저장(있으면 그대로). → (docs, qas)."""
    pq, pd_ = DIR / f"{name}.jsonl", DIR / f"{name}_docs.json"
    if force or not (pq.exists() and pd_.exists()):
        docs, qas = {"qasper": lambda: _qasper("test"), "qasper_dev": lambda: _qasper("validation"), "hicbench": _hicbench}[name]()
        DIR.mkdir(parents=True, exist_ok=True)
        pd_.write_text(json.dumps(docs), encoding="utf-8")
        with open(pq, "w", encoding="utf-8") as f:
            for q in qas:
                f.write(json.dumps(q, ensure_ascii=False) + "\n")
    return load(name)


def load(name):
    if name not in NAMES:
        raise ValueError(f"모르는 공식 데이터셋 {name!r} (가능: {NAMES})")
    docs = json.loads((DIR / f"{name}_docs.json").read_text(encoding="utf-8"))
    qas = [json.loads(l) for l in open(DIR / f"{name}.jsonl", encoding="utf-8") if l.strip()]
    miss = [q["_id"] for q in qas if q["_id"] not in docs]
    if miss:
        raise ValueError(f"{name}: 문서 없는 질문 {len(miss)}개")
    return docs, qas


def srec_of(text):
    """'#' 제목 줄 → 구조 기록({headings: [{start, end, level, own_line}], tables: []})."""
    hs = [{"start": m.start(), "end": m.end(), "level": len(m.group(1)), "own_line": True}
          for m in HEAD_RE.finditer(text) if len(m.group(0)) <= HEAD_MAX]
    return {"headings": hs, "tables": []}


def evidence_key(name):
    """주 지표 근거 필드: Qasper는 첫 주석자, HiCBench는 evidences."""
    return "evidences_first" if name.startswith("qasper") else "evidences"
