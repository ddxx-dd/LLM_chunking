"""실제 문서 QA → 평가 형식(2026-11-24): data/qa/{vectara,docx_corpus,allganize}.jsonl + data/clean_text → data/bench/{vectara,docx,allganize}(.jsonl, _docs.json).
근거 = evidence.text(검수 완료된 원문 문장 목록, kind == 'sentences'), 제외 표시 질문은 뺌. 문서 = 질문이 있는 문서의 clean_text 글. 검색은 HiCBench처럼 문서 안에서.
"""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for src, name in (("vectara", "vectara"), ("docx_corpus", "docx"), ("allganize", "allganize")):
    qs = [json.loads(l) for l in open(ROOT / f"data/qa/{src}.jsonl")]
    use = [q for q in qs if q["evidence"]["kind"] == "sentences" and not q.get("excluded") and q["evidence"].get("text")]
    docs = {}
    for q in use:
        if q["doc_id"] not in docs:
            p = ROOT / f"data/clean_text/{src}/{q['doc_id']}.json"
            docs[q["doc_id"]] = json.load(open(p))["text"] if p.exists() else None
    use = [q for q in use if docs.get(q["doc_id"])]; docs = {d: t for d, t in docs.items() if t}
    bad = sum(1 for q in use for e in q["evidence"]["text"] if e not in docs[q["doc_id"]])
    out = [{"input": q["question"], "_id": q["doc_id"], "evidences": list(q["evidence"]["text"]), "answers": [q["answer"]],
            "all_classes": None, "index": k, "qid": q["qid"]} for k, q in enumerate(sorted(use, key=lambda q: (q["doc_id"], q["qid"])))]
    (ROOT / f"data/bench/{name}_docs.json").write_text(json.dumps(docs, ensure_ascii=False), encoding="utf-8")
    with open(ROOT / f"data/bench/{name}.jsonl", "w", encoding="utf-8") as f:
        for q in out: f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"{name}: 질문 {len(out)}, 문서 {len(docs)}, 근거 문장 {sum(len(q['evidences']) for q in out)} (원문에 글자 그대로 없는 근거 {bad})")
