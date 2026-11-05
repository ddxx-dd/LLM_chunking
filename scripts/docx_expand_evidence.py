"""docx 확대(2026-11-04) 새 질문의 근거 문장 뽑기 - scripts/build_evidence.py의 docx 방식을 **그대로** 쓴다(같은 함수 extract, 같은 범위·Gemma 설정).
다른 점은 입력·출력 파일뿐: 기존 data/qa/docx_corpus.jsonl·results/qa_build/docx_corpus_evidence.jsonl은 건드리지 않는다.

  source env.sh
  PYTHONPATH=src .venv311/bin/python -W ignore scripts/docx_expand_evidence.py stage --tag pilot          # 필터 통과 질문 → 대기 QA 파일
  CUDA_VISIBLE_DEVICES=0 ... docx_expand_evidence.py extract --tag pilot --worker 0 --workers 2              # GPU마다 하나(질문을 나눠 맡음)
  CUDA_VISIBLE_DEVICES=1 ... docx_expand_evidence.py extract --tag pilot --worker 1 --workers 2

대기 QA 파일: data/raw/docx_corpus/_meta/expand/qa_stage_<tag>.jsonl (qid = "dx:" + cid, evidence = 옛 docx와 같은 span 모양)
작업 파일:   data/raw/docx_corpus/_meta/expand/evidence_<tag>_w<k>.jsonl (+ _review.md)
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import build_evidence as B  # noqa: E402

EXP = ROOT / "data" / "raw" / "docx_corpus" / "_meta" / "expand"


def stage(tag):
    F = EXP / f"filtered_{tag}"
    q, a, r = (json.loads((F / f"{n}.json").read_text(encoding="utf-8")) for n in ("queries", "answers", "qrels"))
    out = []
    for k in sorted(q):
        x, g = q[k], r[k]
        out.append({"qid": "dx:" + g["cid"], "dataset": "docx_corpus", "question": x["query"], "answer": a[k], "doc_id": g["doc_id"],
                    "qtype": x["type"], "source": x["source"], "topic": x["topic"], "doc_type": x["doc_type"],
                    "evidence": {"kind": "span", "start": g["start"], "end": g["end"], "block_ids": g["block_ids"], "text": g["text"],
                                 "support": g["support"]}, "excluded": False, "generator": "claude-sonnet-5-5 (Claude Code 하위 작업, 2026-11)"})
    p = EXP / f"qa_stage_{tag}.jsonl"
    p.write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out), encoding="utf-8")
    print(f"{len(out)}개 → {p}")


def extract(tag, worker, workers):
    stage_path = EXP / f"qa_stage_{tag}.jsonl"
    R = [json.loads(l) for l in stage_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    mine = {r["qid"] for i, r in enumerate(R) if i % workers == worker}
    B.paths = lambda ds: (stage_path, EXP / f"evidence_{tag}_w{worker}.jsonl", EXP / f"evidence_{tag}_w{worker}_review.md")
    B.extract("docx_corpus", mine)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stage", "extract"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    stage(a.tag) if a.cmd == "stage" else extract(a.tag, a.worker, a.workers)


if __name__ == "__main__":
    main()
