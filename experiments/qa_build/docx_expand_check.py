"""docx 확대 질문 자동 검정(2026-11-05, 사람 검수 대신 - 사용자 요청). 기존 422개(기준)와 새 1,571개에 같은 검사를 해서 비교한다.

  source env.sh
  # 1) 대기 QA 파일(기존 + 새, 실제 QA 파일은 안 건드림)
  PYTHONPATH=src .venv311/bin/python experiments/qa_build/docx_expand_check.py stage
  # 2) Gemma 판정(GPU마다 하나)
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore experiments/qa_build/docx_expand_check.py judge --worker 0 --workers 2
  CUDA_VISIBLE_DEVICES=1 ... judge --worker 1 --workers 2
  # 3) 검색 검사(recursive 512 → bge-m3 → 문서 Hit@5 · 근거 MRR@10, 기존/새 나눠서)
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore experiments/qa_build/docx_expand_check.py retrieval
  # 4) 요약 md
  PYTHONPATH=src .venv311/bin/python experiments/qa_build/docx_expand_check.py report

Gemma 판정(탐욕 디코딩, 질문당 1번): 근거 문장만 보여 주고
  SUPPORTED   근거만으로 정답이 맞고 빠짐없이 뒷받침되는가
  STANDALONE  문서를 보지 않은 사람이 무엇을 묻는지 알 수 있는가(지시어 없음, 주제가 구체적)
결과: experiments/qa_build/out/docx_expand_judge_w<k>.jsonl, 요약 experiments/qa_build/out/docx_expand_check.md
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "tests" / "qa_build" / "out"
TMPQA = OUT / "docx_expand_qa"                 # datasets.load(qa_dir=...)용 임시 QA 폴더

PROMPT = """You are checking a question-answer pair for a retrieval benchmark built from a document collection.

EVIDENCE (sentences taken from the source document):
{evidence}

QUESTION: {question}
ANSWER: {answer}

Judge two things:
1. SUPPORTED: Is the ANSWER correct and fully supported by the EVIDENCE alone (no important part of the answer missing from or contradicted by the evidence)?
2. STANDALONE: Would a reader who has NOT seen the document understand what the QUESTION is asking about (it names a concrete subject; no vague references like "the document", "this section", "the table")?

Reply in exactly this format:
SUPPORTED: yes or no
STANDALONE: yes or no
REASON: one short sentence"""


def jl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def stage():
    import docx_expand_merge as M
    old = jl(M.QA)
    new, missing = M.collect()
    assert not missing
    new = M.finalize(new, old)
    TMPQA.mkdir(parents=True, exist_ok=True)
    (TMPQA / "docx_corpus.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in old + new), encoding="utf-8")
    print(f"기존 {len(old)} + 새 {len(new)} → {TMPQA / 'docx_corpus.jsonl'}")


def judge(worker, workers):
    from common.models import generate, load_llm
    R = [r for r in jl(TMPQA / "docx_corpus.jsonl") if not r.get("excluded")]
    out = OUT / f"docx_expand_judge_w{worker}.jsonl"
    done = {x["qid"] for x in jl(out)} if out.exists() else set()
    todo = [r for i, r in enumerate(R) if i % workers == worker and r["qid"] not in done]
    print(f"w{worker}: 할 것 {len(todo)}", flush=True)
    llm = load_llm()
    for n, r in enumerate(todo):
        ev = "\n".join(f"- {t}" for t in r["evidence"]["text"])
        raw = generate(llm, PROMPT.format(evidence=ev, question=r["question"], answer=r["answer"]), max_new_tokens=80)
        get = lambda k: (m.group(1).lower() if (m := re.search(rf"{k}:\s*(yes|no)", raw, re.I)) else None)
        rec = {"qid": r["qid"], "new": r["qid"] >= "dq-1000", "supported": get("SUPPORTED"), "standalone": get("STANDALONE"), "raw": raw}
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if n % 50 == 0:
            print(f"w{worker} {n}/{len(todo)}", flush=True)
    print(f"w{worker} 끝", flush=True)


def retrieval():
    """recursive(512토큰 맞춤 chunk_size) → bge-m3 → 상위 100 → 채점. 기존·새·생성 묶음별 평균."""
    from common.models import load_embedder, make_encode
    from rag import chunks as CH, datasets as D, index as I, metrics as M
    ds = D.load("docx_corpus", qa_dir=TMPQA)
    print(f"코퍼스 {len(ds.docs)}편, 질문 {len(ds.qs)}", flush=True)
    rec = [s for s in json.loads((ROOT / "configs" / "sizes.json").read_text(encoding="utf-8"))
           if s["dataset"] == "docx_corpus" and s["chunker"] == "recursive" and s["target"] == 512][0]
    print("recursive 설정(실험 1 docx 512의 chunk_size를 그대로, 새 코퍼스에서 크기 맞추기는 안 함):", rec["params"], flush=True)
    W = OUT / "docx_expand_ret"                                   # 실제 data/chunks·data/index·results는 건드리지 않는다
    encode = make_encode(load_embedder())
    name = CH.build(ds, "recursive", rec["params"], root=W / "chunks")
    I.build(ds, name, encode, W / "chunks", W / "index")
    rows, _ = I.load_vectors(ds, name, W / "chunks", W / "index")
    hits = I.search(ds, name, encode, chunks_root=W / "chunks", root=W / "index")
    starts = M.token_starts(ds, root=W / "index")
    sc = M.score(ds, rows, hits, starts, None)
    Q = {q.qid: q for q in ds.qs}
    raw = {r["qid"]: r for r in jl(TMPQA / "docx_corpus.jsonl")}
    groups = {"기존 422": [x for x in sc if x["qid"] < "dq-1000"], "새 전체": [x for x in sc if x["qid"] >= "dq-1000"]}
    for tag in ("pilot", "r1", "r2"):
        groups[f"새 {tag}"] = [x for x in sc if raw[x["qid"]].get("gen_batch") == tag]
    for t in ("extractive", "abstractive", "table"):
        groups[f"기존 {t}"] = [x for x in groups["기존 422"] if raw[x["qid"]]["qtype"] == t]
        groups[f"새 {t}"] = [x for x in groups["새 전체"] if raw[x["qid"]]["qtype"] == t]
    out = {k: {"n": len(v), **M.summarize(v)} for k, v in groups.items() if v}
    (OUT / "docx_expand_retrieval.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in out.items():
        print(k, v["n"], " ".join(f"{m} {v[m]:.3f}" for m in ("doc_hit5", "doc_mrr10", "ev_f1_5", "ev_mrr10")), flush=True)


def report():
    J = [x for p in sorted(OUT.glob("docx_expand_judge_w*.jsonl")) for x in jl(p)]
    L = ["# docx 확대 질문 자동 검정 (2026-11-05)", ""]
    L += ["## Gemma 판정(근거 문장만 보고)", "", "| | 질문 | SUPPORTED yes | STANDALONE yes | 둘 다 yes | 판정 해석 실패 |", "|---|---|---|---|---|---|"]
    for name, grp in (("기존 422(기준)", [x for x in J if not x["new"]]), ("새 1,571", [x for x in J if x["new"]])):
        n = len(grp) or 1
        L.append(f"| {name} | {len(grp)} | {sum(x['supported'] == 'yes' for x in grp) / n:.1%} | {sum(x['standalone'] == 'yes' for x in grp) / n:.1%} | "
                 f"{sum(x['supported'] == 'yes' and x['standalone'] == 'yes' for x in grp) / n:.1%} | {sum(x['supported'] is None or x['standalone'] is None for x in grp)} |")
    p = OUT / "docx_expand_retrieval.json"
    if p.exists():
        R = json.loads(p.read_text(encoding="utf-8"))
        L += ["", "## 검색 검사(recursive 512 → bge-m3, 코퍼스 847편)", "", "| 묶음 | 질문 | 문서 Hit@5 | 문서 MRR@10 | 근거 F1@5 | 근거 MRR@10 |", "|---|---|---|---|---|---|"]
        for k, v in R.items():
            L.append(f"| {k} | {v['n']} | {v['doc_hit5']:.3f} | {v['doc_mrr10']:.3f} | {v['ev_f1_5']:.3f} | {v['ev_mrr10']:.3f} |")
    bad = [x for x in J if x["new"] and (x["supported"] == "no" or x["standalone"] == "no")]
    Q = {r["qid"]: r for r in jl(TMPQA / "docx_corpus.jsonl")}
    L += ["", f"## 새 질문 중 Gemma가 no라고 한 것 ({len(bad)}) - 앞 40개", ""]
    for x in bad[:40]:
        r = Q[x["qid"]]
        L += [f"- {x['qid']} S={x['supported']} A={x['standalone']} | Q: {r['question']} | A: {r['answer'][:200]} | 이유: {x['raw'].splitlines()[-1][:200]}"]
    (OUT / "docx_expand_check.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:16]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stage", "judge", "retrieval", "report"])
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    {"stage": stage, "judge": lambda: judge(a.worker, a.workers), "retrieval": retrieval, "report": report}[a.cmd]()


if __name__ == "__main__":
    main()
