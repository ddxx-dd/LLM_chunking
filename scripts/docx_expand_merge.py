"""docx 확대(2026-11-05) 마지막 단계: 새 질문(필터 통과 + 근거) → 검수 md → (확인 후) data/qa/docx_corpus.jsonl에 추가.

  .venv311/bin/python scripts/docx_expand_merge.py review     # experiments/qa_build/out/docx_expand_review.md + 숫자 요약(QA 파일은 안 건드림)
  .venv311/bin/python scripts/docx_expand_merge.py apply      # 확인 후: 기존 422개 뒤에 새 질문을 붙임(기존 줄은 그대로)

레코드 형식은 기존 docx 질문과 같다(build_evidence.apply와 같은 evidence = {kind: sentences, text, spans, groups, ..., source_span}).
분할: 옛 build_qa.assign_splits와 같은 규칙(문서 단위, 층 = 표 질문이 있는 문서인가, 층마다 20%를 tune, 시드 42)을 **새 문서에만** 적용.
기존 질문의 qid·split은 바꾸지 않는다. 새 qid는 dq-1000부터(기존 dq-0000~dq-0421과 겹치지 않게).
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qa_build import evidence as E  # noqa: E402

EXP = ROOT / "data" / "raw" / "docx_corpus" / "_meta" / "expand"
QA = ROOT / "data" / "qa" / "docx_corpus.jsonl"
TAGS = ("pilot", "r1", "r2")
GEN = "claude-sonnet-5-5 (Claude Code 하위 작업, 2026-11-04~05, 지침 _meta/gen_prompt.md)"


def jl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def collect():
    """필터 통과(최종 코퍼스 기준) ∩ 근거 뽑음 → 새 레코드 목록(qid 없음)."""
    out, missing = [], []
    for tag in TAGS:
        F = EXP / f"filtered_{tag}"
        q, a, r = (json.loads((F / f"{n}.json").read_text(encoding="utf-8")) for n in ("queries", "answers", "qrels"))
        W = {w["qid"]: w for p in sorted(EXP.glob(f"evidence_{tag}_w*.jsonl")) for w in jl(p)}
        for k in sorted(q, key=lambda k: r[k]["cid"]):
            g, x = r[k], q[k]
            w = W.get("dx:" + g["cid"])
            if w is None:
                missing.append(g["cid"]); continue
            span = {"kind": "span", "start": g["start"], "end": g["end"], "block_ids": g["block_ids"], "text": g["text"], "support": g["support"]}
            rec = {"qid": None, "dataset": "docx_corpus", "question": x["query"], "answer": a[k], "doc_id": g["doc_id"], "qtype": x["type"],
                   "source": x["source"], "topic": x["topic"], "doc_type": x["doc_type"], "gold_page": None, "excluded": False, "split": None,
                   "generator": GEN, "gen_batch": tag, "cid": g["cid"]}
            if w["evidence"]:
                method = (f"Gemma 샘플링 {E.RUNS}회 중 {E.KEEP}회 이상" + (" (한 번에 5개 생성)" if w.get("batch") else "")
                          + f", {w['scope']}, 표 머리 행 규칙" + (", support 보충" if w.get("support_added") else ""))
                rec["evidence"] = {"kind": "sentences", "text": w["evidence"], "spans": w["spans"], "groups": w["groups"],
                                   "added_header": w["added_header"], "votes": w["votes"], "method": method, "source_span": span}
            else:
                rec["evidence"] = span
                rec["excluded"] = w.get("exclude_reason") or "근거 문장을 찾지 못함(Gemma 5회 중 4회 이상 뽑힌 원문 문장 없음)"
            out.append(rec)
    return out, missing


def assign_splits(doc_strata, seed=42, tune_ratio=0.2):
    """옛 legacy src/qa_build/build_qa.assign_splits 그대로."""
    groups = defaultdict(list)
    for doc, stratum in doc_strata.items():
        groups[stratum].append(doc)
    split = {}
    for stratum in sorted(groups, key=str):
        docs = sorted(groups[stratum])
        random.Random(f"{seed}:{stratum}").shuffle(docs)
        n_tune = round(len(docs) * tune_ratio)
        for i, d in enumerate(docs):
            split[d] = "tune" if i < n_tune else "eval"
    return split


def finalize(new, old):
    use = [r for r in new if not r["excluded"]]
    strata = {d: "table" if any(r["doc_id"] == d and r["source"] != "text" for r in use) else "text" for d in {r["doc_id"] for r in use}}
    split = assign_splits(strata)
    assert not ({r["doc_id"] for r in old} & set(split)), "기존 질문 문서와 새 질문 문서가 겹침"
    for k, r in enumerate(new):
        r["qid"] = f"dq-{1000 + k:04d}"
        r["split"] = None if r["excluded"] else split[r["doc_id"]]
    return new


def review():
    old = jl(QA)
    new, missing = collect()
    new = finalize(new, old)
    use = [r for r in new if not r["excluded"]]
    ou = [r for r in old if not r.get("excluded")]
    allq = ou + use
    C = Counter
    L = ["# docx_corpus 확대 검수 (2026-11-05)", "",
         "## 숫자", "",
         f"- 새 질문 {len(new)}개(필터 통과), 근거 없음으로 제외 {len(new) - len(use)}, 근거 아직 안 뽑음 {len(missing)}",
         f"- 사용 질문: 기존 {len(ou)} + 새 {len(use)} = **{len(allq)}**, 질문 있는 문서 {len({r['doc_id'] for r in allq})}",
         f"- 유형(전체): {dict(C(r['qtype'] for r in allq))} | 새 질문만: {dict(C(r['qtype'] for r in use))}",
         f"- 분할(전체): {dict(C(r['split'] for r in allq))} | 새 질문만: {dict(C(r['split'] for r in use))}",
         f"- 질문당 근거 문장 평균(새): {sum(len(r['evidence']['text']) for r in use) / max(1, len(use)):.2f}, support 보충 {sum('support 보충' in r['evidence']['method'] for r in use)}",
         ""]
    rnd = random.Random(42)
    pick = rnd.sample(use, min(50, len(use)))
    L += ["## 무작위 50개(질문 · 정답 · 근거 문장)", ""]
    for k, r in enumerate(sorted(pick, key=lambda r: r["qid"])):
        L += [f"### {k + 1}. {r['qid']} · {r['qtype']}/{r['source']} · {r['doc_id'][:45]} · {r['split']}", "",
              f"- **질문**: {r['question']}", f"- **정답**: {r['answer']}"]
        L += [f"- 근거: {t[:400]}" for t in r["evidence"]["text"]]
        L += [""]
    bad = [r for r in new if r["excluded"]]
    if bad:
        L += [f"## 근거 없어 제외 ({len(bad)})", ""] + [f"- {r['qid']} {r['question']}" for r in bad] + [""]
    out = ROOT / "tests" / "qa_build" / "out" / "docx_expand_review.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[2:9]))
    print("검수 파일", out)


def apply():
    old = jl(QA)
    if any(r["qid"] >= "dq-1000" for r in old):
        sys.exit("이미 새 질문이 들어 있다: 멈춤")
    new, missing = collect()
    if missing:
        sys.exit(f"근거를 아직 안 뽑은 질문 {len(missing)}개: 멈춤")
    new = finalize(new, old)
    (EXP / "qa_before_expand.jsonl").write_text(QA.read_text(encoding="utf-8"), encoding="utf-8")
    QA.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in old + new), encoding="utf-8")
    print(f"기존 {len(old)} + 새 {len(new)} → {QA} (이전 파일 사본: {EXP / 'qa_before_expand.jsonl'})")


if __name__ == "__main__":
    {"review": review, "apply": apply}[sys.argv[1]]()
