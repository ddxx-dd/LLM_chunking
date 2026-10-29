"""GutenQA 원본(data/raw/gutenqa) → data/clean_text/gutenqa/<doc_id>.json(책 100권) + data/qa/gutenqa.jsonl(질문 3,000개).

  source env.sh && .venv311/bin/python -W ignore scripts/prepare_gutenqa.py [--qa-only]

규칙은 src/preprocess/gutenqa.py 설명 참고. 끝에 집계를 출력한다(장 제목 때문에 새로 판정 불가가 된 근거 수 포함).
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common.models import make_token_counter  # noqa: E402
from preprocess import gutenqa as G  # noqa: E402


def main():
    docs = G.documents()
    if "--qa-only" in sys.argv:                 # clean_text는 그대로 두고 QA만 다시 만든다(토큰 세기 생략)
        from common.config import CLEAN_DIR
        folder = CLEAN_DIR / G.NAME
        old = {d["doc_id"]: json.loads((folder / f"{d['doc_id']}.json").read_text(encoding="utf-8"))["text"] for d in docs}
        assert all(old[d["doc_id"]] == d["text"] for d in docs), "clean_text가 지금 규칙과 다름: --qa-only 없이 다시 만들 것"
    else:
        folder = G.write_clean_text(docs, make_token_counter())
    recs = G.qa_records(docs)
    path = G.write_qa(recs)
    # 장 제목을 넣지 않은 텍스트로 판정했을 때와 비교(장 제목 줄이 근거 판정을 바꿨나)
    no_head = {d["doc_id"]: G.norm(" ".join(t.split("\n", 1)[1] if m["heading"] else t for t, m in zip(d["text"].split("\n\n"), d["paras"]))) for d in docs}
    ev = lambda r: r["evidence"]["text"] if isinstance(r["evidence"]["text"], str) else r["evidence"]["text"][0]
    changed = sum((r["excluded"] != G.EXCLUDE_NO_MATCH) != (G.norm(ev(r)) in no_head[r["doc_id"]]) for r in recs)
    log = Counter()
    for d in docs:
        log.update(d["log"])
    use = [r for r in recs if not r["excluded"]]
    print(f"clean_text: {folder} 책 {len(docs)}권, 문단 {sum(d['n_paras'] for d in docs):,}, 기록 {dict(log)}")
    print(f"QA: {path} 질문 {len(recs):,} → 사용 {len(use):,} / 제외 {len(recs) - len(use):,}, 장 제목 때문에 판정이 바뀐 근거 {changed}")
    print("분할(사용 질문):", dict(Counter(r["split"] for r in use)), "| 책:", dict(Counter({d: s for d, s in ((r["doc_id"], r["split"]) for r in recs)}.values())))


if __name__ == "__main__":
    main()
