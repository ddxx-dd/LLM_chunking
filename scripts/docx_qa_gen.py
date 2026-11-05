"""docx_corpus 확대(2026-11-04) 질문 만들기: 구간 → 생성 묶음 → (Claude Sonnet 생성) → 필터. 옛 과정(질문 422개)과 같은 순서·규칙.

  source env.sh
  PYTHONPATH=src .venv311/bin/python -W ignore scripts/docx_qa_gen.py spans   --docs <id 목록 파일> [--workers 16]
  PYTHONPATH=src .venv311/bin/python -W ignore scripts/docx_qa_gen.py batches --docs <id 목록 파일> --tag pilot [--size 45]
  (생성: 묶음마다 Claude Sonnet 하위 작업이 _meta/gen_prompt.md 지침대로 gen_out/<묶음>.json을 쓴다)
  PYTHONPATH=src .venv311/bin/python -W ignore scripts/docx_qa_gen.py filter  --tag pilot

출력은 모두 data/raw/docx_corpus/_meta/expand/ 아래(기존 _meta의 candidates·gen·queries 등은 건드리지 않음):
  candidates.json          {cid: 구간}(src/qa_build/docx_spans.py, 시드 42, 문서당 6 + 큰 표)
  gen_in/<tag>_NN.json     생성 묶음 입력 [{cid, doc_type, topic, has_table, table_ratio, text}]
  gen_out/<tag>_NN.json    생성 결과 {cid: {question, answer, type, source, support} | {skip: 이유}}(옛 gen/batch_NN.json과 같은 모양)
  filtered_<tag>/          queries·answers·qrels·rejected.json(src/qa_build/docx_filters.py assemble)
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common.config import MANIFEST_DIR  # noqa: E402

EXP = ROOT / "data" / "raw" / "docx_corpus" / "_meta" / "expand"
CANDS = EXP / "candidates.json"


def manifest():
    return {e["file"].rsplit(".", 1)[0]: e for e in json.loads((MANIFEST_DIR / "docx_corpus.json").read_text(encoding="utf-8"))}


def _sample(ids):
    from common.models import make_token_counter
    from qa_build import docx_spans as S
    many = make_token_counter()
    return S.sample_docs(ids, lambda t: many([t])[0], manifest())


def spans(ids, workers):
    parts = [ids[k::workers] for k in range(workers)]
    cands, problems, rej = {}, {}, {}
    with ProcessPoolExecutor(workers) as ex:
        for c, p, r in ex.map(_sample, parts):
            cands.update(c); problems.update(p)
            for k, v in r.items():
                rej[k] = rej.get(k, 0) + v
    old = json.loads(CANDS.read_text(encoding="utf-8")) if CANDS.exists() else {}
    old.update(cands)
    EXP.mkdir(parents=True, exist_ok=True)
    CANDS.write_text(json.dumps(old, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    print(f"문서 {len(ids)} → 후보 {len(cands)}(파일 전체 {len(old)}) | 후보 부족 {len(problems)} | 거절 {rej}")


def batches(ids, tag, size):
    C = json.loads(CANDS.read_text(encoding="utf-8"))
    want = set(ids)
    items = [dict(cid=k, has_table=c["has_table"], text=c["text"])            # 생성에 필요한 것만(2026-11-05 토큰 절감)
             for k, c in sorted(C.items()) if c["doc_id"] in want]
    # 한 문서의 구간은 한 묶음에(같은 문서 안 중복 질문을 생성자가 피할 수 있게), 묶음 크기는 대략 size
    out, cur, last = [], [], None
    for it in items:
        d = it["cid"].split("#")[0]
        if cur and len(cur) >= size and d != last:
            out.append(cur); cur = []
        cur.append(it); last = d
    if cur:
        out.append(cur)
    (EXP / "gen_in").mkdir(parents=True, exist_ok=True)
    (EXP / "gen_out").mkdir(parents=True, exist_ok=True)
    import textwrap
    for k, b in enumerate(out):
        (EXP / "gen_in" / f"{tag}_{k:02d}.json").write_text(json.dumps(b, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        # 생성자가 Read 한 번으로 읽는 글 형식(2026-11-05): 긴 줄은 공백에서만 접는다 → 공백을 한 칸으로 줄이면 원문과 같다(support 검사·필터가 공백 무시)
        txt = []
        for it in b:
            body = "\n".join(textwrap.fill(l, 400, break_long_words=False, break_on_hyphens=False, replace_whitespace=False, drop_whitespace=True) or l
                             for l in it["text"].split("\n"))
            txt.append(f"=== cid: {it['cid']} | has_table: {str(it['has_table']).lower()} ===\n{body}\n")
        (EXP / "gen_in" / f"{tag}_{k:02d}.txt").write_text("\n".join(txt), encoding="utf-8")
    print(f"구간 {len(items)}개 → 묶음 {len(out)}개({tag}_00 ~ {tag}_{len(out) - 1:02d}), 묶음 크기 {[len(b) for b in out]}")


def filt(tag, corpus_ids):
    from qa_build import docx_filters as F
    C = json.loads(CANDS.read_text(encoding="utf-8"))
    gen = {}
    for p in sorted((EXP / "gen_out").glob(f"{tag}_*.json")):
        gen.update(json.loads(p.read_text(encoding="utf-8")))
    if corpus_ids is not None:                   # 코퍼스에서 빠진 문서(영어 아님 등)의 질문은 버림
        gen = {c: g for c, g in gen.items() if c.split("#")[0] in corpus_ids}
    stats = F.corpus_stats(doc_ids=corpus_ids)
    res = F.assemble(C, gen, stats, EXP / f"filtered_{tag}")
    q = json.loads((EXP / f"filtered_{tag}" / "queries.json").read_text(encoding="utf-8"))
    from collections import Counter
    print(f"생성 {res['generated']} → 통과 {res['passed']}, 탈락 {res['rejected']} | 이유 {res['reasons']}")
    print("유형", dict(Counter(v["type"] for v in q.values())), "| 출처", dict(Counter(v["source"] for v in q.values())),
          "| 문서", len({json.loads((EXP / f'filtered_{tag}' / 'qrels.json').read_text(encoding='utf-8'))[k]['doc_id'] for k in q}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["spans", "batches", "filter"])
    ap.add_argument("--docs", help="문서 id 목록 파일(한 줄에 하나)")
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--size", type=int, default=45)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--corpus", help="필터 코퍼스(TF-IDF·unique) 문서 목록 파일. 없으면 clean_text 전체")
    a = ap.parse_args()
    ids = [l.strip() for l in open(a.docs, encoding="utf-8") if l.strip()] if a.docs else None
    if a.cmd == "spans":
        spans(ids, a.workers)
    elif a.cmd == "batches":
        batches(ids, a.tag, a.size)
    else:
        filt(a.tag, set(l.strip() for l in open(a.corpus, encoding="utf-8") if l.strip()) if a.corpus else None)


if __name__ == "__main__":
    main()
