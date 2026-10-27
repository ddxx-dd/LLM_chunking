"""청커 4종 출력 눈으로 확인용(tests 전용, 2026-10-27): 같은 문서를 fixed·recursive·semantic·semantic_lumber로 청킹해 청크 원문을 파일로 쓴다.

  source env.sh && PYTHONPATH=src .venv311/bin/python tests/chunking/four_chunkers.py

크기 값(사용자 결정: LangChain 초기값)
  fixed     chunk_size 4,000자, overlap 200자, separator ''(글자 단위 고정 길이, 우리 fixed 설계)
  recursive chunk_size 4,000자, overlap 200자(RecursiveCharacterTextSplitter 초기값)
  semantic  백분위 95, buffer_size 1(SemanticChunker 초기값), 문장 분리만 공용 함수
  semantic_lumber θ 700, α 0.5
문서: vectara 2(2401.03305v2 + 표·수식·거대 문단이 있는 문서 1), docx 2, allganize 2, HotpotQA 2, NarrativeQA 1(가장 짧은 책), 시드 0
출력: tests/chunking/out/four_chunkers/<데이터셋>__<doc_id>/<청커>.txt  (청크마다 '===== [번호/개수] 토큰 · 글자 =====' 머리줄 + 청크 원문)
      원문은 같은 폴더 _source.txt
"""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chunking import fixed, recursive, semantic, semantic_lumber  # noqa: E402
from chunking.sentences import is_formula, is_table, paragraphs  # noqa: E402

OUT = HERE / "out" / "four_chunkers"


def pick_docs(count):
    from preprocess import longbench
    rnd = random.Random(0)
    load = lambda ds, f: json.loads(f.read_text(encoding="utf-8"))
    files = lambda ds: [f for f in sorted((ROOT / "data" / "clean_text" / ds).glob("*.json")) if not f.name.endswith(".dropped.json")]
    docs = []
    v = files("vectara")
    first = next(f for f in v if f.stem == "2401.03305v2")
    docs.append(("vectara", "en", first.stem, load("vectara", first)["text"]))
    for f in rnd.sample(v, len(v)):
        t = load("vectara", f)["text"]
        P = paragraphs(t)
        if f != first and any(is_table(p) for p in P) and "$$" in t and max(count(P)) > semantic_lumber.THETA and len(t) < 80000:
            docs.append(("vectara", "en", f.stem, t)); break
    for ds, lang in (("docx_corpus", "en"), ("allganize", "ko")):
        docs += [(ds, lang, f.stem, load(ds, f)["text"]) for f in rnd.sample(files(ds), 2)]
    docs += [("hotpotqa", "en", b["doc_id"], b["text"]) for b in rnd.sample(longbench.documents("hotpotqa"), 2)]
    nq = min(longbench.documents("narrativeqa"), key=lambda b: len(b["text"]))
    docs.append(("narrativeqa", "en", nq["doc_id"], nq["text"]))
    return docs


def main():
    from chunking.embeddings import default_encode
    from common.models import make_token_counter
    count, encode = make_token_counter(), default_encode()
    rows = []
    for ds, lang, d, text in pick_docs(count):
        res = {
            "fixed": fixed.chunk(text, 4000, 200),
            "recursive": recursive.chunk(text, 4000, 200),
            "semantic": semantic.chunk(text, encode, lang=lang),
            "semantic_lumber": semantic_lumber.chunk(text, encode, count, lang=lang),
        }
        folder = OUT / f"{ds}__{d[:60]}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "_source.txt").write_text(text, encoding="utf-8")
        for name, chunks in res.items():
            toks = count(chunks)
            body = [f"===== [{k + 1}/{len(chunks)}] {t:,}토큰 · {len(c):,}자 =====\n{c}\n" for k, (c, t) in enumerate(zip(chunks, toks))]
            (folder / f"{name}.txt").write_text("\n".join(body), encoding="utf-8")
            rows.append((ds, d[:40], name, len(chunks), sum(toks) / max(1, len(toks)), max(toks, default=0)))
    lines = ["| 데이터셋 | 문서 | 청커 | 청크 | 평균 토큰 | 최대 토큰 |", "|---|---|---|---|---|---|"]
    lines += [f"| {a} | {b} | {c} | {n} | {m:.0f} | {x:,} |" for a, b, c, n, m, x in rows]
    (OUT / "_sizes.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
    import os
    os._exit(0)
