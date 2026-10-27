"""청커 4종이 원래 알고리즘대로 도는지 검사(tests 전용, 2026-10-27). 크기 값은 LangChain 초기값(fixed·recursive 4,000자·겹침 200, semantic 백분위 95), lumber θ 700·α 0.5.

  source env.sh && PYTHONPATH=src .venv311/bin/python tests/chunking/four_check.py

공통(모든 청커): 빈 청크 없음, 원문 글자를 빠짐없이 순서대로 덮음(공백 제외 글자열 기준: 청크마다 원문의 부분 문자열, 시작 위치가 늘어남, 빈틈 없음)
fixed      청크 ≤ 4,000자, 이웃 청크 겹침 ≤ 200자(글자 단위라 문장·낱말 경계와 무관)
recursive  청크 ≤ 4,000자, 겹침 ≤ 200자, 경계가 구분자 우선순위를 따름: 경계 자리 원문 구분자 분포(\\n\\n / \\n / 공백 / 글자 중간)
semantic   청크 = 연속 문장을 공백으로 이은 것, 자른 수 = 문장 사이 거리 중 95 백분위 초과 개수(LangChain 내부 계산을 다시 해서 비교)
lumber     청크 = 원문 잘라 낸 부분, θ 초과 청크는 단위 하나짜리(표·수식 문단·긴 문장)
문서: 데이터셋마다 무작위(vectara 30, docx 30, allganize 20, HotpotQA 30, NarrativeQA 5), 시드 1
출력: tests/chunking/out/four_check.md
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chunking import fixed, recursive, semantic, semantic_lumber  # noqa: E402
from chunking.sentences import split_text  # noqa: E402

SIZE, OVER = 4000, 200


def ns(t):
    return "".join(t.split())


def cover(text, chunks, overlap=True):
    """공백 뺀 글자열에서 청크 위치를 순서대로 찾음 → (모두 찾음, 빈틈 글자 수, 최대 겹침 글자 수).
    겹침이 없는 청커(semantic, lumber)는 바로 앞 청크 끝에서 시작해야 한다('Lett.' 같은 짧은 청크가 앞쪽 같은 글자에 잡히지 않게)."""
    T = ns(text)
    pos, spans = 0, []
    for c in chunks:
        k = T.find(ns(c), max(0, pos - 2 * OVER - 50)) if overlap else (pos if T.startswith(ns(c), pos) else -1)
        if k < 0 or (spans and k < spans[-1][0]):
            return False, None, None
        spans.append((k, k + len(ns(c)))); pos = k + len(ns(c))
    gaps = (spans[0][0] - 0) + sum(max(0, b[0] - a[1]) for a, b in zip(spans, spans[1:])) + (len(T) - spans[-1][1])
    over = max([max(0, a[1] - b[0]) for a, b in zip(spans, spans[1:])], default=0)
    return True, gaps, over


def boundary_kind(text, chunk_next):
    """다음 청크가 원문에서 시작하는 자리 바로 앞이 무엇인지(recursive 구분자 확인)."""
    i = text.find(chunk_next[:80])
    if i <= 0:
        return "?"
    before = text[max(0, i - 2):i]
    if before.endswith("\n\n"):
        return "\\n\\n"
    if before.endswith("\n"):
        return "\\n"
    if before.endswith(" "):
        return "공백"
    return "글자 중간"


def semantic_expected_cuts(text, encode, lang):
    from langchain_experimental.text_splitter import SemanticChunker
    from chunking.embeddings import as_langchain
    sents = split_text(text, lang) or [text]
    if len(sents) < 2:
        return sents, 0
    sp = SemanticChunker(as_langchain(encode))
    dist, _ = sp._calculate_sentence_distances(sents)
    return sents, int(np.sum(np.asarray(dist) > np.percentile(dist, 95)))


def main():
    from chunking.embeddings import default_encode
    from common.models import make_token_counter
    from preprocess import longbench
    count, enc0 = make_token_counter(), default_encode()
    cache = {}

    def encode(ts):
        ts = list(ts)
        miss = [t for t in dict.fromkeys(ts) if t not in cache]
        if miss:
            for t, v in zip(miss, enc0(miss)):
                cache[t] = v
        return np.asarray([cache[t] for t in ts], dtype=np.float32)

    rnd = random.Random(1)
    docs = []
    for ds, lang, n in (("vectara", "en", 30), ("docx_corpus", "en", 30), ("allganize", "ko", 20)):
        fs = [f for f in sorted((ROOT / "data" / "clean_text" / ds).glob("*.json")) if not f.name.endswith(".dropped.json")]
        docs += [(ds, lang, f.stem, json.loads(f.read_text(encoding="utf-8"))["text"]) for f in rnd.sample(fs, n)]
    for ds, n in (("hotpotqa", 30), ("narrativeqa", 5)):
        docs += [(ds, "en", b["doc_id"], b["text"]) for b in rnd.sample(longbench.documents(ds), n)]
    R = {}
    for ds, lang, d, text in docs:
        out = {"fixed": fixed.chunk(text, SIZE, OVER), "recursive": recursive.chunk(text, SIZE, OVER),
               "semantic": semantic.chunk(text, encode, lang=lang)}
        lc, lu, lr = semantic_lumber.chunk(text, encode, count, lang=lang, return_ranges=True)
        out["semantic_lumber"] = lc
        for name, chunks in out.items():
            r = R.setdefault((ds, name), Counter())
            r["문서"] += 1; r["청크"] += len(chunks)
            r["빈 청크"] += sum(not c.strip() for c in chunks)
            ok, gaps, over = cover(text, chunks, overlap=name in ("fixed", "recursive"))
            r["덮기 실패(순서·위치)"] += not ok
            if ok:
                r["빠진 글자"] += gaps
                r["최대 겹침(글자)"] = max(r["최대 겹침(글자)"], over)
            if name in ("fixed", "recursive"):
                r[f"{SIZE}자 초과 청크"] += sum(len(c) > SIZE for c in chunks)
            if name == "recursive":
                for c in chunks[1:]:
                    r["경계 " + boundary_kind(text, c)] += 1
            if name == "fixed":
                r["경계 글자 중간"] += sum(boundary_kind(text, c) == "글자 중간" for c in chunks[1:])
                r["경계 수"] += len(chunks) - 1
        sents, exp = semantic_expected_cuts(text, encode, lang)
        r = R[(ds, "semantic")]
        r["1문장 청크"] += sum(1 for c in out["semantic"] if len(split_text(c, lang)) <= 1)
        r["문장"] += len(sents); r["자른 수"] += len(out["semantic"]) - 1; r["기대 자른 수(95 백분위 초과)"] += exp
        r["자른 수 ≠ 기대"] += (len(out["semantic"]) - 1) != exp
        r = R[(ds, "semantic_lumber")]
        toks = count(lc)
        r["θ 초과 청크"] += sum(t > semantic_lumber.THETA for t in toks)
        r["θ 초과인데 단위 여럿"] += sum(t > semantic_lumber.THETA and j - i > 1 for t, (i, j) in zip(toks, lr))
    L = ["# 청커 4종 알고리즘 검사(LangChain 초기값, lumber θ 700·α 0.5)", ""]
    for name in ("fixed", "recursive", "semantic", "semantic_lumber"):
        keys = []
        for (ds, n), r in R.items():
            if n == name:
                keys += [k for k in r if k not in keys]
        L += [f"## {name}", "", "| 데이터셋 | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
        for (ds, n), r in R.items():
            if n == name:
                L.append(f"| {ds} | " + " | ".join(f"{r[k]:,}" for k in keys) + " |")
        L.append("")
    (HERE / "out" / "four_check.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
    import os
    os._exit(0)
