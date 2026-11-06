"""src/chunking/semantic_ward.py(편입판)와 tests/chunking/cosine_merge.py ward 판(실험에 쓴 코드)이 실제 문서에서 같은 청크를 내는지 대조(2026-11-06).

  source env.sh && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore tests/chunking/ward_src_check.py
데이터셋마다 문서를 시드 고정으로 뽑아(GutenQA는 책이 길어 5권), θ 3개(400 / 704 / 1,400)에서 두 판의 청크 글을 비교한다.
같은 임베딩 함수(bge-m3 fp16, index.embed, 메모)를 두 판에 똑같이 넣는다. 결과: tests/chunking/out/ward_src_check.md
"""
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))

import cosine_merge as CM  # noqa: E402
from chunking import semantic_lumber as L, semantic_ward as W  # noqa: E402
from rag import chunks as C, index as I  # noqa: E402
from rag.datasets import load  # noqa: E402

N_DOCS = {"allganize": 30, "vectara": 30, "docx_corpus": 30, "gutenqa": 5}
THETAS = (400, 704, 1400)


def main():
    from common.models import load_embedder, make_encode, make_token_counter
    count = make_token_counter()
    base = make_encode(load_embedder())
    enc = C.memo_encode(lambda ts: I.embed(list(ts), base)[0])
    rows, bad = [], []
    for name, n in N_DOCS.items():
        ds = load(name)
        ids = sorted(random.Random(0).sample(sorted(ds.docs), n))
        sub = type("D", (), {"docs": {d: ds.docs[d] for d in ids}, "lang": ds.lang})()
        for theta in THETAS:
            old = CM.chunk_all(sub, "ward", theta, enc, count)                    # tests판(실험 코드)
            same = n_chunks = 0
            for d in ids:
                new = W.chunk(ds.docs[d], enc, count, ds.lang, theta)             # src판
                n_chunks += len(new)
                if new == old[d]:
                    same += 1
                else:
                    bad.append((name, theta, d))
            rows.append((name, theta, n, same, n_chunks))
            print(f"{name} θ{theta}: 문서 {same}/{n} 같음, 청크 {n_chunks}", flush=True)
    L_ = ["# semantic_ward src판 = tests판 대조 (2026-11-06)", "", "| 데이터셋 | θ | 문서 | 청크가 완전히 같은 문서 | 청크 수(src) |", "|---|---|---|---|---|"]
    L_ += [f"| {a} | {t} | {n} | {s} | {c} |" for a, t, n, s, c in rows]
    L_ += ["", f"다른 문서: {bad if bad else '없음'}"]
    (HERE / "out" / "ward_src_check.md").write_text("\n".join(L_) + "\n", encoding="utf-8")
    print("다른 문서:", bad or "없음")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
