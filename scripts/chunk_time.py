"""청킹 시간 표(LumberChunker 논문 Table 10 형식): 책 한 권씩 청킹에 걸린 시간 + 데이터셋 전체 시간 + LLM 호출 수(2026-11-09).

  source env.sh && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore scripts/chunk_time.py --dataset gutenqa --target 512 --books guten05,guten56 --total
  source env.sh && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src .venv311/bin/python -W ignore scripts/chunk_time.py --dataset gutenqa --target 512 --books guten05,guten56 --lumber

조건: configs/sizes.json의 설정 그대로, 캐시 없이(efficiency.measure와 같음: 첫 호출 준비는 재지 않음, GPU 동기화 후 시간).
  LLM 없는 청커: 책마다 따로 잼, --total이면 데이터셋 모든 문서를 한 번 더 잼.
  LumberChunker: 원 논문처럼 책 한 권을 앞에서부터 차례로(한 번에 지시문 하나, 앞 답이 다음 지시문을 정함) Gemma로 자름.
    데이터셋 전체는 본 실험 기록(data/chunks/_lumberchunker/t<θ>_pr0/<ds>.stats.json: 문서 여러 개를 묶어 배치로 돌린 시간)을 그대로 옮김.
출력: results/retrieval/summary_chunk_time.json(한 줄 = 데이터셋 × 설정 × 대상), 화면 표.
"""
import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from chunking import lumberchunker as LC  # noqa: E402
from common.filelock import locked  # noqa: E402
from rag import chunks as C  # noqa: E402
from rag import index as I  # noqa: E402
from rag import metrics as M  # noqa: E402
from rag import tune as T  # noqa: E402
from rag.datasets import load  # noqa: E402
from efficiency import sync  # noqa: E402

OUT = M.RESULTS / "summary_chunk_time.json"
ORDER = lambda c: T.CHUNKERS.index(c) if c in T.CHUNKERS else len(T.CHUNKERS)  # noqa: E731  (lumberchunker는 tune 목록 밖)


def save(rows):
    with locked(OUT):
        data = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else []
        keys = {(r["dataset"], r["name"], r["scope"]) for r in rows}
        data = [r for r in data if (r["dataset"], r["name"], r["scope"]) not in keys] + rows
        data.sort(key=lambda r: (r["dataset"], r["target"], ORDER(r["chunker"]), r["scope"]))
        tmp = OUT.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(OUT)


def time_docs(ds, rec, docs, encode, count):
    enc = encode if rec["chunker"] in C.NEEDS_ENCODE else None
    C.split_doc("Warm up sentence one. Warm up sentence two.\n\nWarm up paragraph.", rec["chunker"], rec["params"], ds.lang, enc, count)
    sync()
    t0 = time.perf_counter()
    n = 0
    for d in docs:
        n += len(C.split_doc(ds.docs[d], rec["chunker"], rec["params"], ds.lang, enc, count))
    sync()
    return round(time.perf_counter() - t0, 2), n


def row(ds, rec, scope, docs, tokens, seconds, chunks, calls=0, **extra):
    return {"dataset": ds.name, "target": rec["target"], "chunker": rec["chunker"], "name": rec["name"], "scope": scope,
            "docs": len(docs), "tokens": tokens, "seconds": seconds, "chunks": chunks, "llm_calls": calls, **extra,
            "updated": datetime.now().isoformat(timespec="seconds")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--target", type=int, default=512)
    ap.add_argument("--books", default="", help="쉼표로 문서 이름")
    ap.add_argument("--total", action="store_true", help="LLM 없는 청커의 데이터셋 전체 시간도")
    ap.add_argument("--lumber", action="store_true", help="LumberChunker만(책별 + 본 실험 기록의 전체 시간)")
    ap.add_argument("--repeat", type=int, default=1, help="LLM 없는 청커를 몇 번 재서 평균(원 논문 'Avg. Seconds')")
    a = ap.parse_args()
    ds = load(a.dataset)
    books = [b for b in a.books.split(",") if b]
    recs = sorted((r for r in T.load_sizes() if r["dataset"] == ds.name and r["target"] == a.target),
                  key=lambda r: ORDER(r["chunker"]))
    from common.models import make_token_counter
    count = make_token_counter()
    tok_of = {d: int(count([ds.docs[d]])[0]) for d in books}
    rows = []
    if a.lumber:
        rec = next(r for r in recs if r["chunker"] == "lumberchunker")
        theta = int(re.search(r"_t(\d+)", rec["name"]).group(1))
        from common.models import generate_batch, load_llm
        llm = load_llm()
        ask = lambda ps: generate_batch(llm, ps, max_new_tokens=12)  # noqa: E731
        ask(["Warm up."])
        for d in books:
            units, toks = LC.units_of(ds.docs[d], count, ds.lang, theta, False)
            sync()
            t0 = time.perf_counter()
            ranges, fails, calls = LC.segment_many({d: toks}, {d: units}, ask, theta, ds.lang, batch=1)
            sync()
            s = round(time.perf_counter() - t0, 2)
            rows.append(row(ds, rec, d, [d], tok_of[d], s, len(ranges[d]), calls, parse_fail=fails[d], title=ds.titles.get(d) if hasattr(ds, "titles") else None))
            print(f"| {d} | lumberchunker | {tok_of[d]:,} | {s:,.1f}s | 청크 {len(ranges[d]):,} | LLM {calls:,} |", flush=True)
        stp = C.lumber_dir(theta, 0) / f"{ds.name}.stats.json"
        if stp.exists():
            stx = json.loads(stp.read_text(encoding="utf-8"))
            rows.append(row(ds, rec, "total", list(ds.docs), None, stx["seconds"], None, stx["llm_calls"],
                            note=f"본 실험 기록(문서 묶음 배치 {stx.get('batch')}, max_batch_tokens {stx.get('max_batch_tokens')})"))
    else:
        from common.models import load_embedder, make_encode
        encode = make_encode(load_embedder(), batch_size=I.BATCH)
        encode(["warm up"] * 4)
        for rec in recs:
            if rec["chunker"] == "lumberchunker":
                continue
            targets = [(d, [d], tok_of[d]) for d in books] + ([("total", sorted(ds.docs), None)] if a.total else [])
            for scope, docs, tk in targets:
                runs = [time_docs(ds, rec, docs, encode, count) for _ in range(a.repeat)]
                s = round(sum(x[0] for x in runs) / len(runs), 2)
                rows.append(row(ds, rec, scope, docs, tk, s, runs[0][1], runs=[x[0] for x in runs]))
                print(f"| {scope} | {rec['chunker']} | {s:,.2f}s (각 {[x[0] for x in runs]}) | 청크 {runs[0][1]:,} |", flush=True)
    save(rows)
    print(f"저장 {OUT}")


if __name__ == "__main__":
    main()
