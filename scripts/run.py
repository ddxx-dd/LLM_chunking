"""실험 1 검색 실행: configs/sizes.json의 설정(데이터셋 × 목표 크기 × 청커)마다 인덱스 → 검색 → 개발·평가 질문 채점.

  source env.sh && .venv311/bin/python -W ignore scripts/run.py --dataset allganize
  옵션: --targets 256,512,1024  --chunkers fixed,recursive,semantic,semantic_ward,paragraph,struct

먼저 scripts/tune.py로 크기를 맞춰 청크를 저장해 둬야 한다. 벡터·질문 벡터·토큰 위치표는 캐시(data/index)를 쓰고, 채점은 매번 다시 한다.
결과: results/retrieval/<데이터셋>/<설정>.hits.jsonl·.all.scores.jsonl(질문별, split 표시), results/retrieval/summary_{all,tune,eval}.json(git 추적)
실험 1 본 결과는 전체 질문(all, 질문으로 고르는 것이 없음), eval만의 평균은 실험 2와 같은 질문으로 비교할 때 쓴다.
"""
import argparse
import json
import sys
import time

from rag import experiment as X
from rag import metrics as M
from rag import tune as T
from rag.datasets import load


def table(ds_name, split="all"):
    rows = [r for r in json.loads((M.RESULTS / f"summary_{split}.json").read_text(encoding="utf-8")) if r["dataset"] == ds_name]
    size = {(r["target"], r["chunker"]): r for r in T.load_sizes() if r["dataset"] == ds_name}
    rows.sort(key=lambda r: (r["target"], T.CHUNKERS.index(r["chunker"]) if r["chunker"] in T.CHUNKERS else len(T.CHUNKERS)))
    out = [f"{ds_name} ({split} 질문 {rows[0]['questions'] if rows else 0}개)", "",
           "| 크기 | 청커 | 평균 | 중앙 | 문서 Hit@5 | 문서 MRR@10 | 근거 F1@5 | 근거 MRR@10 | (R@5) | (P@5) | 잘린 청크 |", "|" + "---|" * 11]
    for r in rows:
        s = size[(r["target"], r["chunker"])]
        out.append(f"| {r['target']} | {r['chunker']} | {r['chunk_tokens_mean']:.0f} | {s['median']:.0f} | "
                   + " | ".join(f"{r[k]:.3f}" for k in M.KEYS) + f" | {r['truncated']} |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--targets", default=",".join(map(str, T.TARGETS)))
    ap.add_argument("--chunkers", default=",".join(T.CHUNKERS))
    a = ap.parse_args()
    targets, chunkers = [int(x) for x in a.targets.split(",")], a.chunkers.split(",")
    log = lambda s: print(s, flush=True)
    t0 = time.time()
    ds = load(a.dataset)
    recs = [T.find(ds.name, t, c) for t in targets for c in chunkers]
    missing = [(t, c) for (t, c), r in zip([(t, c) for t in targets for c in chunkers], recs) if r is None]
    if missing:
        sys.exit(f"크기를 아직 맞추지 않은 설정 {missing}: scripts/tune.py --dataset {ds.name} 먼저")
    off = [r["name"] for r in recs if not r["within_tol"]]
    if off:
        log(f"주의: 목표 ±2% 밖 설정 {off}")
    from common.models import load_embedder, make_encode
    encode = make_encode(load_embedder())
    starts = M.token_starts(ds, log=log)
    log(f"{ds.name}: 문서 {len(ds.docs)}편, 질문 tune {len(ds.questions('tune'))} / eval {len(ds.questions('eval'))}, 설정 {len(recs)}개")
    for r in recs:
        X.run_config(ds, r, encode, starts, log=log)
    log(f"\n{table(ds.name, 'all')}\n\n전체 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
