"""실험 1 크기 맞추기: 데이터셋마다 네 청커의 평균 청크 크기를 목표(256·512·1,024 bge-m3 토큰)에 맞추고 최종 청크를 저장한다.

  source env.sh && .venv311/bin/python -W ignore scripts/tune.py --dataset allganize
  옵션: --targets 256,512,1024  --chunkers fixed,recursive,semantic,semantic_lumber

결과: configs/sizes.json(데이터셋 × 목표 × 청커 → 손잡이 값·실제 평균·분포·시도 기록, git 추적), data/chunks/<데이터셋>/<설정>.jsonl
이미 맞춘 것(같은 코퍼스)은 건너뛴다. 질문은 쓰지 않는다. 다음 단계: scripts/run.py
"""
import argparse
import sys
import time

from rag import tune as T
from rag.datasets import load


def table(ds_name):
    rows = [r for r in T.load_sizes() if r["dataset"] == ds_name]
    out = ["| 목표 | 청커 | 설정 | 평균 | 오차 | 중앙 | 하위10%~상위10% | 최대 | 8,192 초과 | 20토큰 미만 | 청크 | 시도 |", "|" + "---|" * 12]
    for r in rows:
        out.append(f"| {r['target']} | {r['chunker']} | {r['name']} | {r['mean']} | {r['error']:+.1%}{'' if r['within_tol'] else ' ⚠'} | "
                   f"{r['median']} | {r['p10']}~{r['p90']} | {r['max']} | {r['over_embed_max']} | {r['under_20']:.1%} | {r['chunks']:,} | {len(r['tries'])} |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--targets", default=",".join(map(str, T.TARGETS)))
    ap.add_argument("--chunkers", default=",".join(T.CHUNKERS))
    a = ap.parse_args()
    targets = [int(x) for x in a.targets.split(",")]
    chunkers = a.chunkers.split(",")
    bad = [c for c in chunkers if c not in T.CHUNKERS]
    if bad:
        sys.exit(f"모르는 청커 {bad}")
    log = lambda s: print(s, flush=True)

    t0 = time.time()
    ds = load(a.dataset)
    from common.models import make_token_counter
    count = make_token_counter()
    tpc = T.tokens_per_char(ds, count)
    log(f"{ds.name}: 문서 {len(ds.docs)}편, 글자당 토큰 {tpc:.3f}")
    from rag import chunks as C
    todo = [(c, t) for c in chunkers for t in targets
            if not ((r := T.find(ds.name, t, c)) and r["corpus_hash"] == C.corpus_hash(ds.docs) and C.paths(ds.name, r["name"])[1].exists())]
    encode, sem = None, None
    if any(c in ("semantic", "semantic_lumber") for c, _ in todo):
        from common.models import load_embedder, make_encode
        from rag import index as I
        base = make_encode(load_embedder())
        splits = []

        def safe(texts):                         # 긴 글부터 배치, 메모리 부족이면 그 배치만 반으로 나눠 다시(index.embed와 같은 방식)
            V, n = I.embed(texts, base, log=log)
            splits.append(n)
            return V
        encode = C.memo_encode(safe)
    if any(c == "semantic" for c, _ in todo):
        t1 = time.time()
        sem = T.SemanticCache(ds.docs, ds.lang, encode)
        T.check_semantic_cache(ds, sem, encode)
        log(f"semantic 문장 거리 {len(encode.store):,}개 임베딩, 진짜 semantic.chunk와 대조 통과, {time.time() - t1:.0f}s")
    meters = {c: T.Meter(ds, c, encode, count, sem) for c in chunkers}
    for c in chunkers:
        for t in targets:
            T.fit(ds, c, t, meters[c], tpc, log=log)
    if encode is not None:
        log(f"임베딩 {len(encode.store):,}개, 메모리 부족으로 배치를 나눈 횟수 {sum(splits)}")
    log(f"\n{table(ds.name)}\n\n전체 {time.time() - t0:.0f}s, configs/sizes.json")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
