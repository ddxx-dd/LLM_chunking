"""실험 1 효율 표: 청커마다 비용(청킹 시간·청킹 중 임베딩 토큰·인덱스·LLM에 넣을 토큰)을 같은 조건으로 잰다(2026-11-03).

  source env.sh && CUDA_VISIBLE_DEVICES=0 .venv311/bin/python -W ignore scripts/efficiency.py --dataset allganize
  옵션: --docs 100(표본 문서 수, GutenQA는 기본 10권)  --seed 0

조건: 다른 GPU 작업이 없을 때, GPU 1장, 배치 32(rag.index.BATCH와 같음), **메모 캐시 없이**(크기 맞추기 때는 같은 글을 다시 임베딩하지
  않아 semantic·lumber의 시간이 실제보다 작게 기록됨). 같은 표본 문서(문서 이름 정렬 후 시드 고정 추출)를 청커마다 차례로 자른다.
지표(configs/sizes.json의 설정마다)
  chunk_s_per_mtok   청킹 시간(초) / 표본 문서 토큰 100만 개
  embed_tok_ratio    청킹 중 임베딩 모델에 넣은 토큰 / 표본 문서 토큰(fixed·recursive 0, semantic은 문장 3개 묶음이라 약 3)
  chunks, index_s, index_mb   데이터셋 전체 청크 수, 인덱스 임베딩 시간(data/index meta), 벡터 파일 크기
  top5_tokens        질문마다 상위 5개 청크 토큰 수의 평균(results/retrieval/<데이터셋>/<설정>.all.scores.jsonl) = LLM에 넣을 양
출력: results/retrieval/summary_efficiency.json(데이터셋 × 설정 한 줄, git 추적), 표를 화면에 출력
"""
import argparse
import json
import random
import statistics as st
import sys
import time
from datetime import datetime

from common.filelock import locked
from rag import chunks as C
from rag import index as I
from rag import metrics as M
from rag import tune as T
from rag.datasets import load

OUT = M.RESULTS / "summary_efficiency.json"
DEFAULT_DOCS = {"gutenqa": 10}


def sample_docs(ds, n, seed=0):
    ids = sorted(ds.docs)
    return sorted(random.Random(seed).sample(ids, min(n, len(ids))))


class CountingEncode:
    """encode를 감싸 임베딩한 글의 토큰 수를 센다."""
    def __init__(self, encode, count):
        self.encode, self.count, self.tokens, self.texts = encode, count, 0, 0

    def __call__(self, texts):
        texts = list(texts)
        self.tokens += sum(self.count(texts)) if texts else 0
        self.texts += len(texts)
        return self.encode(texts)


def sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def measure(ds, rec, docs, encode, count, doc_tokens):
    """표본 문서를 캐시 없이 잘라 시간·임베딩 토큰을 잰다. 저장하지 않는다."""
    enc = CountingEncode(encode, count) if rec["chunker"] in C.NEEDS_ENCODE else None
    C.split_doc("Warm up sentence one. Warm up sentence two.\n\nWarm up paragraph.", rec["chunker"], rec["params"], ds.lang,
                encode if enc else None, count)        # 라이브러리 불러오기·첫 호출 준비 시간을 재지 않게(처음 재는 청커만 불리해지지 않게)
    if enc:
        enc.tokens = enc.texts = 0
    sync()
    t0 = time.perf_counter()
    for d in docs:
        C.split_doc(ds.docs[d], rec["chunker"], rec["params"], ds.lang, enc, count)
    sync()
    t = time.perf_counter() - t0
    return {"chunk_s": round(t, 2), "chunk_s_per_mtok": round(t / doc_tokens * 1e6, 2),
            "embed_tokens": enc.tokens if enc else 0, "embed_tok_ratio": round((enc.tokens if enc else 0) / doc_tokens, 3)}


def stored(ds, rec):
    """이미 있는 기록에서: 청크 수, 인덱스 시간·크기, 상위 5개 토큰 평균."""
    out = {}
    vec, meta = I.paths(ds.name, rec["name"])
    if meta.exists():
        m = json.loads(meta.read_text(encoding="utf-8"))
        out.update({"chunks": m["n"], "index_s": m["seconds"], "index_mb": round(vec.stat().st_size / 2 ** 20, 1)})
    sc = M.RESULTS / ds.name / f"{rec['name']}.all.scores.jsonl"
    if sc.exists():
        xs = [json.loads(x)["top5_tokens"] for x in sc.read_text(encoding="utf-8").splitlines()]
        out["top5_tokens"] = round(st.mean(xs), 1)
    return out


def save(rows):
    with locked(OUT):
        data = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else []
        keys = {(r["dataset"], r["name"]) for r in rows}
        data = [r for r in data if (r["dataset"], r["name"]) not in keys] + rows
        data.sort(key=lambda r: (r["dataset"], r["target"], T.CHUNKERS.index(r["chunker"])))
        tmp = OUT.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(OUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--docs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ds = load(a.dataset)
    recs = sorted((r for r in T.load_sizes() if r["dataset"] == ds.name), key=lambda r: (r["target"], T.CHUNKERS.index(r["chunker"])))
    if not recs:
        sys.exit(f"{ds.name}: configs/sizes.json에 설정이 없음(scripts/tune.py 먼저)")
    from common.models import load_embedder, make_encode, make_token_counter
    count = make_token_counter()
    encode = make_encode(load_embedder(), batch_size=I.BATCH)
    encode(["warm up"] * 4)                                   # 첫 호출 준비 시간을 재지 않게
    docs = sample_docs(ds, a.docs or DEFAULT_DOCS.get(ds.name, 100), a.seed)
    doc_tokens = sum(count([ds.docs[d] for d in docs]))
    print(f"{ds.name}: 표본 문서 {len(docs)}편, 토큰 {doc_tokens:,}", flush=True)
    rows = []
    for r in recs:
        row = {"dataset": ds.name, "target": r["target"], "chunker": r["chunker"], "name": r["name"], "sample_docs": len(docs),
               "sample_tokens": doc_tokens, "seed": a.seed, **measure(ds, r, docs, encode, count, doc_tokens), **stored(ds, r),
               "updated": datetime.now().isoformat(timespec="seconds")}
        rows.append(row)
        print(f"| {r['target']} | {r['chunker']} | {row['chunk_s_per_mtok']} | {row['embed_tok_ratio']} | {row.get('chunks')} | "
              f"{row.get('index_s')} | {row.get('index_mb')} | {row.get('top5_tokens')} |", flush=True)
    save(rows)
    print(f"저장 {OUT}")


if __name__ == "__main__":
    main()
