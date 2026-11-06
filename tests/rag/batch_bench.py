"""임베딩 배치 크기별 속도·최대 GPU 메모리 실측(tests 전용, 2026-11-03, 읽기만 하고 data·results에 쓰지 않음).

  source env.sh && CUDA_VISIBLE_DEVICES=0 .venv311/bin/python -W ignore tests/rag/batch_bench.py

글: allganize 청크(짧고 고른 lumber_t824 / 길고 들쭉날쭉한 semantic_p96.7988) + semantic 문장 3개 묶음(아주 짧음).
rag.index.embed(긴 글부터 배치, OOM이면 반으로 나눔)를 그대로 쓴다. 배치 32 결과와의 최대 차이(코사인)도 잰다.
출력: tests/rag/out/batch_bench.md
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from chunking.sentences import split_text  # noqa: E402
from common.models import load_embedder, make_encode  # noqa: E402
from rag import chunks as C  # noqa: E402
from rag import index as I  # noqa: E402
from rag.datasets import load  # noqa: E402

BATCHES = (32, 64, 128, 256)


def main():
    ds = load("allganize")
    model = load_embedder()
    sets = {}
    for name in ("lumber_t824", "semantic_p96.7988"):
        sets[name] = [r["text"] for r in C.load_chunks(ds, name)]
    sents = [s for d in sorted(ds.docs) for s in split_text(ds.docs[d], ds.lang)]
    sets["문장 3개 묶음"] = [" ".join(sents[i:i + 3]) for i in range(len(sents) - 2)][:6000]
    L = ["# 임베딩 배치 크기 실측 (allganize, RTX A5000 1장)", "",
         "| 글 | 개수 | 배치 | 시간(초) | 배치 32 대비 | 최대 GPU 메모리 | 배치 나눔 | 배치 32와 코사인 최소 |", "|---|---|---|---|---|---|---|---|"]
    for k, texts in sets.items():
        base = t_base = None
        for b in BATCHES:
            enc = make_encode(model, batch_size=b)
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize(); t0 = time.time()
            V, splits = I.embed(texts, enc, batch=b)
            torch.cuda.synchronize(); t = time.time() - t0
            mem = torch.cuda.max_memory_allocated() / 2 ** 30
            if base is None:
                base, t_base = V, t
            cos = float((V * base).sum(1).min())
            L.append(f"| {k} | {len(texts):,} | {b} | {t:.1f} | {t_base / t:.2f}배 | {mem:.1f}GB | {splits} | {cos:.6f} |")
            print(L[-1], flush=True)
    out = HERE / "out" / "batch_bench.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("저장", out)


if __name__ == "__main__":
    main()
