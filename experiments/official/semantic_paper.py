"""원 논문(HiChunk) semantic 설정 재현(tests 전용, 2026-11-16), 임베딩만 bge-m3.

원 논문: pipeline/chunking/SemanticChunk/semantic_chunk.py = LlamaIndex SemanticSplitterNodeParser(buffer_size=1,
breakpoint_percentile_threshold=74, bge-large-en-v1.5), 색인은 SC100000(크기 상한 없음 → 분할 결과 그대로 청크).
LlamaIndex 알고리즘(설치 없이 같은 동작으로 구현):
  문장 = nltk PunktSentenceTokenizer()(학습 안 된 기본 객체)의 span으로 자르되 다음 문장 시작까지 포함(공백 보존, 이어 붙이면 원문)
  묶음 = 앞뒤 buffer_size 문장을 ''로 이어 붙인 글 → 임베딩 → 이웃 묶음 거리 = 1 − 코사인
  문턱 = 거리들의 백분위 74 → 문턱보다 큰 거리 뒤에서 자름, 청크 = 문장들을 ''로 이어 붙임
평가: official_chunkers와 같은 틀(소문자화, 문서별, 상위 128, 공식 tree_chunk_retrieval, 예산 4,096/2,048/1,024), ERec.

  source env.sh && OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore experiments/official/semantic_paper.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "src"))
import official_chunkers as O  # noqa: E402
import official_eval as OE  # noqa: E402

PCT, BUF = 74, 1


def li_sentences(text, tok):
    spans = list(tok.span_tokenize(text))
    return [text[s:(spans[i + 1][0] if i + 1 < len(spans) else len(text))] for i, (s, _) in enumerate(spans)]


def li_semantic(text, tok, enc, pct=PCT):
    sents = li_sentences(text, tok)
    if len(sents) <= 1:
        return ["".join(sents)] if sents else []
    comb = ["".join(sents[max(0, i - BUF):i + BUF + 1]) for i in range(len(sents))]
    E = enc(comb)
    dist = [1.0 - float(E[i] @ E[i + 1]) for i in range(len(sents) - 1)]
    th = np.percentile(dist, pct)
    cuts = [i for i, d in enumerate(dist) if d > th]
    out, st = [], 0
    for i in cuts:
        out.append("".join(sents[st:i + 1])); st = i + 1
    if st < len(sents):
        out.append("".join(sents[st:]))
    return out


def main():
    import torch
    from nltk.tokenize import PunktSentenceTokenizer
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    tok = PunktSentenceTokenizer()
    data = OE.build_data()
    cx = O.Ctx()
    res = {}
    for ds, (docs, qas) in data.items():
        chunks = {d: [{"text": c} for c in li_semantic(docs[d], tok, cx.memo) if c.strip()] for d in sorted(docs)}
        Q = cx.lmemo([q["input"].lower() for q in qas])
        sizes = cx.count([c["text"] for cs in chunks.values() for c in cs])
        res[ds] = {"chunks": len(sizes), "mean_tok": float(np.mean(sizes)), "median_tok": float(np.median(sizes)),
                   "p90_tok": float(np.percentile(sizes, 90)), "max_tok": int(max(sizes))}
        key = "evidences_first" if ds.startswith("qasper") else "evidences"
        for B in O.BUDGETS:
            ctxs = O.flat_contexts(cx, chunks, qas, Q, B)
            er = O.erec_list(ds, qas, ctxs, key)
            r = {"erec": 100 * float(np.mean(er))}
            if ds == "HiCBench":
                for cl in ("T1", "T2"):
                    r[cl] = 100 * float(np.mean([e for e, q in zip(er, qas) if cl in (q.get("all_classes") or [])]))
            res[ds][B] = r
            print(ds, B, res[ds]["mean_tok"], r, flush=True)
    (O.OUT / "semantic_paper.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
