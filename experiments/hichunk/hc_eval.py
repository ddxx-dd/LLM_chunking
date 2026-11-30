"""HiChunk 결과로 HC200·HC200+AM 문맥을 공식 방식 그대로 만들고 ERec 채점(2026-11-17).

공식 흐름(pipeline/mBGE.sh HC 200 → indexing.py → passage_retrieval.py → pred.py, 사본 official/는 수정 없음):
  splits(hichunk_run 출력) → 빈 조각 제거 → merge_max_level(10) → merge_over_chunk(bge-m3 토크나이저, 200) → build_hi_tree(200, 잎 = 200단어 분할)
  → 잎 임베딩(제목 '' + 글, 소문자, bge-m3) → 질문(소문자) 문서별 상위 128 → 문맥:
     HC200     = retrieval_algo.tree_chunk_retrieval        (auto_merge 0)
     HC200+AM  = retrieval_algo.tree_chunk_retrieval_auto_merge (auto_merge 1)
  예산은 Llama-3.1-8B 토크나이저 4,096(공식) + 2,048·1,024(보조). ERec = 공식 식(src/bench).
HiChunk 실패 문서는 문서 전체를 한 조각([[글, 1]])으로 대체하고 수를 보고.
결과 out/hc_eval.json, out/hc_eval.md, 질문별 문맥·ERec out/ctx_<HC200|HC200AM>_<데이터셋>_<예산>.jsonl
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / "official")); sys.path.insert(0, str(ROOT / "src"))
import retrieval_algo as RA  # noqa: E402  (공식 사본)
import splitter as SP  # noqa: E402  (공식 사본)

OUT = HERE / "out"
BUDGETS = [4096, 2048, 1024]
TOPK = 128
PAPER = {"hicbench": {"HC200": {"T1": 78.52, "T2": 78.76}, "HC200AM": {"T1": 81.59, "T2": 80.96}, "C200": {"T1": 74.84, "T2": 74.61}},
         "qasper": {"HC200": 86.16, "HC200AM": 87.49, "C200": 84.08}}      # HiChunk 표 4, Llama-3.1-8B 행(열 구분은 추정)


def merge_max_level(splits, max_level):                     # 공식 indexing.py 그대로
    _splits = []
    for [c, l] in splits:
        if l > max_level:
            _splits[-1][0] += c
        else:
            _splits.append([c, l])
    return _splits


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode
    from bench import data as D, retrieval as BR
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    bge_tok = AutoTokenizer.from_pretrained("BAAI/bge-m3")
    llama_tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    enc = make_encode(load_embedder())
    res = json.loads((OUT / "hc_eval.json").read_text()) if (OUT / "hc_eval.json").exists() else {}   # 데이터셋별로 합쳐 저장
    args = [x for x in sys.argv[1:] if not x.startswith("--size=")]
    size = int(next((x.split("=")[1] for x in sys.argv[1:] if x.startswith("--size=")), 200))   # 다시 자르기 크기(공식 200, 크기 맞춤 판은 다른 값)
    for ds in (args or ["hicbench", "qasper"]):
        docs, qas = D.load(ds)
        recs = {}
        for line in open(OUT / f"splits_{ds}.jsonl", encoding="utf-8"):
            r = json.loads(line); recs[r["doc"]] = r
        miss = [d for d in docs if d not in recs or "splits" not in recs[d]]
        log(f"{ds}: 문서 {len(docs)}, HiChunk 결과 {len(recs)}, 실패·없음 {len(miss)}")
        passages = {}
        for d in sorted(docs):
            splits = recs[d]["splits"] if d not in miss else [[docs[d], 1]]
            splits = [[c, int(l)] for c, l in splits if c.strip() != ""]
            splits = merge_max_level(splits, 10)
            splits = SP.merge_over_chunk(splits, bge_tok, size)
            _, chunks = SP.build_hi_tree(splits, {"_id": d}, [], 0, len(splits), 1, size, ds)
            passages[d] = chunks
        flat = [(d, i) for d in sorted(passages) for i in range(len(passages[d]))]
        V = enc([(passages[d][i]["title"] + " " + passages[d][i]["text"]).lstrip().lower() for d, i in flat])
        Q = enc([q["input"].lower() for q in qas])
        pos = {}
        for k, (d, _) in enumerate(flat):
            pos.setdefault(d, []).append(k)
        n_leaf = len(flat)
        log(f"{ds}: 잎 {n_leaf:,}개(문서당 {n_leaf / len(docs):.1f}), 평균 {np.mean([len(SP.get_word_list(passages[d][i]['text'])) for d, i in flat]):.0f}단어")
        objs = []
        for qi, q in enumerate(qas):
            ks = pos[q["_id"]]
            order = np.argsort(-(V[ks] @ Q[qi]), kind="stable")[:TOPK]
            objs.append({"retrieved_ids": [f"{q['_id']}_{flat[ks[int(j)]][1]}" for j in order]})
        key = ds if size == 200 else f"{ds}@HC{size}"
        res[key] = {"leaves": n_leaf, "failed_docs": len(miss), "size": size}
        for B in BUDGETS:
            for name, fn in ((f"HC{size}", lambda o, B=B: RA.tree_chunk_retrieval(passages, o, llama_tok, B)),
                             (f"HC{size}AM", lambda o, B=B: RA.tree_chunk_retrieval_auto_merge(passages, o, llama_tok, B, size))):
                t0 = time.time()
                ctxs, merges = [], []
                for o in objs:
                    c, mc = fn(o); ctxs.append(c); merges.append(mc)
                er = np.array(BR.erec(ds, qas, ctxs))
                r = {"erec": 100 * float(er.mean()), "merge_count": float(np.mean(merges))}
                if ds == "hicbench":
                    for cl in ("T1", "T2"):
                        r[cl] = 100 * float(np.mean([e for e, q in zip(er, qas) if cl in (q.get("all_classes") or [])]))
                res[key][f"{name}@{B}"] = r
                with open(OUT / f"ctx_{name}_{ds}_{B}.jsonl", "w", encoding="utf-8") as f:
                    for q, c, e in zip(qas, ctxs, er):
                        f.write(json.dumps({"index": q["index"], "_id": q["_id"], "context": c, "erec": float(e)}, ensure_ascii=False) + "\n")
                log(f"{ds} {name} @{B}: {r} ({time.time() - t0:.0f}s)")
    (OUT / "hc_eval.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    L = ["# HiChunk 재현(우리 실행, transformers 판) 대 원 논문(Llama-3.1-8B 행) — ERec@4,096 ×100\n",
         "| 데이터 | 판 | 우리 | 원 논문 | 차이 |", "|---|---|---|---|---|"]
    for ds, r in res.items():
        for name in ("HC200", "HC200AM"):
            x = r.get(f"{name}@4096")
            if not x:
                continue
            if ds == "hicbench":
                for cl in ("T1", "T2"):
                    p = PAPER[ds][name][cl]
                    L.append(f"| HiCBench {cl} | {name} | {x[cl]:.1f} | {p:.1f} | {x[cl] - p:+.1f} |")
            else:
                p = PAPER[ds][name]
                L.append(f"| Qasper | {name} | {x['erec']:.1f} | {p:.1f} | {x['erec'] - p:+.1f} |")
    L.append("\n참고: 같은 틀의 고정 200 재현 = HiCBench T1 73.9(논문 74.8), T2 75.4(74.6), Qasper 85.5(84.1). 예산 2,048·1,024 결과는 hc_eval.json.")
    (OUT / "hc_eval.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    log("ALLDONE")


if __name__ == "__main__":
    main()
