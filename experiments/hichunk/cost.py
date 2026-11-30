"""색인·질문 시점 비용 측정(2026-11-17): 우리 최종안(StructClimb) 대 HiChunk(+AM) 대 기준선, 같은 GPU 한 장·같은 bge-m3(fp16).

색인(문서 전체 한 번, 캐시 없이):
  ours      잎 자르기(tree_ward: 단위 임베딩 + Ward DP) + 잎 임베딩 + 통합 계층(Ward 합치기 + 위 칸 임베딩)   [src: bench.chunkers, bench.retrieval]
  HiChunk   LLM 계층 추론(실행 기록 out/splits_*.jsonl의 시간, 우리 transformers 판; 원 논문 vLLM 수치 병기) + 트리(공식 merge·build_hi_tree) + 잎 임베딩
  C200·struct·semantic  자르기 + 잎 임베딩
질문 시점(예산 4,096, 질문 임베딩 제외 — 모든 방법 공통이라 따로 적음):
  ours = 잎 순위 + climb.select + render / HC200 = tree_chunk_retrieval / HC200+AM = tree_chunk_retrieval_auto_merge / C200 = tree_chunk_retrieval
결과 out/cost.json, out/cost.md
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / "official")); sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "src"))
import retrieval_algo as RA  # noqa: E402
import splitter as SP  # noqa: E402

OUT = HERE / "out"
LAM, THETA = 42.1697, 400
PAPER_HC_SEC = {"hicbench": 5.7506, "qasper": 1.4993}       # HiChunk 논문 표 5(vLLM, 문서당 초)
TUNE = {"qasper": (0.01, 0.01), "hicbench": (0.01, 0.01)}    # 4,096 예산 최종안 δ·ε(Qasper 검증 튜닝, over.json)


def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode, make_token_counter
    from bench import chunkers as BC, data as D, retrieval as BR
    from rag import climb
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    sync = torch.cuda.synchronize
    bge_tok = AutoTokenizer.from_pretrained("BAAI/bge-m3")
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    enc = make_encode(load_embedder()); count = make_token_counter()
    enc(["warm up " * 50] * 64); sync()                                  # 예열
    over = json.loads((ROOT / "experiments/official/out/chunkers/over.json").read_text())["tune"]["4096"]
    res = {}

    def timed(fn):
        torch.cuda.reset_peak_memory_stats(); sync(); t = time.perf_counter(); out = fn(); sync()
        return out, time.perf_counter() - t, torch.cuda.max_memory_allocated() / 2 ** 30

    for ds in ("hicbench", "qasper"):
        docs, qas = D.load(ds); srecs = BC.srecs_of(docs); nd = len(docs)
        r = res[ds] = {"docs": nd, "questions": len(qas)}
        Q, tq, _ = timed(lambda: enc([q["input"].lower() for q in qas]))
        r["query_embed_ms"] = 1000 * tq / len(qas)
        # --- 우리 최종안 색인
        leaves, t1, m1 = timed(lambda: BC.chunk_docs("ours", {"lam": LAM, "theta": THETA}, docs, srecs, count, enc))
        (forest, ltx), t2, m2 = timed(lambda: BR.build_structclimb(docs, srecs, leaves, enc, llama))
        r["ours_index"] = {"chunk_s": t1, "embed_tree_s": t2, "total_s": t1 + t2, "per_doc_s": (t1 + t2) / nd, "gpu_gb": max(m1, m2),
                           "leaves": forest.n, "nodes": len(forest.nodes), "llm_calls": 0}
        # --- HiChunk 색인(LLM 이후 단계) + 기록된 LLM 시간
        recs = {}
        for line in open(OUT / f"splits_{ds}.jsonl", encoding="utf-8"):
            x = json.loads(line); recs[x["doc"]] = x

        def hc_tree():
            P = {}
            for d in sorted(docs):
                s = [[c, int(l)] for c, l in recs[d]["splits"] if c.strip()]
                s = SP.merge_over_chunk(s, bge_tok, 200)
                P[d] = SP.build_hi_tree(s, {"_id": d}, [], 0, len(s), 1, 200, ds)[1]
            return P
        P, t3, _ = timed(hc_tree)
        flat = [(d, i) for d in sorted(P) for i in range(len(P[d]))]
        V, t4, m4 = timed(lambda: enc([(P[d][i]["title"] + " " + P[d][i]["text"]).lstrip().lower() for d, i in flat]))
        llm = sum(x["sec"] for x in recs.values())
        r["hichunk_index"] = {"llm_s_ours_impl": llm, "llm_per_doc_ours_impl": llm / nd, "llm_per_doc_paper_vllm": PAPER_HC_SEC[ds],
                              "tree_s": t3, "embed_s": t4, "post_llm_per_doc_s": (t3 + t4) / nd, "gpu_gb_llm": max(c["peak_gb"] for x in recs.values() for c in x["calls"]),
                              "llm_calls": sum(len(x["calls"]) for x in recs.values()), "gen_tokens": sum(c["out_tok"] for x in recs.values() for c in x["calls"]),
                              "in_tokens": sum(c["in_tok"] for x in recs.values() for c in x["calls"])}
        # --- 기준선 색인
        for name, p in (("C200", None), ("struct", json.loads((ROOT / "experiments/official/out/chunkers/sizes.json").read_text())[
                {"hicbench": "HiCBench", "qasper": "qasper_all"}[ds]]["struct"][0])):
            ch, ta, _ = timed(lambda name=name, p=p: BC.chunk_docs(name, p, docs, srecs, count, enc))
            _, tb, _ = timed(lambda ch=ch: enc([c["text"].lower() for cs in ch.values() for c in cs]))
            r[f"{name}_index"] = {"chunk_s": ta, "embed_s": tb, "per_doc_s": (ta + tb) / nd}
        # --- 질문 시점(예산 4,096)
        pos = {}
        for k, (d, _) in enumerate(flat):
            pos.setdefault(d, []).append(k)
        objs = []
        for qi, q in enumerate(qas):
            ks = pos[q["_id"]]; o = np.argsort(-(V[ks] @ Q[qi]), kind="stable")[:128]
            objs.append({"retrieved_ids": [f"{q['_id']}_{flat[ks[int(j)]][1]}" for j in o]})
        dl, ep = over["delta"], over["eps"]
        _, tq1, _ = timed(lambda: BR.climb_contexts(forest, ltx, docs, qas, Q, dl, ep, llama, 4096))
        _, tq2, _ = timed(lambda: [RA.tree_chunk_retrieval(P, o, llama, 4096) for o in objs])
        _, tq3, _ = timed(lambda: [RA.tree_chunk_retrieval_auto_merge(P, o, llama, 4096, 200) for o in objs])
        r["query_ms"] = {"ours": 1000 * tq1 / len(qas), "HC200": 1000 * tq2 / len(qas), "HC200AM": 1000 * tq3 / len(qas)}
        print(ds, json.dumps(r, ensure_ascii=False), flush=True)
    (OUT / "cost.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    L = ["# 비용 비교(A5000 한 장, bge-m3 fp16, 같은 문서·질문)\n", "## 색인(문서당 초)\n",
         "| 데이터 | 우리 최종안(LLM 없음) | HiChunk: LLM(우리 판) | HiChunk: LLM(논문 vLLM) | HiChunk: LLM 이후(트리+임베딩) | 고정 200 | struct |",
         "|---|---|---|---|---|---|---|"]
    for ds, r in res.items():
        h = r["hichunk_index"]
        L.append(f"| {ds} | {r['ours_index']['per_doc_s']:.2f} | {h['llm_per_doc_ours_impl']:.1f} | {h['llm_per_doc_paper_vllm']:.2f} | "
                 f"{h['post_llm_per_doc_s']:.2f} | {r['C200_index']['per_doc_s']:.2f} | {r['struct_index']['per_doc_s']:.2f} |")
    L += ["\n## 질문 시점(질문당 ms, 예산 4,096, 질문 임베딩 제외)\n", "| 데이터 | 질문 임베딩 | 우리 최종안 | HC200 | HC200+AM |", "|---|---|---|---|---|"]
    for ds, r in res.items():
        q = r["query_ms"]
        L.append(f"| {ds} | {r['query_embed_ms']:.1f} | {q['ours']:.1f} | {q['HC200']:.1f} | {q['HC200AM']:.1f} |")
    L += ["\n## 자원\n", "| 데이터 | 우리: GPU 최대 | 우리: LLM 호출 | HiChunk: GPU 최대(LLM) | HiChunk: LLM 호출 | HiChunk: 입력/생성 토큰 |", "|---|---|---|---|---|---|"]
    for ds, r in res.items():
        h = r["hichunk_index"]
        L.append(f"| {ds} | {r['ours_index']['gpu_gb']:.1f}GB | 0 | {h['gpu_gb_llm']:.1f}GB | {h['llm_calls']} | {h['in_tokens']:,} / {h['gen_tokens']:,} |")
    (OUT / "cost.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
