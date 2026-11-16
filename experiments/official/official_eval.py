"""공식 방식(HiChunk 저장소) 그대로의 검색 평가(tests 전용, 2026-11-15).

데이터(공식 형식):
  qasper_all — Qasper 시험 분할 416편. 문서 글 = process_train_data.ipynb 규칙(제목\n초록\n'#'*수준 절이름\n문단…).
               질문 = 답 있는 질문 1,372개. answers = 답 있는 주석자마다 하나(free_form / extractive 이어 붙임 / yes·no).
               evidences = 두 판으로 계산: all(답 있는 주석자 근거 합집합), first(첫 답 있는 주석자 근거) — 공식 구성이 공개되지 않아 둘 다 보고.
  HiCBench   — 받은 docs/*.txt, qas/HiCBench.jsonl 그대로(130편, 1,200문항).
검색: bge-m3 dense(fp16), 청크·질문 소문자화, 문서별 색인, 상위 128. 문맥: tree_chunk_retrieval(순위대로 '\n\n' 연결, Llama-3.1-8B 토크나이저 4,096에서 자름).
지표: ERec(eval.py 식 그대로).

  source env.sh && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore experiments/official/official_eval.py C200
결과 experiments/official/out/{data/*.jsonl, ctx_<chunker>_<ds>.jsonl, erec.json}
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "src"))
import hichunk_official as H  # noqa: E402

OUT = HERE / "out"
TOKEN_NUM, TOPK = 4096, 128
GEN_TOK = "meta-llama/Llama-3.1-8B-Instruct"


def qasper_answer(a):
    if a["free_form_answer"]:
        return a["free_form_answer"]
    if len(a["extractive_spans"]):
        return ", ".join(a["extractive_spans"])
    if a["yes_no"] is not None:
        return "Yes" if a["yes_no"] else "No"
    return ""


def build_data():
    import pandas as pd
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    p = OUT / "data" / "qasper_all.jsonl"
    if not p.exists():
        df = pd.read_parquet(ROOT / "data/raw_bench/qasper/qasper/test/0000.parquet")
        docs, qas = {}, []
        for _, r in df.iterrows():
            t = (r["title"] or "") + "\n" + (r["abstract"] or "")
            ft = r["full_text"]
            for name, paras in zip(ft["section_name"], ft["paragraphs"]):
                paras = list(paras)
                if name:
                    titles = [x.strip() for x in name.split(":::")]
                    t += "\n" + "#" * len(titles) + " " + titles[-1] + "\n" + "\n".join(paras)
                else:
                    t += "\n" + "\n".join(paras)
            docs[r["id"]] = t
            for q, ans in zip(r["qas"]["question"], r["qas"]["answers"]):
                ok = [a for a in ans["answer"] if not a["unanswerable"]]
                if not ok:
                    continue
                answers = [x for x in dict.fromkeys(qasper_answer(a) for a in ok) if x]
                ev_all = list(dict.fromkeys(e for a in ok for e in a["evidence"]))
                ev_first = list(ok[0]["evidence"])
                qas.append({"input": q, "answers": answers, "evidences": ev_all, "evidences_first": ev_first,
                            "all_classes": None, "_id": r["id"]})
        json.dump(docs, open(OUT / "data" / "qasper_all_docs.json", "w"))
        with open(p, "w") as f:
            for i, q in enumerate(qas):
                f.write(json.dumps({**q, "index": i}, ensure_ascii=False) + "\n")
    p2 = OUT / "data" / "HiCBench.jsonl"
    if not p2.exists():
        src = ROOT / "data/raw_bench/hicbench/extracted/dataset"
        docs = {f.stem: f.read_text(encoding="utf-8") for f in sorted((src / "docs/HiCBench").glob("*.txt"))}
        json.dump(docs, open(OUT / "data" / "HiCBench_docs.json", "w"))
        with open(p2, "w") as f:
            for line in open(src / "qas/HiCBench.jsonl"):
                f.write(line if line.endswith("\n") else line + "\n")
    out = {}
    for ds in ("qasper_all", "HiCBench"):
        docs = json.load(open(OUT / "data" / f"{ds}_docs.json"))
        qas = [json.loads(l) for l in open(OUT / "data" / f"{ds}.jsonl")]
        miss = sum(q["_id"] not in docs for q in qas)
        print(f"{ds}: 문서 {len(docs)}, 질문 {len(qas)}, 문서 없는 질문 {miss}", flush=True)
        out[ds] = (docs, [q for q in qas if q["_id"] in docs])
    return out


def chunk_C200(ds, docs):
    return {d: [s.strip() for s in H.split_long_sentence(t, 200, ds)] for d, t in docs.items()}


CHUNKERS = {"C200": chunk_C200}


def run(chunker, data, enc, tok):
    res = {}
    for ds, (docs, qas) in data.items():
        t0 = time.time()
        chunks = CHUNKERS[chunker](ds, docs)
        flat = [(d, i) for d in sorted(chunks) for i in range(len(chunks[d]))]
        V = enc([chunks[d][i].lower() for d, i in flat])
        Q = enc([q["input"].lower() for q in qas])
        pos = {}
        for k, (d, i) in enumerate(flat):
            pos.setdefault(d, []).append(k)
        er, er_first, rows = [], [], []
        for qi, q in enumerate(qas):
            ks = pos[q["_id"]]
            s = V[ks] @ Q[qi]
            order = [int(x) for x in np.argsort(-s, kind="stable")[:TOPK]]
            ctx, _ = H.tree_chunk_retrieval(chunks[q["_id"]], order, tok, TOKEN_NUM)
            er.append(H.evidence_recall(ds, q["evidences"], ctx))
            if "evidences_first" in q:
                er_first.append(H.evidence_recall(ds, q["evidences_first"], ctx))
            rows.append({"index": q["index"], "_id": q["_id"], "retrieved": order, "context": ctx, "erec": er[-1]})
        with open(OUT / f"ctx_{chunker}_{ds}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n = [len(c) for c in chunks.values()]
        r = {"chunks": int(sum(n)), "mean_words": float(np.mean([len(H.get_word_list(c)) for cs in chunks.values() for c in cs])),
             "erec": 100 * float(np.mean(er))}
        if er_first:
            r["erec_first"] = 100 * float(np.mean(er_first))
        if ds == "HiCBench":
            for cl in ("T1", "T2"):
                sel = [e for e, q in zip(er, qas) if cl in (q.get("all_classes") or [])]
                r[f"erec_{cl}"] = 100 * float(np.mean(sel)); r[f"n_{cl}"] = len(sel)
        res[ds] = r
        print(f"[{chunker}] {ds}: {r} ({time.time() - t0:.0f}s)", flush=True)
    return res


def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    data = build_data()
    tok = AutoTokenizer.from_pretrained(GEN_TOK)
    enc = make_encode(load_embedder())
    p = OUT / "erec.json"
    allres = json.loads(p.read_text()) if p.exists() else {}
    for ch in sys.argv[1:] or ["C200"]:
        allres[ch] = run(ch, data, enc, tok)
        p.write_text(json.dumps(allres, ensure_ascii=False, indent=1))
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
