"""우리 청커(tree_ward, 2026-11-13 개선판 C)의 λ를 데이터셋마다 개발 질문으로 고른다(LumberChunker식). 상한 θ 400(struct max_tokens와 같음).

  source env.sh && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore scripts/tree_ward_tune.py --dataset docx_corpus
λ 격자(LAMS)마다 청킹(data/chunks) → 검색·채점(results/tree_ward_tune/) → 개발 질문 지표로 고르기.
고르기 규칙(결과를 보기 전 고정, 2026-11-13 사용자 결정 "struct를 전체적으로 이기기", 개발 질문 13개 지표 = 예산 9 + 순위 4):
  ① 큰 손해 금지: struct보다 0.02 넘게 낮은 지표가 있는 λ 제외(전부 제외되면 ① 생략)
  ② struct보다 낮지 않은 지표 수가 가장 많은 λ  ③ 같으면 근거 MRR@10이 높은 λ.
단위 임베딩·청크 임베딩은 λ 사이에서 같은 글이면 한 번만 계산(memo).
결과: results/tree_ward/tune_<데이터셋>.json {theta, rule, points[{lam, mean, chunks, dev{…}, wins}], best_lam}
"""
import argparse
import json
import statistics as st
import time

from common.config import ROOT
from rag import budget as B
from rag import chunks as C
from rag import experiment as X
from rag import index as I
from rag import metrics as M
from rag.datasets import load

LAMS = [10.0, 17.7828, 23.7137, 31.6228, 42.1697, 56.2341, 100.0]
THETA = 400
RES = ROOT / "results/tree_ward_tune"
OUT = ROOT / "results/tree_ward"
KEYS13 = ["evrec_top5", "evrec_1024", "evrec_2048", "evrec_4096", "evfull_1024", "evfull_2048", "evfull_4096", "doc_1024", "doc_2048",
          "ev_mrr10", "doc_mrr10", "doc_hit5", "ev_f1_5"]


def tune_path(ds_name):
    return OUT / f"tune_{ds_name}.json"


def dev_metrics(ds, starts, qs, chunks_path, hits_path, scores_path):
    sc = [x for x in B.evaluate(ds, starts, qs, chunks_path, hits_path) if x["split"] == "tune"]
    out = {k: st.mean(x[k] for x in sc) for k in KEYS13 if k in sc[0]}
    rk = [json.loads(l) for l in open(scores_path, encoding="utf-8")]
    rk = [x for x in rk if x["split"] == "tune"]
    out.update({k: st.mean(x[k] for x in rk) for k in ("ev_mrr10", "doc_mrr10", "doc_hit5", "ev_f1_5")})
    out["n"] = len(rk)
    return out


def choose(points, base):
    for p in points:
        p["wins"] = sum(p["dev"][k] >= base[k] - 1e-9 for k in KEYS13)
        p["worst"] = min(p["dev"][k] - base[k] for k in KEYS13)
    cand = [p for p in points if p["worst"] >= -0.02] or points
    return max(cand, key=lambda p: (p["wins"], p["dev"]["ev_mrr10"]))["lam"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)  # noqa: E731
    from common.models import load_embedder, make_encode, make_token_counter
    t0 = time.time()
    ds = load(a.dataset); count = make_token_counter()
    base = make_encode(load_embedder())
    memo = C.memo_encode(lambda t: I.embed(t, base, log=None)[0])
    starts = M.token_starts(ds, log=log); qs = {q.qid: q for q in ds.questions(None)}
    sb = M.RESULTS.parent / "main"                       # struct 결과(본 실험)
    base_dev = dev_metrics(ds, starts, qs, C.paths(ds.name, "struct")[0], I.hits_path(ds.name, "struct", sb),
                           sb / ds.name / "struct.all.scores.jsonl")
    log(f"{ds.name}: struct 개발 질문 {base_dev['n']}개, 근거 MRR {base_dev['ev_mrr10']:.4f}")
    points = []
    for lam in LAMS:
        t1 = time.time()
        name = C.build(ds, "tree_ward", {"lam": lam, "theta": THETA}, encode=memo, count=count, log_every=0)
        rec = {"name": name, "corpus_hash": C.corpus_hash(ds.docs), "target": 0, "chunker": "tree_ward"}
        X.run_config(ds, rec, memo, starts, results_root=RES, log=log)
        dev = dev_metrics(ds, starts, qs, C.paths(ds.name, name)[0], I.hits_path(ds.name, name, RES), RES / ds.name / f"{name}.all.scores.jsonl")
        m = C.meta(ds.name, name)["summary"]
        points.append({"lam": lam, "name": name, "mean": m["tokens_mean"], "chunks": m["chunks"], "dev": dev})
        log(f"λ {lam:g}: 평균 {m['tokens_mean']}토큰, 개발 근거 MRR {dev['ev_mrr10']:.4f} (struct {base_dev['ev_mrr10']:.4f}), "
            f"@2k {dev['evrec_2048']:.4f}, 상위5 {dev['evrec_top5']:.4f} ({time.time() - t1:.0f}s, memo {len(memo.store):,})")
    best = choose(points, base_dev)
    OUT.mkdir(parents=True, exist_ok=True)
    tune_path(ds.name).write_text(json.dumps({"dataset": ds.name, "theta": THETA, "corpus_hash": C.corpus_hash(ds.docs),
                                              "rule": "struct보다 0.02 넘게 낮은 지표가 없는 λ 중 안 지는 지표(13개) 최다, 동률이면 근거 MRR@10",
                                              "struct_dev": base_dev, "points": points, "best_lam": best}, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    log(f"{ds.name}: λ* = {best:g} ({time.time() - t0:.0f}s) → {tune_path(ds.name)}")


if __name__ == "__main__":
    main()
