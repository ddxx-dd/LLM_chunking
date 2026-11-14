"""개선판 확인 실행(tests 전용, 2026-11-12): 상한 θ(기본 400, struct와 같음)에서
  (가) 기존 제목 트리 Ward(λ, 팔꿈치)      (나) 토큰당 Ward 합치기(τ, 팔꿈치, 장끼리 안 합침)
→ 청킹 → 검색(코퍼스 전체) → 순위·예산 채점. 결과: tests/chunking/out/twn/, 요약 summary.jsonl

  source env.sh && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore tests/chunking/tree_ward_norm_run.py --dataset docx_corpus
"""
import argparse, json, statistics as st, sys, time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tree_ward_norm as N  # noqa: E402
from chunking import tree_ward as TW  # noqa: E402
from rag import budget as B, chunks as C, experiment as X, index as I, metrics as M  # noqa: E402
from rag.datasets import load  # noqa: E402

OUT = HERE / "out" / "twn"


def curve(states, fn, grid):
    pts = []
    for g in grid:
        K = E = Mt = 0
        for s in states:
            if s is None:
                continue
            segs = fn(s, g); K += len(segs); E += sum(x.sse for x in segs); Mt += sum(x.m for x in segs)
        pts.append({"lam": g, "K": K, "SSE": E, "mean_tokens": Mt / K})
    return pts


def write(ds, name, states, docs, fn, g, count, params):
    rows = []
    for d, s in zip(docs, states):
        if s is None:
            continue
        chs = TW.spans_of(s, fn(s, g)); text = ds.docs[d]
        texts = [TW.chunk_text(text, c) for c in chs]
        C.check(text, [c["main"] for c in chs], [text[a:b] for a, b in [c["main"] for c in chs]], False, d)
        for k, (c, tx, t) in enumerate(zip(chs, texts, count(texts))):
            r = {"chunk_id": f"{d}#{k}", "doc_id": d, "i": k, "start": c["main"][0], "end": c["main"][1], "n_tokens": int(t), "text": tx}
            if c["copies"]:
                r["copies"] = [list(x) for x in c["copies"]]
            rows.append(r)
    out, meta, _ = C.paths(ds.name, name, OUT / "chunks")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    meta.write_text(json.dumps({"dataset": ds.name, "chunker": "tree_ward_norm(tests)", "params": params, "corpus_hash": C.corpus_hash(ds.docs),
                                "chunks_version": C.VERSION, "name": name, "summary": C.summary(rows),
                                "created": datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False, indent=1), encoding="utf-8")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--theta", type=int, default=400)
    a = ap.parse_args()
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)  # noqa: E731
    from common.models import load_embedder, make_encode, make_token_counter
    ds = load(a.dataset); count = make_token_counter()
    base = make_encode(load_embedder()); plain = lambda t: I.embed(t, base, log=None)[0]  # noqa: E731
    enc = C.memo_encode(plain)
    docs = sorted(ds.docs)
    t0 = time.time()
    states = [TW.prepare(ds.docs[d], count, enc, a.theta, lang=ds.lang) for d in docs]
    del enc
    log(f"{ds.name}: 단위 준비 {time.time() - t0:.0f}s")
    starts = M.token_starts(ds, log=log); qs = {q.qid: q for q in ds.questions(None)}
    OUT.mkdir(parents=True, exist_ok=True)
    for var, fn, grid in (("a", N.segment_a, TW.LAM_GRID), ("pt", N.segment_pt, N.LAM_GRID)):
        pts = curve(states, fn, grid); g = N.knee(pts)
        (OUT / f"curve_{ds.name}_{var}_t{a.theta}.json").write_text(json.dumps({"points": pts, "knee": g}, indent=1))
        log(f"[{var}] 팔꿈치 {g:g}: " + ", ".join(f"{p['lam']:.3g}→{p['mean_tokens']:.0f}" for p in pts))
        name = f"twn_{var}_t{a.theta}_g{g:.4g}"
        rows = write(ds, name, states, docs, fn, g, count, {"variant": var, "theta": a.theta, "g": g})
        rec = {"name": name, "corpus_hash": C.corpus_hash(ds.docs), "target": 0, "chunker": f"twn_{var}"}
        out = X.run_config(ds, rec, plain, starts, chunks_root=OUT / "chunks", index_root=OUT / "index", results_root=OUT / "results", log=log)
        sc = B.evaluate(ds, starts, qs, C.paths(ds.name, name, OUT / "chunks")[0], I.hits_path(ds.name, name, OUT / "results"))
        t = np.array([r["n_tokens"] for r in rows])
        rec_out = {"dataset": ds.name, "name": name, "variant": var, "theta": a.theta, "g": g, "mean": float(t.mean()),
                   "p10": float(np.percentile(t, 10)), "p50": float(np.median(t)), "p90": float(np.percentile(t, 90)), "chunks": len(t),
                   **{sp: {**B.mean_by(sc, None if sp == "all" else sp), **{k: out[sp][k] for k in M.KEYS}} for sp in ("all", "tune", "eval")}}
        with open(OUT / "summary.jsonl", "a") as f:
            f.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
        log(f"끝 {name}: 평균 {t.mean():.0f}, 근거MRR {out['all']['ev_mrr10']:.3f}, @2k {rec_out['all']['evrec_2048']:.3f}")


if __name__ == "__main__":
    main()
