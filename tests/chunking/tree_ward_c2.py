"""개선판 C2 시험(tests 전용, 2026-11-13): Ward는 주제 경계만, 같은 주제 안은 상한 때문에 꼭 필요한 만큼만 자르기.

struct(section_struct) 뼈대 그대로. struct가 크기로 채우는 구간(하위 절 없는 큰 절, 큰 절 머리 부분)마다
  ① 주제 경계: tree_ward.dp_ranges(상한 없음) = min Σ[SSE + λ] → 주제 덩어리
  ② 주제 덩어리 ≤ θ → 한 청크 / > θ → 판에 따라
       fill : struct처럼 문단 단위로 앞에서부터 θ까지 채움(section_struct.pack)
       best : θ를 지키는 최소 개수 K(단위 단위 앞에서부터 채우기로 계산 — 구간 나누기에서 최소 개수를 주는 방법)로,
              Σ SSE 최소 위치(ward_fixedk.dp_fixed)
λ → ∞이면 ①에서 경계가 없어져 fill = struct, best = 개수 고정 Ward와 같다.

  source env.sh && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore tests/chunking/tree_ward_c2.py --dataset vectara
입력 tests/chunking/out/wfk/cache/<ds>_t400.pkl(struct와 같은 단위·임베딩) / 결과 tests/chunking/out/tw2/, summary.jsonl
"""
import argparse
import json
import pickle
import statistics as st
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src")); sys.path.insert(0, str(HERE))
import ward_fixedk as F  # noqa: E402
from chunking import section_struct as SS  # noqa: E402
from chunking import tree_ward as TW  # noqa: E402
from rag import budget as B, chunks as C, experiment as X, index as I, metrics as M  # noqa: E402
from rag.datasets import load  # noqa: E402

OUT = HERE / "out" / "tw2"
CAP = 400
LAMS = [17.7828, 31.6228, 56.2341, 100.0]


def min_count(tok, cap, so):
    """[0, n) 단위를 청크 ≤ cap(단위 하나는 예외), 복사 단위는 맨 앞으로 나눌 때 최소 개수(앞에서부터 채우기)."""
    k, size = 0, None
    for t, s in zip(tok, so):
        if size is None or s or size + t > cap:
            k += 1; size = t
        else:
            size += t
    return k


def make_packer(text, units, V, lam, mode):
    tok = [u["tok"] for u in units]; so = [bool(u["copies"]) for u in units]; ps = SS.para_starts(text, units)

    def packer(a, b):
        out = []
        topics = [(a + i, a + j) for i, j in TW.dp_ranges(tok[a:b], V[a:b], 10 ** 9, lam, so[a:b])]
        for x, y in topics:
            if sum(tok[x:y]) <= CAP or y - x == 1:
                out.append((x, y))
            elif mode == "fill":
                out += SS.pack(x, y, tok, CAP, so, ps)
            else:
                K = min_count(tok[x:y], CAP, so[x:y])
                out += [(x + i, x + j) for i, j in F.dp_fixed(tok[x:y], V[x:y], CAP, K, so[x:y])]
        return out
    return packer


def chunk_doc(args):
    text, srec, units, V, lam, mode = args
    if not units:
        return []
    tok = [u["tok"] for u in units]; so = [bool(u["copies"]) for u in units]
    ih = [u["head"] and not u["glued_head"] for u in units]
    rg = SS.solve(SS.build_tree(text, srec, units), tok, CAP, so, SS.para_starts(text, units), ih, packer=make_packer(text, units, V, lam, mode))
    assert rg[0][0] == 0 and rg[-1][1] == len(units) and all(x[1] == y[0] for x, y in zip(rg, rg[1:]))
    assert all(j - i == 1 or sum(tok[i:j]) <= CAP for i, j in rg)
    return [{"main": (units[i]["main"][0], units[j - 1]["main"][1]), "copies": list(units[i]["copies"])} for i, j in rg]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)  # noqa: E731
    from common.models import load_embedder, make_encode, make_token_counter
    t0 = time.time()
    ds = load(a.dataset); count = make_token_counter(); docs = sorted(ds.docs)
    cache = pickle.loads((HERE / "out" / "wfk" / "cache" / f"{ds.name}_t{CAP}.pkl").read_bytes())
    assert cache["corpus_hash"] == C.corpus_hash(ds.docs)
    off, k = {}, 0
    for d in docs:
        off[d] = (k, k + len(cache["units"][d])); k += len(cache["units"][d])
    base = make_encode(load_embedder())
    memo = C.memo_encode(lambda t: I.embed(t, base, log=None)[0])
    starts = M.token_starts(ds, log=log); qs = {q.qid: q for q in ds.questions(None)}
    for mode in ("fill", "best"):
        for lam in LAMS:
            name = f"tw2{mode}_l{lam:g}"
            jobs = [(ds.docs[d], cache["srecs"][d], cache["units"][d], cache["V"][off[d][0]:off[d][1]].astype(np.float64), lam, mode) for d in docs]
            with ProcessPoolExecutor(a.workers) as ex:
                res = list(ex.map(chunk_doc, jobs, chunksize=4))
            rows = []
            for d, chs in zip(docs, res):
                text = ds.docs[d]
                if not chs:
                    continue
                C.check(text, [c["main"] for c in chs], [text[x:y] for x, y in [c["main"] for c in chs]], False, d)
                tx = [SS.chunk_text(text, c) for c in chs]
                for i, (c, t_, n) in enumerate(zip(chs, tx, count(tx))):
                    r = {"chunk_id": f"{d}#{i}", "doc_id": d, "i": i, "start": c["main"][0], "end": c["main"][1], "n_tokens": int(n), "text": t_}
                    if c["copies"]:
                        r["copies"] = [list(x) for x in c["copies"]]
                    rows.append(r)
            out, meta, _ = C.paths(ds.name, name, OUT / "chunks")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            meta.write_text(json.dumps({"dataset": ds.name, "chunker": f"tree_ward_c2_{mode}(tests)", "params": {"lam": lam, "theta": CAP, "mode": mode},
                                        "corpus_hash": C.corpus_hash(ds.docs), "chunks_version": C.VERSION, "name": name, "summary": C.summary(rows),
                                        "created": datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False, indent=1), encoding="utf-8")
            rec = {"name": name, "corpus_hash": C.corpus_hash(ds.docs), "target": 0, "chunker": f"tw2{mode}"}
            r2 = X.run_config(ds, rec, memo, starts, chunks_root=OUT / "chunks", index_root=OUT / "index", results_root=OUT / "results", log=log)
            sc = B.evaluate(ds, starts, qs, out, I.hits_path(ds.name, name, OUT / "results"))
            (OUT / "results" / ds.name / f"{name}.budget.jsonl").write_text("".join(json.dumps(x) + "\n" for x in sc))
            t = np.array([r["n_tokens"] for r in rows])
            rec_out = {"dataset": ds.name, "name": name, "mode": mode, "lam": lam, "mean": float(t.mean()), "chunks": len(t),
                       **{sp: {**B.mean_by(sc, None if sp == "all" else sp), **{kk: r2[sp][kk] for kk in M.KEYS}} for sp in ("all", "tune", "eval")}}
            with open(OUT / "summary.jsonl", "a") as f:
                f.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
            log(f"끝 {name}: 평균 {t.mean():.0f}, 개발 근거MRR {r2['tune']['ev_mrr10']:.4f}, 평가 근거MRR {r2['eval']['ev_mrr10']:.4f}, "
                f"평가 @2k {rec_out['eval']['evrec_2048']:.4f} ({time.time() - t0:.0f}s, memo {len(memo.store):,})")


if __name__ == "__main__":
    main()
