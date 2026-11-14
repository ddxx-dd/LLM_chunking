"""개수 고정 Ward 시험(tests 전용, 2026-11-12): struct(section_struct, max 400)와 단위·제목 트리·처리 순서·청크 개수를 똑같이 두고,
struct가 "앞에서부터 400까지 채우기(pack)"로 K개를 만드는 구간마다 **정확히 K개 · 각 ≤ 400 · SSE 합 최소** 경계를 동적 계획법으로 찾는다.
→ struct와 다른 점은 경계 위치 하나(λ 없음). 근거: 개수를 정한 최적 선형 분할(Utiyama & Isahara 2001, KCP Arlot 외 2019).

  source env.sh && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore tests/chunking/ward_fixedk.py --dataset docx_corpus
결과: tests/chunking/out/wfk/{cache,chunks,index,results}, summary.jsonl
"""
import argparse
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from chunking import section_struct as SS  # noqa: E402
from rag import budget as B, chunks as C, experiment as X, index as I, metrics as M  # noqa: E402
from rag.datasets import load  # noqa: E402
from preprocess import structure as PS  # noqa: E402

OUT = HERE / "out" / "wfk"
CAP = SS.MAX_TOKENS


def dp_fixed(tok, V, cap, K, so):
    """[0, n) 단위 → 정확히 K개 구간, 단위 둘 이상인 구간 ≤ cap, so 단위는 구간 맨 앞에만, SSE 합 최소 → [(i, j)]."""
    n = len(tok)
    if K == 1:
        return [(0, n)]
    m = np.asarray(tok, dtype=np.float64)
    Mc = np.concatenate([[0.0], np.cumsum(m)])
    Sc = np.vstack([np.zeros((1, V.shape[1])), np.cumsum(m[:, None] * V, axis=0)])
    SS_ = np.einsum("ij,ij->i", Sc, Sc)
    lo = np.zeros(n + 1, dtype=np.int64); lso = np.zeros(n + 1, dtype=np.int64)
    p, last = 0, 0
    for j in range(1, n + 1):
        if so[j - 1]:
            last = j - 1
        while Mc[j] - Mc[p] > cap and p < j - 1:
            p += 1
        lo[j], lso[j] = p, last
    best = np.full((K + 1, n + 1), np.inf); best[0, 0] = 0.0
    arg = np.zeros((K + 1, n + 1), dtype=np.int64)
    for k in range(1, K + 1):
        prev = best[k - 1]
        for j in range(k, n - (K - k) + 1):
            i = np.arange(max(lo[j], lso[j], k - 1), j)
            if i.size == 0:
                continue
            pv = prev[i]
            ok = np.isfinite(pv)
            if not ok.any():
                continue
            i, pv = i[ok], pv[ok]
            mass = Mc[j] - Mc[i]
            sse = mass - (SS_[j] + SS_[i] - 2 * (Sc[i] @ Sc[j])) / mass
            c = pv + sse
            t = int(np.argmin(c))
            best[k, j], arg[k, j] = c[t], i[t]
    assert np.isfinite(best[K, n]), "K개 분할 불가능"
    out, j = [], n
    for k in range(K, 0, -1):
        i = int(arg[k, j]); out.append((i, j)); j = i
    assert j == 0
    return out[::-1]


def place(a, b, tok, V, cap, so, pstart):
    """struct의 pack(a, b)와 같은 개수 K로, 경계만 SSE 최소 위치에."""
    K = len(SS.pack(a, b, tok, cap, so, pstart))
    return [(a + i, a + j) for i, j in dp_fixed(tok[a:b], V[a:b], cap, K, so[a:b])]


def solve(node, tok, V, cap, so, pstart, is_head, start=None):
    """section_struct.solve와 같은 흐름, pack 대신 place."""
    a = node["a"] if start is None else start
    b = node["b"]
    if b - a == 1 or sum(tok[a:b]) <= cap:
        return [(a, b)]
    if not node["kids"]:
        return place(a, b, tok, V, cap, so, pstart)
    first = node["kids"][0]["a"]
    head_only = first > a and all(is_head[i] for i in range(a, first))
    out = place(a, first, tok, V, cap, so, pstart) if first > a and not head_only else []
    for n_, k in enumerate(node["kids"]):
        out += solve(k, tok, V, cap, so, pstart, is_head, start=a if (n_ == 0 and head_only) else None)
    return out


def struct_ranges(text, units, srec):
    """비교용: section_struct와 같은 범위(개수 대조)."""
    tok = [u["tok"] for u in units]; so = [bool(u["copies"]) for u in units]
    is_head = [u["head"] and not u["glued_head"] for u in units]
    return SS.solve(SS.build_tree(text, srec, units), tok, CAP, so, SS.para_starts(text, units), is_head)


def chunk_doc(args):
    text, srec, units, V = args
    if not units:
        return [], []
    tok = [u["tok"] for u in units]; so = [bool(u["copies"]) for u in units]
    is_head = [u["head"] and not u["glued_head"] for u in units]
    root = SS.build_tree(text, srec, units)
    rg = solve(root, tok, V, CAP, so, SS.para_starts(text, units), is_head)
    assert rg[0][0] == 0 and rg[-1][1] == len(units) and all(x[1] == y[0] for x, y in zip(rg, rg[1:]))
    mk = lambda rr: [{"main": (units[i]["main"][0], units[j - 1]["main"][1]), "copies": list(units[i]["copies"])} for i, j in rr]  # noqa: E731
    return mk(rg), mk(struct_ranges(text, units, srec))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--cap", type=int, default=400, help="상한(struct max_tokens와 같게)")
    a = ap.parse_args()
    global CAP
    CAP = a.cap
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)  # noqa: E731
    from common.models import load_embedder, make_encode, make_token_counter
    t0 = time.time()
    ds = load(a.dataset); count = make_token_counter(); docs = sorted(ds.docs)
    cp = OUT / "cache" / f"{ds.name}_t{CAP}.pkl"
    ws = HERE / "out" / "ws" / "cache" / f"{ds.name}_t{CAP}.pkl"          # 구조 Ward 캐시(같은 단위 코드, 2026-11-12 확인)
    base = make_encode(load_embedder())
    if not cp.exists() and ws.exists():
        old = pickle.loads(ws.read_bytes())
        assert old["corpus_hash"] == C.corpus_hash(ds.docs) and old["theta"] == CAP
        off, k = {}, 0
        for d, (_, us) in old["docs"].items():
            off[d] = (k, k + len(us)); k += len(us)
        V = np.concatenate([old["V"][off[d][0]:off[d][1]] for d in docs]).astype(np.float32)
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        cache = {"units": {d: old["docs"][d][1] for d in docs}, "srecs": {d: old["docs"][d][0] for d in docs}, "V": V, "corpus_hash": old["corpus_hash"]}
        del old
        log(f"구조 Ward 캐시 재사용 {ws.name}")
    elif cp.exists():
        cache = pickle.loads(cp.read_bytes())
        assert cache["corpus_hash"] == C.corpus_hash(ds.docs)
    else:
        units, srecs = {}, {}
        for d in docs:
            text = ds.docs[d]; srec = PS.for_text(text)
            srecs[d] = srec; units[d] = SS.struct_units(text, srec, count, ds.lang, CAP) if text.strip() else []
        allt = [u["text"] for d in docs for u in units[d]]
        log(f"단위 {len(allt):,}개 → 임베딩")
        V = np.asarray(I.embed(allt, base, log=None)[0], dtype=np.float32)
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        cache = {"units": units, "srecs": srecs, "V": V, "corpus_hash": C.corpus_hash(ds.docs)}
        cp.parent.mkdir(parents=True, exist_ok=True); cp.write_bytes(pickle.dumps(cache))
    log(f"준비 {time.time() - t0:.0f}s")
    k, jobs = 0, []
    for d in docs:
        n = len(cache["units"][d]); jobs.append((ds.docs[d], cache["srecs"][d], cache["units"][d], cache["V"][k:k + n].astype(np.float64))); k += n
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(chunk_doc, jobs, chunksize=4))
    plain = lambda t: I.embed(t, base, log=None)[0]  # noqa: E731
    starts = M.token_starts(ds, log=log); qs = {q.qid: q for q in ds.questions(None)}
    assert sum(len(r[0]) for r in res) == sum(len(r[1]) for r in res), "struct와 청크 수가 다름"
    for which, name in ((0, f"wardfixedk_m{CAP}"), (1, f"struct_m{CAP}")):
        rows = []
        for d, r in zip(docs, res):
            chs = r[which]; text = ds.docs[d]
            if not chs:
                continue
            C.check(text, [c["main"] for c in chs], [text[x:y] for x, y in [c["main"] for c in chs]], False, d)
            texts = [SS.chunk_text(text, c) for c in chs]
            for i, (c, tx, t) in enumerate(zip(chs, texts, count(texts))):
                row = {"chunk_id": f"{d}#{i}", "doc_id": d, "i": i, "start": c["main"][0], "end": c["main"][1], "n_tokens": int(t), "text": tx}
                if c["copies"]:
                    row["copies"] = [list(x) for x in c["copies"]]
                rows.append(row)
        log(f"{name}: 청크 {len(rows):,} {time.time() - t0:.0f}s")
        out, meta, _ = C.paths(ds.name, name, OUT / "chunks")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        meta.write_text(json.dumps({"dataset": ds.name, "chunker": name.split("_m")[0] + "(tests)", "params": {"max_tokens": CAP}, "corpus_hash": C.corpus_hash(ds.docs),
                                    "chunks_version": C.VERSION, "name": name, "summary": C.summary(rows),
                                    "created": datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False, indent=1), encoding="utf-8")
        rec = {"name": name, "corpus_hash": C.corpus_hash(ds.docs), "target": 0, "chunker": name.split("_m")[0]}
        r2 = X.run_config(ds, rec, plain, starts, chunks_root=OUT / "chunks", index_root=OUT / "index", results_root=OUT / "results", log=log)
        sc = B.evaluate(ds, starts, qs, out, I.hits_path(ds.name, name, OUT / "results"))
        (OUT / "results" / ds.name / f"{name}.budget.jsonl").write_text("".join(json.dumps(x) + "\n" for x in sc))
        t = np.array([r["n_tokens"] for r in rows])
        rec_out = {"dataset": ds.name, "name": name, "cap": CAP, "mean": float(t.mean()), "chunks": len(t),
                   **{sp: {**B.mean_by(sc, None if sp == "all" else sp), **{kk: r2[sp][kk] for kk in M.KEYS}} for sp in ("all", "tune", "eval")},
                   "seconds": round(time.time() - t0)}
        with open(OUT / "summary.jsonl", "a") as f:
            f.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
        log(f"끝 {ds.name} {name}: 근거MRR {r2['all']['ev_mrr10']:.3f}, @2k {rec_out['all']['evrec_2048']:.3f}, 평균 {t.mean():.0f}")


if __name__ == "__main__":
    main()
