"""개수 고정 Ward, 문장 단위 경계(tests 전용, 2026-11-12).

struct(section_struct, max 400)와 단위·제목 트리·처리 순서·청크 개수 K를 똑같이 두고, struct가 크기로 K개를 만드는 구역(pack)에서만
경계 후보를 **문단 → 문장**으로 늘린 뒤 "정확히 K개 · 각 ≤ 400 · SSE 합 최소"를 동적 계획법으로 찾는다(ward_fixedk.dp_fixed).
표·복사 단위는 쪼개지 않는다. 문장 토큰 합이 상한 때문에 K개로 안 나뉘는 드문 구역은 문단 단위로 되돌린다.
문단 단위판(ward_fixedk)에서 경계 후보가 1~2곳뿐인 구역이 64~68%라 코사인이 골짜기를 못 고르던 문제를 푸는 시험.

  source env.sh && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore tests/chunking/ward_fixedk_sent.py --dataset docx_corpus
입력: tests/chunking/out/wfk/cache/<ds>_t400.pkl(문단 단위·임베딩) / 결과: tests/chunking/out/wfks/, summary.jsonl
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
sys.path.insert(0, str(HERE.parents[1] / "src")); sys.path.insert(0, str(HERE))
import ward_fixedk as F  # noqa: E402
from chunking import section_struct as SS  # noqa: E402
from chunking.sentences import lines  # noqa: E402
from preprocess.sentences import split  # noqa: E402
from rag import budget as B, chunks as C, experiment as X, index as I, metrics as M  # noqa: E402
from rag.datasets import load  # noqa: E402

OUT = HERE / "out" / "wfks"
CAP = 400
_COUNT = None


def _count(texts):
    global _COUNT
    if _COUNT is None:
        from common.models import make_token_counter
        _COUNT = make_token_counter()
    return _COUNT(texts)


def regions_of(node, tok, so, ps, ih, out, start=None):
    """struct가 pack으로 나누는 구역 [(a, b, K)] (section_struct.solve와 같은 흐름)."""
    a = node["a"] if start is None else start
    b = node["b"]
    if b - a == 1 or sum(tok[a:b]) <= CAP:
        return
    if not node["kids"]:
        out.append((a, b, len(SS.pack(a, b, tok, CAP, so, ps)))); return
    first = node["kids"][0]["a"]
    ho = first > a and all(ih[i] for i in range(a, first))
    if first > a and not ho:
        out.append((a, first, len(SS.pack(a, first, tok, CAP, so, ps))))
    for n_, k in enumerate(node["kids"]):
        regions_of(k, tok, so, ps, ih, out, start=a if (n_ == 0 and ho) else None)


def atoms_of(text, u, lang):
    """문단 단위 하나 → 문장 조각 [(시작, 끝)]. 표·복사 단위는 그대로."""
    s0, e0 = u["main"]
    if u["copies"] or u.get("table"):
        return [(s0, e0)]
    seg = text[s0:e0]
    pieces = [s for ln in lines(seg) for s in split(ln, lang)]
    if len(pieces) <= 1:
        return [(s0, e0)]
    try:
        return SS.spans_of(seg, pieces, s0)
    except (ValueError, IndexError):
        return [(s0, e0)]


def prep(args):
    """1단계(CPU): 문서 → 구역과 구역 안 문장 조각(위치·토큰)."""
    d, text, srec, units, lang = args
    if not units:
        return d, [], []
    tok = [u["tok"] for u in units]; so = [bool(u["copies"]) for u in units]
    ih = [u["head"] and not u["glued_head"] for u in units]
    regs = []
    regions_of(SS.build_tree(text, srec, units), tok, so, SS.para_starts(text, units), ih, regs)
    out = []
    for a, b, K in regs:
        at, owner = [], []
        for ui in range(a, b):
            for sp in atoms_of(text, units[ui], lang):
                at.append(sp); owner.append(ui)
        at_tok = _count([text[x:y] for x, y in at])
        at_so = [owner[k] != (owner[k - 1] if k else -1) and so[owner[k]] for k in range(len(at))]
        out.append({"a": a, "b": b, "K": K, "atoms": at, "owner": owner, "tok": at_tok, "so": at_so})
    return d, regs, out


def chunk(args):
    """3단계(CPU): 구역마다 문장 단위 개수 고정 동적 계획법 → 청크 [{main, copies}]."""
    text, srec, units, regs, V_units, V_atoms = args
    if not units:
        return [], 0, 0
    tok = [u["tok"] for u in units]; so = [bool(u["copies"]) for u in units]
    ih = [u["head"] and not u["glued_head"] for u in units]
    srg = SS.solve(SS.build_tree(text, srec, units), tok, CAP, so, SS.para_starts(text, units), ih)
    by_a = {r["a"]: (r, V) for r, V in zip(regs, V_atoms)}
    chs, fallback, k = [], 0, 0
    while k < len(srg):
        i, j = srg[k]
        reg = None
        for a_, (r, V) in by_a.items():
            if a_ == i and r["b"] >= j:
                reg = (r, V)
        if reg is None:                                         # 구조가 정한 청크(절 통째 등) → struct와 같음
            chs.append({"main": (units[i]["main"][0], units[j - 1]["main"][1]), "copies": list(units[i]["copies"])}); k += 1
            continue
        r, V = reg
        n_chunks = r["K"]
        try:
            rg = F.dp_fixed(r["tok"], V, CAP, n_chunks, r["so"])
            for x, y in rg:
                ou = r["owner"][x]
                cop = list(units[ou]["copies"]) if (x == 0 or r["owner"][x - 1] != ou) else []
                chs.append({"main": (r["atoms"][x][0], r["atoms"][y - 1][1]), "copies": cop})
        except AssertionError:                                  # 문장 토큰 합 때문에 K개 불가 → 문단 단위
            fallback += 1
            for x, y in F.dp_fixed(tok[r["a"]:r["b"]], V_units[r["a"]:r["b"]], CAP, n_chunks, so[r["a"]:r["b"]]):
                chs.append({"main": (units[r["a"] + x]["main"][0], units[r["a"] + y - 1]["main"][1]), "copies": list(units[r["a"] + x]["copies"])})
        k += n_chunks
    return chs, fallback, len(srg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)  # noqa: E731
    from common.models import load_embedder, make_encode, make_token_counter
    t0 = time.time()
    ds = load(a.dataset); docs = sorted(ds.docs); count = make_token_counter()
    cache = pickle.loads((HERE / "out" / "wfk" / "cache" / f"{ds.name}_t{CAP}.pkl").read_bytes())
    assert cache["corpus_hash"] == C.corpus_hash(ds.docs)
    off, k = {}, 0
    for d in docs:
        off[d] = (k, k + len(cache["units"][d])); k += len(cache["units"][d])
    with ProcessPoolExecutor(a.workers) as ex:
        P = {d: (regs, rs) for d, regs, rs in ex.map(prep, [(d, ds.docs[d], cache["srecs"][d], cache["units"][d], ds.lang) for d in docs], chunksize=4)}
    texts = [ds.docs[d][x:y] for d in docs for r in P[d][1] for x, y in r["atoms"]]
    log(f"구역 {sum(len(P[d][1]) for d in docs):,}개, 문장 조각 {len(texts):,}개 → 임베딩 ({time.time() - t0:.0f}s)")
    base = make_encode(load_embedder())
    VA = np.asarray(I.embed(texts, base, log=None)[0], dtype=np.float64)
    VA /= np.linalg.norm(VA, axis=1, keepdims=True)
    log(f"임베딩 끝 ({time.time() - t0:.0f}s)")
    jobs, p = [], 0
    for d in docs:
        Vs = []
        for r in P[d][1]:
            n = len(r["atoms"]); Vs.append(VA[p:p + n]); p += n
        jobs.append((ds.docs[d], cache["srecs"][d], cache["units"][d], P[d][1], cache["V"][off[d][0]:off[d][1]].astype(np.float64), Vs))
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(chunk, jobs, chunksize=4))
    nf = sum(r[1] for r in res); n_struct = sum(r[2] for r in res)
    rows = []
    for d, (chs, _, _) in zip(docs, res):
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
    log(f"청킹 끝: 청크 {len(rows):,} (struct {n_struct:,}), 문단 단위로 되돌린 구역 {nf}, {time.time() - t0:.0f}s")
    assert len(rows) == n_struct
    name = f"wardfixedk_sent_m{CAP}"
    out, meta, _ = C.paths(ds.name, name, OUT / "chunks")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    meta.write_text(json.dumps({"dataset": ds.name, "chunker": "ward_fixedk_sent(tests)", "params": {"max_tokens": CAP}, "corpus_hash": C.corpus_hash(ds.docs),
                                "chunks_version": C.VERSION, "name": name, "summary": C.summary(rows),
                                "created": datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False, indent=1), encoding="utf-8")
    plain = lambda t: I.embed(t, base, log=None)[0]  # noqa: E731
    starts = M.token_starts(ds, log=log); qs = {q.qid: q for q in ds.questions(None)}
    rec = {"name": name, "corpus_hash": C.corpus_hash(ds.docs), "target": 0, "chunker": "ward_fixedk_sent"}
    r2 = X.run_config(ds, rec, plain, starts, chunks_root=OUT / "chunks", index_root=OUT / "index", results_root=OUT / "results", log=log)
    sc = B.evaluate(ds, starts, qs, out, I.hits_path(ds.name, name, OUT / "results"))
    (OUT / "results" / ds.name / f"{name}.budget.jsonl").write_text("".join(json.dumps(x) + "\n" for x in sc))
    t = np.array([r["n_tokens"] for r in rows])
    rec_out = {"dataset": ds.name, "name": name, "mean": float(t.mean()), "chunks": len(t), "fallback": nf,
               **{sp: {**B.mean_by(sc, None if sp == "all" else sp), **{kk: r2[sp][kk] for kk in M.KEYS}} for sp in ("all", "tune", "eval")},
               "seconds": round(time.time() - t0)}
    with open(OUT / "summary.jsonl", "a") as f:
        f.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
    log(f"끝 {ds.name}: 근거MRR {r2['all']['ev_mrr10']:.3f}, @2k {rec_out['all']['evrec_2048']:.3f}, 평균 {t.mean():.0f}")


if __name__ == "__main__":
    main()
