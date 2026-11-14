"""아이디어 1 시험(tests 전용, 2026-11-13): 실제 검색 벡터로 경계 정하기(대표성 동적 계획법).

struct(section_struct) 뼈대 그대로. struct가 크기로 채우는 구간(하위 절 없는 큰 절, 큰 절 머리)마다
  min Σ_청크 [ Σ_{u∈청크} m_u (1 − cos(v_u, e(청크))) + λ ],  청크 ≤ 400토큰(단위 하나는 예외), 복사 단위(표 조각)는 청크 맨 앞
  v_u = 문단 단위 bge-m3 벡터, e(청크) = 청크 글을 실제로 bge-m3에 넣은 벡터(검색에 쓰는 벡터 그대로), m_u = 단위 토큰 수.
Ward(tree_ward)는 e 자리에 문단 벡터 평균을 쓴다 → 여기서는 실제 검색 벡터가 자기 문단을 얼마나 고르게 대표하는지를 직접 최적화.
후보 구간을 전부 실제로 임베딩(같은 글은 한 번). λ 격자마다 청킹 → 검색·채점.
  docx·vectara: 본 실험과 같은 코퍼스 전체 검색(results/main와 같은 채점). qasper: 정답 논문 안 순위(tests/rag/qasper_indoc.py와 같은 채점).
λ 고르기: 개발 질문, 본 실험 규칙(struct보다 0.02 넘게 낮은 지표 있으면 제외 → 안 지는 지표 최다 → 근거 MRR).

  source env.sh && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore tests/chunking/repr_dp.py --dataset docx_corpus
결과 tests/chunking/out/repr/summary.jsonl
"""
import argparse
import json
import pickle
import statistics as st
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chunking import section_struct as SS  # noqa: E402
from preprocess import structure as S  # noqa: E402
from rag import budget as B, chunks as C, experiment as X, index as I, metrics as M  # noqa: E402
from rag.datasets import load  # noqa: E402

OUT = HERE / "out" / "repr"
CAP = 400
LAMS = [10.0, 17.7828, 31.6228, 56.2341, 100.0, 177.828]
K13 = ["evrec_top5", "evrec_1024", "evrec_2048", "evrec_4096", "evfull_1024", "evfull_2048", "evfull_4096", "doc_1024", "doc_2048",
       "ev_mrr10", "doc_mrr10", "doc_hit5", "ev_f1_5"]
KQ = ["evrec_top5", "evrec_1024", "evrec_2048", "evrec_4096", "evfull_1024", "evfull_2048", "evfull_4096", "ev_mrr10", "ev_f1_5"]


def span_ok(tok, so, i, j):
    return (j - i == 1 or sum(tok[i:j]) <= CAP) and not any(so[i + 1:j])


def dp(costs, a, b, tok, so, lam):
    best = {a: 0.0}; arg = {}
    for j in range(a + 1, b + 1):
        bj, ai = np.inf, None
        for i in range(j - 1, a - 1, -1):
            if not span_ok(tok, so, i, j):
                if j - i > 1:
                    break
                continue
            c = best[i] + costs[(i, j)] + lam
            if c < bj:
                bj, ai = c, i
        best[j], arg[j] = bj, ai
    out, j = [], b
    while j > a:
        out.append((arg[j], j)); j = arg[j]
    return out[::-1]


def corpus_metrics(ds, starts, qs, chunks_path, hits_path, scores_path):
    bud = B.evaluate(ds, starts, qs, chunks_path, hits_path)
    rk = {x["qid"]: x for x in map(json.loads, open(scores_path))}
    out = {}
    for sp in ("tune", "eval"):
        b = [x for x in bud if x["split"] == sp]
        out[sp] = {k: st.mean(x[k] for x in b) for k in b[0] if k not in ("qid", "split")}
        r = [rk[x["qid"]] for x in b]
        out[sp].update({k: st.mean(x[k] for x in r) for k in ("ev_mrr10", "doc_mrr10", "doc_hit5", "ev_f1_5")})
    return out


def indoc_metrics(ds, starts, qs, rows, V):
    qpos, QV = I.question_vectors(ds, None)
    by_doc = {}
    for i, r in enumerate(rows):
        by_doc.setdefault(r["doc_id"], []).append(i)
    res = {"tune": [], "eval": []}
    for q in qs:
        ids = np.array(by_doc[q.doc_id])
        s = V[ids].astype(np.float32) @ QV[qpos[q.qid]].astype(np.float32)
        top = [(rows[i]["doc_id"], C.row_spans(rows[i])) for i in ids[np.lexsort((ids, -s))]]
        x = M.score_question(q, top, starts)
        res[q.split].append({"ev_mrr10": x["ev_mrr10"], "ev_f1_5": x["ev_f1_5"], **B.score(q, top, starts)})
    return {sp: {k: st.mean(x[k] for x in v) for k in v[0]} for sp, v in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)  # noqa: E731
    from common.models import load_embedder, make_encode, make_token_counter
    t0 = time.time()
    ds = load(a.dataset); docs = sorted(ds.docs); count = make_token_counter()
    base = make_encode(load_embedder())
    enc = lambda t: I.embed(t, base, log=None)[0]  # noqa: E731
    cp = HERE / "out" / "wfk" / "cache" / f"{ds.name}_t{CAP}.pkl"
    if cp.exists():
        cache = pickle.loads(cp.read_bytes()); assert cache["corpus_hash"] == C.corpus_hash(ds.docs)
    else:
        units, srecs = {}, {}
        for d in docs:
            srecs[d] = S.for_text(ds.docs[d]); units[d] = SS.struct_units(ds.docs[d], srecs[d], count, ds.lang, CAP)
        allt = [u["text"] for d in docs for u in units[d]]
        cache = {"units": units, "srecs": srecs, "V": np.asarray(enc(allt), dtype=np.float32), "corpus_hash": C.corpus_hash(ds.docs)}
        cp.write_bytes(pickle.dumps(cache)); log(f"단위 캐시 만듦 {len(allt):,}")
    off, k = {}, 0
    for d in docs:
        off[d] = k; k += len(cache["units"][d])
    Vall = cache["V"].astype(np.float32); Vall /= np.linalg.norm(Vall, axis=1, keepdims=True)
    # 1) 구간 모으기
    regions, cand = {}, []
    for d in docs:
        text, units, srec = ds.docs[d], cache["units"][d], cache["srecs"][d]
        if not units:
            continue
        tok = [u["tok"] for u in units]; so = [bool(u["copies"]) for u in units]
        ih = [u["head"] and not u["glued_head"] for u in units]
        rec = []
        SS.solve(SS.build_tree(text, srec, units), tok, CAP, so, SS.para_starts(text, units), ih,
                 packer=lambda x, y, rec=rec, tok=tok, so=so, ps=SS.para_starts(text, units): (rec.append((x, y)), SS.pack(x, y, tok, CAP, so, ps))[1])
        regions[d] = rec
        for x, y in rec:
            for j in range(x + 1, y + 1):
                for i in range(j - 1, x - 1, -1):
                    if not span_ok(tok, so, i, j):
                        if j - i > 1:
                            break
                        continue
                    cand.append((d, i, j))
    log(f"{ds.name}: 크기로 나눌 구간 {sum(map(len, regions.values())):,}개, 후보 청크 {len(cand):,}개")
    # 2) 후보 임베딩 → 비용(저장해 두고 다시 쓰기)
    costs = {d: {} for d in regions}
    BS = 20000
    cpath = OUT / "cache" / f"{ds.name}_costs.pkl"
    if cpath.exists():
        costs = pickle.loads(cpath.read_bytes()); cand = []; log("비용 캐시 사용")
    for s0 in range(0, len(cand), BS):
        part = cand[s0:s0 + BS]
        texts = []
        for d, i, j in part:
            u = cache["units"][d]
            texts.append(SS.chunk_text(ds.docs[d], {"main": (u[i]["main"][0], u[j - 1]["main"][1]), "copies": list(u[i]["copies"])}))
        E = np.asarray(enc(texts), dtype=np.float32); E /= np.linalg.norm(E, axis=1, keepdims=True)
        for (d, i, j), e in zip(part, E):
            u = cache["units"][d]
            m = np.array([x["tok"] for x in u[i:j]], dtype=np.float32)
            cs = Vall[off[d] + i: off[d] + j] @ e
            costs[d][(i, j)] = float((m * (1 - cs)).sum())
        log(f"  임베딩 {min(s0 + BS, len(cand)):,}/{len(cand):,} ({time.time() - t0:.0f}s)")
    if cand:
        cpath.parent.mkdir(parents=True, exist_ok=True); cpath.write_bytes(pickle.dumps(costs))
    # 3) λ마다 청킹 → 채점
    starts = M.token_starts(ds, log=log); qs = {q.qid: q for q in ds.questions(None)}
    OUT.mkdir(parents=True, exist_ok=True)
    for lam in LAMS:
        name = f"repr_l{lam:g}"
        rows = []
        for d in docs:
            text, units, srec = ds.docs[d], cache["units"][d], cache["srecs"][d]
            if not units:
                continue
            tok = [u["tok"] for u in units]; so = [bool(u["copies"]) for u in units]
            ih = [u["head"] and not u["glued_head"] for u in units]
            rg = SS.solve(SS.build_tree(text, srec, units), tok, CAP, so, SS.para_starts(text, units), ih,
                          packer=lambda x, y, d=d, tok=tok, so=so: dp(costs[d], x, y, tok, so, lam))
            assert rg[0][0] == 0 and rg[-1][1] == len(units) and all(p[1] == q[0] for p, q in zip(rg, rg[1:]))
            chs = [{"main": (units[i]["main"][0], units[j - 1]["main"][1]), "copies": list(units[i]["copies"])} for i, j in rg]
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
        meta.write_text(json.dumps({"dataset": ds.name, "chunker": "repr_dp(tests)", "params": {"lam": lam, "theta": CAP}, "corpus_hash": C.corpus_hash(ds.docs),
                                    "chunks_version": C.VERSION, "name": name, "summary": C.summary(rows),
                                    "created": datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False, indent=1), encoding="utf-8")
        rec = {"name": name, "corpus_hash": C.corpus_hash(ds.docs), "target": 0, "chunker": "repr"}
        X.run_config(ds, rec, enc, starts, chunks_root=OUT / "chunks", index_root=OUT / "index", results_root=OUT / "results", log=lambda s: None)
        if ds.name == "qasper":
            rws, V = I.load_vectors(ds, name, OUT / "chunks", OUT / "index")
            met = indoc_metrics(ds, starts, list(qs.values()), rws, V)
        else:
            met = corpus_metrics(ds, starts, qs, out, I.hits_path(ds.name, name, OUT / "results"), OUT / "results" / ds.name / f"{name}.all.scores.jsonl")
        t = [r["n_tokens"] for r in rows]
        line = {"dataset": ds.name, "name": name, "lam": lam, "mean": st.mean(t), "chunks": len(t), **met}
        with open(OUT / "summary.jsonl", "a") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
        log(f"끝 {name}: 평균 {st.mean(t):.0f}, 개발 근거MRR {met['tune']['ev_mrr10']:.4f}, 평가 근거MRR {met['eval']['ev_mrr10']:.4f}, "
            f"평가 @2k {met['eval']['evrec_2048']:.4f}, 평가 상위5 {met['eval']['evrec_top5']:.4f} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
