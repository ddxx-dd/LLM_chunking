"""계층 청크 시험(tests 전용, 2026-11-13): 청크 하나 = 부모(돌려주는 글) + 자식(찾는 단위).

이미 있는 벡터만 쓴다(GPU 불필요): 청크 벡터 data/index/<ds>/<name>.npy, 질문 벡터 _questions.npy,
문단 단위 벡터 experiments/chunking/out/wfk/cache/<ds>_t400.pkl(struct·tree_ward와 같은 단위).

층 A: 부모 = 기존 청크(struct 또는 우리), 자식 = 그 안의 문단 단위
층 B: 부모 = 같은 절(마지막 제목이 같은)의 연속 청크를 앞에서부터 ≤ PCAP 토큰으로 묶은 것, 자식 = 기존 청크
판:
  base  부모 벡터 하나로 검색(기존과 같음, 확인용)
  max   부모 점수 = max(부모 벡터, 자식 벡터들)   (MaxP, Dai & Callan SIGIR 2019)
  s2b   자식만 검색 → 자식이 속한 부모 전체를 돌려줌(중복 부모 제거, small-to-big)
  s2bc  s2b와 순위 같음, 돌려줄 때 찾은 자식을 먼저 놓고 부모의 나머지를 뒤에 이어 붙임
        (순위 지표는 s2b와 같고, 예산이 마지막 청크 중간에서 끊길 때만 다름)
채점: 근거 MRR·F1·문서 지표는 metrics.score_question, 예산은 budget.score와 같은 식(넣은 조각을 합친 뒤 근거 묶음 포함 판정).

  source env.sh && PYTHONPATH=src .venv311/bin/python -W ignore experiments/rag/hier_chunk.py --dataset docx_corpus
결과 experiments/rag/out/hier/summary.jsonl
"""
import argparse
import bisect
import json
import pickle
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(Path(__file__).resolve().parent))
import ctx_header as CH  # noqa: E402
from rag import budget as B, chunks as C, index as I, metrics as M  # noqa: E402
from rag.datasets import load  # noqa: E402

OUT = ROOT / "experiments/rag/out/hier"
PCAP = 800
KCHILD = 3000
KPAR = 300
TOPN = 100


def budget_score(q, top, starts):
    """budget.score와 같고, 근거 묶음 포함 판정만 넣은 조각을 합친 뒤에 함(자식 먼저 판에서 부모가 조각나도 공정하게)."""
    groups = [[q.evidence[i] for i in g] for g in q.groups]
    ev = M.merge(q.evidence); ev_tok = M.count(starts[q.doc_id], ev)
    out = {}
    got5 = [sp for d, spl in top[:5] if d == q.doc_id for sp in spl]
    out["evrec_top5"] = M.count(starts[q.doc_id], M.intersect(ev, M.merge(got5))) / ev_tok if got5 and ev_tok else 0.0
    for Bn in B.BUDGETS:
        used, got, full, doc = 0, [], False, False
        for d, sp in top:
            if used >= Bn:
                break
            st_ = starts[d]; put = []
            for s, e in sp:
                if used >= Bn:
                    break
                i0, i1 = bisect.bisect_left(st_, s), bisect.bisect_left(st_, e)
                n = i1 - i0
                if used + n > Bn:
                    e = st_[i0 + (Bn - used)] if i0 + (Bn - used) < len(st_) else e
                    n = Bn - used
                used += n; put.append((s, e))
            if d == q.doc_id:
                doc = True; got += put
                if any(M.contains(M.merge(put), g) for g in groups):
                    full = True
        out[f"evrec_{Bn}"] = M.count(starts[q.doc_id], M.intersect(ev, M.merge(got))) / ev_tok if got and ev_tok else 0.0
        out[f"evfull_{Bn}"] = float(full); out[f"doc_{Bn}"] = float(doc)
    return out


def minus(spans, cut):
    """spans에서 cut 구간들을 뺀 나머지(순서 유지)."""
    out = []
    for s, e in spans:
        pieces = [(s, e)]
        for a, b in cut:
            nxt = []
            for x, y in pieces:
                if b <= x or y <= a:
                    nxt.append((x, y))
                else:
                    if x < a:
                        nxt.append((x, a))
                    if b < y:
                        nxt.append((b, y))
            pieces = nxt
        out += pieces
    return out


def top_ip(V, Q, k):
    import faiss
    ix = faiss.IndexFlatIP(V.shape[1]); ix.add(np.ascontiguousarray(V, dtype=np.float32))
    S, Ix = ix.search(np.ascontiguousarray(Q, dtype=np.float32), min(k, V.shape[0]))
    return S, Ix


def rank(child_S, child_I, child_par, par_S=None, par_I=None):
    """질문마다 부모 순위 [(부모, 최고 자식 또는 None)] 상위 TOPN."""
    out = []
    for qi in range(child_S.shape[0]):
        best = {}
        for s, c in zip(child_S[qi], child_I[qi]):
            if c < 0:
                continue
            p = child_par[c]
            if p not in best or s > best[p][0]:
                best[p] = (float(s), int(c))
        if par_S is not None:
            for s, p in zip(par_S[qi], par_I[qi]):
                if p >= 0 and (p not in best or s > best[p][0]):
                    best[int(p)] = (float(s), None)
        out.append(sorted(best.items(), key=lambda x: (-x[1][0], x[0]))[:TOPN])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)  # noqa: E731
    ds = load(a.dataset); docs = sorted(ds.docs)
    starts = M.token_starts(ds, log=log)
    qs = sorted(ds.qs, key=lambda q: q.qid)
    qpos, QV = I.question_vectors(ds, None)
    Q = QV[[qpos[q.qid] for q in qs]]
    cache = pickle.loads((ROOT / "experiments/chunking/out/wfk/cache" / f"{ds.name}_t400.pkl").read_bytes())
    assert cache["corpus_hash"] == C.corpus_hash(ds.docs)
    units, uV = [], []
    k = 0
    for d in docs:
        for u in cache["units"][d]:
            units.append((d, u));
        n = len(cache["units"][d]); uV.append(cache["V"][k:k + n]); k += n
    uV = np.concatenate(uV).astype(np.float32); uV /= np.linalg.norm(uV, axis=1, keepdims=True)
    assert len(units) == uV.shape[0]
    hp = CH.heading_paths(ds)
    bud = json.loads((ROOT / "results/main/summary_budget.json").read_text())
    tw = next(r["name"] for r in bud if r["dataset"] == ds.name and r["name"].startswith("tw_"))
    OUT.mkdir(parents=True, exist_ok=True)
    for src in ("struct", tw):
        rows, V = I.load_vectors(ds, src)
        V = V.astype(np.float32)
        spans = [C.row_spans(r) for r in rows]
        # 층 A: 단위 → 청크
        by_doc = {}
        for i, r in enumerate(rows):
            by_doc.setdefault(r["doc_id"], []).append((r["start"], i))
        for d in by_doc:
            by_doc[d].sort()
        u_par, bad = np.zeros(len(units), dtype=np.int64), 0
        for j, (d, u) in enumerate(units):
            ss = by_doc[d]; t = bisect.bisect_right(ss, (u["main"][0], 10 ** 12)) - 1
            i = ss[t][1]; u_par[j] = i
            if not (rows[i]["start"] <= u["main"][0] and u["main"][1] <= rows[i]["end"]):
                bad += 1
        log(f"{src}: 청크 {len(rows):,}, 단위 {len(units):,}, 청크 밖으로 나간 단위 {bad}")
        u_spans = [[tuple(x) for x in u["copies"]] + [tuple(u["main"])] for _, u in units]
        # 층 B: 같은 절 연속 청크를 ≤ PCAP로 묶기
        par_of, parents, cur, cur_key, cur_tok = np.zeros(len(rows), dtype=np.int64), [], [], None, 0
        for i, r in enumerate(rows):
            hs = hp.get(r["doc_id"], ([], []))[0]
            key = (r["doc_id"], bisect.bisect_right(hs, r["start"]) - 1)
            if cur and (key != cur_key or cur_tok + r["n_tokens"] > PCAP):
                parents.append(cur); cur, cur_tok = [], 0
            cur.append(i); cur_key = key; cur_tok += r["n_tokens"]
            par_of[i] = len(parents)
        parents.append(cur)
        b_spans = [[x for i in p for x in spans[i][:-1]] + [(rows[p[0]]["start"], rows[p[-1]]["end"])] for p in parents]
        pt = [sum(rows[i]["n_tokens"] for i in p) for p in parents]
        log(f"{src}: 층 B 부모 {len(parents):,}개, 평균 {st.mean(pt):.0f}토큰(자식 청크 평균 {st.mean(r['n_tokens'] for r in rows):.0f})")
        # 층 B 부모 벡터 = 자식 청크 벡터 토큰 가중 평균(부모 글을 따로 임베딩하지 않음)
        bV = np.zeros((len(parents), V.shape[1]), dtype=np.float32)
        for pi, p in enumerate(parents):
            w = np.array([rows[i]["n_tokens"] for i in p], dtype=np.float32)
            bV[pi] = (V[p] * w[:, None]).sum(0)
        bV /= np.linalg.norm(bV, axis=1, keepdims=True)
        cS, cI = top_ip(V, Q, KCHILD)
        uS, uI = top_ip(uV, Q, KCHILD)
        pS, pI = top_ip(bV, Q, KPAR)
        variants = {
            "base": (rank(cS[:, :KPAR], cI[:, :KPAR], np.arange(len(rows))), lambda p: spans[p], None),
            "A_max": (rank(uS, uI, u_par, cS[:, :KPAR], cI[:, :KPAR]), lambda p: spans[p], None),
            "A_s2b": (rank(uS, uI, u_par), lambda p: spans[p], None),
            "A_s2bc": (rank(uS, uI, u_par), lambda p: spans[p], lambda c: u_spans[c]),
            "B_max": (rank(cS, cI, par_of, pS, pI), lambda p: b_spans[p], None),
            "B_s2b": (rank(cS, cI, par_of), lambda p: b_spans[p], None),
            "B_s2bc": (rank(cS, cI, par_of), lambda p: b_spans[p], lambda c: spans[c]),
        }
        for vname, (rk, pspan, cspan) in variants.items():
            docid = (lambda p: rows[p]["doc_id"]) if vname.startswith(("base", "A_")) else (lambda p: rows[parents[p][0]]["doc_id"])
            sc = []
            for q, lst in zip(qs, rk):
                top_eval = [(docid(p), pspan(p)) for p, _ in lst]
                if cspan is None:
                    top_bud = top_eval
                else:
                    top_bud = []
                    for p, (_, c) in lst:
                        ch = cspan(c) if c is not None else []
                        top_bud.append((docid(p), ch + minus(pspan(p), ch)))
                x = M.score_question(q, top_eval, starts)
                sc.append({"qid": q.qid, "split": q.split, **{kk: x[kk] for kk in M.KEYS}, **budget_score(q, top_bud, starts),
                           "tok5": sum(M.count(starts[d], M.merge(sp)) for d, sp in top_eval[:5])})
            rec = {"dataset": ds.name, "src": src, "variant": vname, "pcap": PCAP,
                   **{sp: {k2: st.mean(x[k2] for x in sc if sp == "all" or x["split"] == sp) for k2 in sc[0] if k2 not in ("qid", "split")}
                      for sp in ("all", "tune", "eval")}}
            with open(OUT / "summary.jsonl", "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log(f"끝 {src} {vname}: 평가 근거MRR {rec['eval']['ev_mrr10']:.4f}, @2k {rec['eval']['evrec_2048']:.4f}, 상위5 토큰 {rec['eval']['tok5']:.0f}")


if __name__ == "__main__":
    main()
