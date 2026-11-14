"""주제 부모 시험(tests 전용, 2026-11-13): 자식 = 기존 청크(찾는 단위), 부모 = 돌려주는 단위. 부모 만들기만 바꿔 비교.

부모 만들기(모두 같은 절 안에서만, 절 = 마지막 제목이 같은 연속 청크):
  sec800  같은 절 청크를 앞에서부터 ≤ 800토큰으로 묶기(hier_chunk 층 B와 같음, 주제 모름)
  ward    같은 절 청크 열을 Ward min Σ[SSE + λ]로 나눔(상한 없음). SSE는 문단 단위 벡터로 계산
          (청크마다 문단 토큰 합 M, 문단 벡터 토큰 가중 합 S → SSE(합친 구간) = ΣM − ‖ΣS‖²/ΣM, 문단 단위 Ward와 정확히 같음).
          λ = 데이터셋 λ*(본 실험 우리 청커와 같은 값). 경계는 청크 경계에서만.
  ward800 ward와 같고 부모 ≤ 800토큰
검색: s2b(자식으로 찾고 부모 전체), s2bc(찾은 자식 먼저 + 부모 나머지). 비교 대상 base(자식 그대로).

  source env.sh && PYTHONPATH=src .venv311/bin/python -W ignore tests/rag/hier_topic.py --dataset docx_corpus
결과 tests/rag/out/hier/topic.jsonl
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(HERE))
import ctx_header as CH  # noqa: E402
import hier_chunk as HC  # noqa: E402
from chunking import tree_ward as TW  # noqa: E402
from rag import chunks as C, index as I, metrics as M  # noqa: E402
from rag.datasets import load  # noqa: E402

PCAP = 800


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--mults", default="1", help="부모 λ = λ* × 배수(쉼표)")
    a = ap.parse_args()
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)  # noqa: E731
    ds = load(a.dataset); docs = sorted(ds.docs)
    starts = M.token_starts(ds, log=log)
    qs = sorted(ds.qs, key=lambda q: q.qid)
    qpos, QV = I.question_vectors(ds, None)
    Q = QV[[qpos[q.qid] for q in qs]]
    cache = pickle.loads((ROOT / "tests/chunking/out/wfk/cache" / f"{ds.name}_t400.pkl").read_bytes())
    assert cache["corpus_hash"] == C.corpus_hash(ds.docs)
    units, uV, k = [], [], 0
    for d in docs:
        n = len(cache["units"][d]); units += [(d, u) for u in cache["units"][d]]; uV.append(cache["V"][k:k + n]); k += n
    uV = np.concatenate(uV).astype(np.float64); uV /= np.linalg.norm(uV, axis=1, keepdims=True)
    hp = CH.heading_paths(ds)
    bud = json.loads((ROOT / "results/main/summary_budget.json").read_text())
    tw = next(r["name"] for r in bud if r["dataset"] == ds.name and r["name"].startswith("tw_"))
    lam = float(tw.split("_l")[1])
    out_f = HC.OUT / "topic.jsonl"; HC.OUT.mkdir(parents=True, exist_ok=True)
    for src in ("struct", tw):
        rows, V = I.load_vectors(ds, src)
        spans = [C.row_spans(r) for r in rows]
        by_doc = {}
        for i, r in enumerate(rows):
            by_doc.setdefault(r["doc_id"], []).append((r["start"], i))
        for d in by_doc:
            by_doc[d].sort()
        cM = np.zeros(len(rows)); cS = np.zeros((len(rows), uV.shape[1]))
        for j, (d, u) in enumerate(units):
            ss = by_doc[d]; i = ss[bisect.bisect_right(ss, (u["main"][0], 10 ** 12)) - 1][1]
            cM[i] += u["tok"]; cS[i] += u["tok"] * uV[j]
        cM = np.maximum(cM, 1e-9)
        # 절 묶음(연속, 같은 절)
        secs, cur, ck = [], [], None
        for i, r in enumerate(rows):
            hs = hp.get(r["doc_id"], ([], []))[0]
            key = (r["doc_id"], bisect.bisect_right(hs, r["start"]) - 1)
            if cur and key != ck:
                secs.append(cur); cur = []
            cur.append(i); ck = key
        secs.append(cur)
        schemes = {}
        # sec800
        par = []
        for s in secs:
            g, t = [], 0
            for i in s:
                if g and t + rows[i]["n_tokens"] > PCAP:
                    par.append(g); g, t = [], 0
                g.append(i); t += rows[i]["n_tokens"]
            par.append(g)
        schemes["sec800"] = par
        for nm, cap, mult in [(f"ward{c}_x{m}", cc, float(m)) for m in a.mults.split(",") for c, cc in (("", 10 ** 12), ("800", PCAP))]:
            par = []
            for s in secs:
                if len(s) == 1:
                    par.append(s); continue
                Vm = cS[s] / cM[s][:, None]                  # 평균 벡터(정규화 안 함): dp_ranges의 Σ m·V = 문단 가중 합
                tok_cap = [rows[i]["n_tokens"] for i in s]
                if cap < 10 ** 12:                           # 상한은 실제 청크 토큰으로: 질량은 문단 토큰이라 상한 판정만 따로
                    rg = TW.dp_ranges(list(cM[s]), Vm, cap * (sum(cM[s]) / max(sum(tok_cap), 1)), lam * mult, [False] * len(s))
                else:
                    rg = TW.dp_ranges(list(cM[s]), Vm, cap, lam * mult, [False] * len(s))
                par += [s[x:y] for x, y in rg]
            schemes[nm] = par
        if a.mults != "1":
            schemes.pop("sec800")
        for nm, par in schemes.items():
            par_of = np.zeros(len(rows), dtype=np.int64)
            for pi, p in enumerate(par):
                par_of[p] = pi
            assert sorted(i for p in par for i in p) == list(range(len(rows)))
            pspans = [[x for i in p for x in spans[i][:-1]] + [(rows[p[0]]["start"], rows[p[-1]]["end"])] for p in par]
            pt = [sum(rows[i]["n_tokens"] for i in p) for p in par]
            log(f"{src} {nm}: 부모 {len(par):,}개, 평균 {st.mean(pt):.0f}토큰, 최대 {max(pt)}, 자식 하나짜리 {sum(len(p) == 1 for p in par) / len(par):.0%}")
            cSs, cIs = HC.top_ip(V.astype(np.float32), Q, HC.KCHILD)
            rk = HC.rank(cSs, cIs, par_of)
            for mode in ("s2b", "s2bc"):
                sc = []
                for q, lst in zip(qs, rk):
                    top_eval = [(rows[par[p][0]]["doc_id"], pspans[p]) for p, _ in lst]
                    if mode == "s2b":
                        top_bud = top_eval
                    else:
                        top_bud = [(rows[par[p][0]]["doc_id"], spans[c] + HC.minus(pspans[p], spans[c])) for p, (_, c) in lst]
                    x = M.score_question(q, top_eval, starts)
                    sc.append({"qid": q.qid, "split": q.split, **{kk: x[kk] for kk in M.KEYS}, **HC.budget_score(q, top_bud, starts),
                               "tok5": sum(M.count(starts[d], M.merge(sp)) for d, sp in top_eval[:5])})
                rec = {"dataset": ds.name, "src": src, "parent": nm, "mode": mode, "lam": lam, "par_mean": st.mean(pt),
                       **{sp: {k2: st.mean(x[k2] for x in sc if sp == "all" or x["split"] == sp) for k2 in sc[0] if k2 not in ("qid", "split")}
                          for sp in ("all", "tune", "eval")}}
                with open(out_f, "a") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                log(f"끝 {src} {nm} {mode}: 평가 근거MRR {rec['eval']['ev_mrr10']:.4f}, @1k {rec['eval']['evrec_1024']:.4f}, "
                    f"@2k {rec['eval']['evrec_2048']:.4f}, 상위5 토큰 {rec['eval']['tok5']:.0f}")


if __name__ == "__main__":
    main()
