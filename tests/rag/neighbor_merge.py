"""검색 후 이웃 병합 시험(tests 전용, 2026-11-13).

검색 순위 상위 W개 안에서, 같은 절(마지막 제목이 같은)의 연속 청크가 함께 올라오면 원문 순서대로 이어 붙여 한 결과로 합친다.
합친 결과의 순위 = 그중 가장 높은 청크의 순위. W개 밖 청크는 원래 순서대로 뒤에(이미 들어간 청크는 건너뜀). 예산을 더 쓰지 않음.
gap=1: 같은 절에서 청크 하나만 건너뛴 두 결과는 사이 청크를 채워 합침(그만큼 예산을 더 씀).
struct와 우리 청커에 같은 규칙. docx·vectara = 본 실험 검색 결과(코퍼스 전체), qasper = 정답 논문 안 순위.

  source env.sh && PYTHONPATH=src .venv311/bin/python -W ignore tests/rag/neighbor_merge.py --dataset docx_corpus
결과 tests/rag/out/merge/summary.jsonl
"""
import argparse
import bisect
import json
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
from rag import chunks as C, index as I, metrics as M  # noqa: E402
from rag.datasets import load  # noqa: E402

OUT = HERE / "out" / "merge"


def merge_list(order, key, W, gap):
    """order: 청크 번호 순위. → [청크 번호 묶음(원문 순서)] 순위."""
    groups, where = [], {}                       # where: 청크 → 묶음 번호
    for i in order[:W]:
        if i in where:
            continue
        hit = None
        for d in ([1, -1] + ([2, -2] if gap else [])):
            j = i + d
            if j in where and key.get(j) == key[i] and (abs(d) == 1 or key.get(i + d // 2) == key[i]):
                hit = where[j]; break
        if hit is None:
            where[i] = len(groups); groups.append({i})
            continue
        g = groups[hit]; g.add(i)
        if gap:
            lo, hi = min(g), max(g)
            for k in range(lo, hi + 1):
                if k not in g and key.get(k) == key[i]:
                    g.add(k)
        for k in list(g):
            if k in where and where[k] != hit:   # 두 묶음이 이어지면 앞 묶음으로 합침
                other = where[k]; groups[hit] |= groups[other]
                for m in groups[other]:
                    where[m] = hit
                groups[other] = set()
            where[k] = hit
        # 합친 뒤 새로 이웃이 된 묶음도 합침
        changed = True
        while changed:
            changed = False
            g = groups[hit]
            for k in (min(g) - 1, max(g) + 1):
                if k in where and where[k] != hit and key.get(k) == key[i]:
                    other = where[k]; groups[hit] |= groups[other]
                    for m in groups[other]:
                        where[m] = hit
                    groups[other] = set(); changed = True
    out = [sorted(g) for g in groups if g]
    used = {i for g in out for i in g}
    return out + [[i] for i in order[W:] if i not in used]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)  # noqa: E731
    ds = load(a.dataset)
    qs = sorted(ds.qs, key=lambda q: q.qid)
    starts = M.token_starts(ds, log=log)
    hp = CH.heading_paths(ds)
    if ds.name == "qasper":
        tw = "tw_l" + json.loads((ROOT / "tests/rag/out/qasper_indoc.json").read_text())["_tune"]["best"]
    else:
        bud = json.loads((ROOT / "results/main/summary_budget.json").read_text())
        tw = next(r["name"] for r in bud if r["dataset"] == ds.name and r["name"].startswith("tw_"))
    OUT.mkdir(parents=True, exist_ok=True)
    for src in ("struct", tw):
        rows, V = I.load_vectors(ds, src)
        pos = {r["chunk_id"]: i for i, r in enumerate(rows)}
        key = {}
        for i, r in enumerate(rows):
            hs = hp.get(r["doc_id"], ([], []))[0]
            key[i] = (r["doc_id"], bisect.bisect_right(hs, r["start"]) - 1)
        assert all(rows[i]["doc_id"] != rows[i + 1]["doc_id"] or rows[i]["start"] < rows[i + 1]["start"] for i in range(len(rows) - 1))
        spans = [C.row_spans(r) for r in rows]
        if ds.name == "qasper":
            qpos, QV = I.question_vectors(ds, None)
            by_doc = {}
            for i, r in enumerate(rows):
                by_doc.setdefault(r["doc_id"], []).append(i)
            orders = {}
            for q in qs:
                ids = np.array(by_doc[q.doc_id])
                s = V[ids].astype(np.float32) @ QV[qpos[q.qid]].astype(np.float32)
                orders[q.qid] = [int(x) for x in ids[np.lexsort((ids, -s))]]
        else:
            hits = {x["qid"]: x["hits"] for x in map(json.loads, open(ROOT / "results/main" / ds.name / f"{src}.hits.jsonl"))}
            orders = {q.qid: [pos[c] for c, _ in hits[q.qid]] for q in qs}
        for W, gap in [(0, False), (10, False), (20, False), (10, True), (20, True)]:
            sc, nmerged = [], []
            for q in qs:
                gl = merge_list(orders[q.qid], key, W, gap) if W else [[i] for i in orders[q.qid]]
                nmerged.append(sum(len(g) > 1 for g in gl[:10]))
                top = [(rows[g[0]]["doc_id"], [x for i in g for x in spans[i][:-1]] + [(rows[g[0]]["start"], rows[g[-1]]["end"])]) for g in gl]
                x = M.score_question(q, top, starts)
                sc.append({"split": q.split, **{k: x[k] for k in M.KEYS}, **HC.budget_score(q, top, starts),
                           "tok5": sum(M.count(starts[d], M.merge(sp)) for d, sp in top[:5])})
            name = "base" if not W else f"W{W}" + ("_gap" if gap else "")
            rec = {"dataset": ds.name, "src": src, "variant": name, "merged_in_top10": float(np.mean(nmerged)),
                   **{sp: {k: st.mean(x[k] for x in sc if sp == "all" or x["split"] == sp) for k in sc[0] if k != "split"} for sp in ("all", "tune", "eval")}}
            with open(OUT / "summary.jsonl", "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log(f"끝 {src} {name}: 평가 근거MRR {rec['eval']['ev_mrr10']:.4f}, @1k {rec['eval']['evrec_1024']:.4f}, @2k {rec['eval']['evrec_2048']:.4f}, "
                f"상위10 안 합친 결과 {rec['merged_in_top10']:.2f}개")


if __name__ == "__main__":
    main()
