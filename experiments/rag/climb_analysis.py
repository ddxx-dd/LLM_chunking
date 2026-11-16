"""올라가기 실험 결과 분석(tests 전용, 2026-11-14). 평가 질문에서 5번(우리 질문 시점) 대 struct(크기 맞춤).

1) 올라가기 통계: 2,048 목록 상위 10개 칸 중 올라간 칸 비율, 올라간 칸 종류(덩어리/절)·크기
2) 근거 길이별(짧음/중간/긺 = 근거 토큰 3분위) 근거 MRR·@1k 차이
3) 질문별 승패(근거 MRR) 수
4) 예시: 5번이 이긴 질문(올라간 칸 덕분) 2개, 진 질문 1개 — struct 1위와 5번 1~2위 칸의 글 앞부분

  source env.sh && PYTHONPATH=src .venv311/bin/python -W ignore experiments/rag/climb_analysis.py
결과 experiments/rag/out/climb/analysis.md
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src")); sys.path.insert(0, str(HERE))
import climb_exp as CE  # noqa: E402
from rag import chunks as C, index as I, metrics as M  # noqa: E402
from rag.datasets import load  # noqa: E402


def run(ds):
    qs, qpos, QV, starts = CE.setup(ds)
    qs = [q for q in qs if q.split == "eval"]
    match = json.loads((CE.OUT / f"match_{ds.name}.json").read_text())
    t5 = json.loads((CE.OUT / f"tune_{ds.name}_ours.json").read_text())
    tr5 = pickle.loads((CE.OUT / "trees" / f"{ds.name}_ours.pkl").read_bytes())
    m5 = CE.Method(ds, t5["leaf_name"], C.CHUNKS_DIR, I.INDEX_DIR, tr5)
    ms = CE.Method(ds, match["struct"]["name"], CE.CH_ROOT, CE.IX_ROOT)
    o5, os_ = m5.orders(ds, qs, qpos, QV), ms.orders(ds, qs, qpos, QV)
    d, e = t5["best"]["delta"], t5["best"]["eps"]
    rows = []
    for q in qs:
        qv = QV[qpos[q.qid]].astype(np.float32)
        it5, cov = CE.climb(m5, o5[q.qid], qv, d, e, 2048); it5 = it5 + [x for x in o5[q.qid] if x not in cov][: max(0, 10 - len(it5))]
        its, covs = CE.climb(ms, os_[q.qid], qv, None, None, 2048); its = its + [x for x in os_[q.qid] if x not in covs][: max(0, 10 - len(its))]
        top5 = [(m5.rows[m5.nodes[v]["lo"]]["doc_id"], m5.span(v)) for v in it5]
        tops = [(ms.rows[v]["doc_id"], ms.span(v)) for v in its]
        a, b = M.score_question(q, top5, starts), M.score_question(q, tops, starts)
        evtok = M.count(starts[q.doc_id], M.merge(q.evidence))
        rows.append({"q": q, "it5": it5, "its": its, "mrr5": a["ev_mrr10"], "mrrs": b["ev_mrr10"], "r5": a["ev_rank"], "rs": b["ev_rank"], "evtok": evtok})
    return ds, m5, ms, rows


def snippet(text, span, n=110):
    s, e = span[-1]
    return " ".join(text[s:e].split())[:n]


def main():
    out = ["# 올라가기 결과 분석(평가 질문, 5번 대 struct 크기 맞춤, 지표 ×100)\n"]
    for dn in ("docx_corpus", "vectara", "qasper"):
        ds, m5, ms, rows = run(load(dn))
        n = len(rows)
        cl = [v for r in rows for v in r["it5"][:10]]
        up = [v for v in cl if v >= m5.n]
        kinds = {}
        for v in up:
            kinds[m5.nodes[v]["kind"]] = kinds.get(m5.nodes[v]["kind"], 0) + 1
        out.append(f"\n## {dn} (평가 질문 {n})\n")
        out.append(f"- 상위 10개 칸 중 올라간 칸 {100 * len(up) / len(cl):.1f}% (덩어리 {kinds.get('덩어리', 0)}, 절 {kinds.get('절', 0)}), "
                   f"올라간 칸 평균 {np.mean([m5.nodes[v]['tok'] for v in up]):.0f}토큰, 질문당 올라간 칸 {len(up) / n:.2f}개")
        q1 = sum(1 for r in rows if any(v >= m5.n for v in r["it5"][:1]))
        out.append(f"- 1위 칸이 올라간 칸인 질문 {100 * q1 / n:.1f}%")
        w = sum(r["mrr5"] > r["mrrs"] for r in rows); l_ = sum(r["mrr5"] < r["mrrs"] for r in rows)
        out.append(f"- 근거 MRR 질문별: 5번 승 {w}, 패 {l_}, 같음 {n - w - l_}")
        cuts = np.percentile([r["evtok"] for r in rows], [33.3, 66.7])
        out.append("\n| 근거 길이 | 질문 | 근거 토큰 | struct 근거MRR | 5번 근거MRR | 차이 |\n|---|---|---|---|---|---|")
        for lab, f in (("짧음", lambda t: t <= cuts[0]), ("중간", lambda t: cuts[0] < t <= cuts[1]), ("긺", lambda t: t > cuts[1])):
            g = [r for r in rows if f(r["evtok"])]
            a, b = 100 * np.mean([r["mrrs"] for r in g]), 100 * np.mean([r["mrr5"] for r in g])
            out.append(f"| {lab} | {len(g)} | {np.mean([r['evtok'] for r in g]):.0f} | {a:.1f} | {b:.1f} | {b - a:+.1f} |")
        wins = [r for r in rows if r["r5"] == 1 and (r["rs"] or 99) > 2 and r["it5"][0] >= m5.n]
        loss = [r for r in rows if r["rs"] == 1 and (r["r5"] or 99) > 2 and r["it5"][0] >= m5.n]
        for title, grp in (("5번이 이긴 예(1위 칸이 올라간 칸)", wins[:2]), ("5번이 진 예(틀린 1위를 키움)", loss[:1])):
            for r in grp:
                q = r["q"]; text = ds.docs
                ev = M.merge(q.evidence)
                out.append(f"\n### {title}\n**질문**: {q.question}\n\n**근거**({r['evtok']}토큰): {' '.join(ds.docs[q.doc_id][ev[0][0]:ev[0][1]].split())[:160]}\n")
                out.append(f"- struct 근거 순위 {r['rs']}, 5번 근거 순위 {r['r5']}")
                for nm, m, its in (("struct", ms, r["its"]), ("5번", m5, r["it5"])):
                    for k, v in enumerate(its[:2], 1):
                        nd = m.nodes[v]; did = m.rows[nd["lo"]]["doc_id"]
                        kind = nd.get("kind", "청크")
                        has = any(M.contains(m.span(v), [q.evidence[i] for i in g]) for g in q.groups) and did == q.doc_id
                        out.append(f"  - {nm} {k}위: [{kind}, {nd['tok']}토큰, 근거 {'포함' if has else '없음'}] {snippet(ds.docs[did], m.span(v))}…")
        print(f"{dn} 끝", flush=True)
    p = CE.OUT / "analysis.md"; p.write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
