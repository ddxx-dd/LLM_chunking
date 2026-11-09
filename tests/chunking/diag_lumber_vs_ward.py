"""4단계 분석(2026-11-08): 크기 512에서 Ward가 LumberChunker보다 근거 MRR이 낮은 이유 진단. 저장된 청크·질문별 점수만 쓴다(검색 다시 안 함).

  PYTHONPATH=src .venv311/bin/python tests/chunking/diag_lumber_vs_ward.py
A1 담김: 근거 묶음 하나를 통째로 담은 청크가 청킹 안에 있는가(없으면 어떤 검색으로도 근거 MRR 0)
A2 담긴 질문만의 근거 MRR, 담은 청크 길이 구간별 MRR
A3 질문별 승패(Lumber 이김/Ward 이김) 수
A4 경계 일치(문서별 경계 위치 F1, 허용 오차 50글자)
"""
import bisect
import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rag.datasets import load  # noqa: E402

NAMES = {"vectara": {"ward": "ward_t716_pr0", "lumber": "lumberllm_t902_pr0", "para": "para_t632_pr0"},
         "docx_corpus": {"ward": "ward_t716_pr0", "lumber": "lumberllm_t1207_pr0", "para": "para_t602_pr0"},
         "gutenqa": {"ward": "ward_t716_pr0", "lumber": "lumberllm_t954_pr0", "para": "para_t596_pr0"}}


def rows(ds, name):
    return [json.loads(l) for l in open(ROOT / "data/chunks" / ds / f"{name}.jsonl", encoding="utf-8")]


def scores(ds, name):
    return {r["qid"]: r for r in map(json.loads, open(ROOT / "results/retrieval" / ds / f"{name}.all.scores.jsonl", encoding="utf-8"))}


def container(q, by_doc):
    """근거 묶음 하나를 통째로 담은 첫 청크(없으면 None)."""
    groups = [[q.evidence[i] for i in g] for g in q.groups]
    for r in by_doc.get(q.doc_id, []):
        if any(all(r["start"] <= a and b <= r["end"] for a, b in g) for g in groups):
            return r
    return None


def bounds(by_doc):
    return {d: [r["start"] for r in rs[1:]] for d, rs in by_doc.items()}


def bf1(a, b, tol=50):
    hit = 0
    for x in a:
        i = bisect.bisect_left(b, x - tol)
        if i < len(b) and b[i] <= x + tol:
            hit += 1
    p = hit / len(a) if a else 1.0
    r = sum(1 for y in b if (lambda j: j < len(a) and a[j] <= y + tol)(bisect.bisect_left(a, y - tol))) / len(b) if b else 1.0
    return 2 * p * r / (p + r) if p + r else 0.0


def main():
    out = []
    for ds_name, nm in NAMES.items():
        ds = load(ds_name)
        qs = list(ds.questions(None))
        R = {k: rows(ds_name, v) for k, v in nm.items()}
        BD = {k: {} for k in nm}
        for k, rs in R.items():
            for r in rs:
                BD[k].setdefault(r["doc_id"], []).append(r)
        S = {k: scores(ds_name, v) for k, v in nm.items()}
        out.append(f"\n## {ds_name} (질문 {len(qs)})\n")
        out.append("| 청커 | 담김 비율(A1) | 근거 MRR(전체) | 담긴 질문만 MRR(A2) | 담은 청크 길이 중앙 |")
        out.append("|---|---|---|---|---|")
        cont = {}
        for k in nm:
            c = {q.qid: container(q, BD[k]) for q in qs}
            cont[k] = c
            got = [q.qid for q in qs if c[q.qid] is not None]
            m_all = st.mean(S[k][q.qid]["ev_mrr10"] for q in qs)
            m_in = st.mean(S[k][x]["ev_mrr10"] for x in got)
            out.append(f"| {k} | {len(got) / len(qs):.3f} | {m_all:.3f} | {m_in:.3f} | {st.median(c[x]['n_tokens'] for x in got):.0f} |")
        # A2 길이 구간별
        out.append("\n담은 청크 길이 구간별 근거 MRR(담긴 질문만) [질문 수]\n")
        bins = [(0, 256), (256, 384), (384, 512), (512, 768), (768, 10 ** 9)]
        out.append("| 청커 | " + " | ".join(f"{a}~{b if b < 10**9 else ''}" for a, b in bins) + " |")
        out.append("|---|" + "---|" * len(bins))
        for k in nm:
            cells = []
            for a, b in bins:
                xs = [S[k][q.qid]["ev_mrr10"] for q in qs if cont[k][q.qid] and a <= cont[k][q.qid]["n_tokens"] < b]
                cells.append(f"{st.mean(xs):.3f} [{len(xs)}]" if xs else "-")
            out.append(f"| {k} | " + " | ".join(cells) + " |")
        # A3 승패
        w = Counter()
        for q in qs:
            a, b = S["lumber"][q.qid]["ev_mrr10"], S["ward"][q.qid]["ev_mrr10"]
            cw, cl = cont["ward"][q.qid] is not None, cont["lumber"][q.qid] is not None
            w["lumber 이김" if a > b else "ward 이김" if b > a else "같음"] += 1
            if a > b:
                w["  lumber 이김 중 ward가 근거를 못 담음"] += (not cw)
            if b > a:
                w["  ward 이김 중 lumber가 근거를 못 담음"] += (not cl)
        out.append("\n질문별 근거 MRR 승패(A3): " + ", ".join(f"{k} {v}" for k, v in w.items()))
        # A4 경계 일치
        Bw, Bl, Bp = bounds(BD["ward"]), bounds(BD["lumber"]), bounds(BD["para"])
        f_wl = st.mean(bf1(Bw[d], Bl[d]) for d in Bw)
        f_pl = st.mean(bf1(Bp[d], Bl[d]) for d in Bp)
        f_wp = st.mean(bf1(Bw[d], Bp[d]) for d in Bw)
        out.append(f"\n경계 일치 F1(A4, ±50글자): ward-lumber {f_wl:.3f}, para-lumber {f_pl:.3f}, ward-para {f_wp:.3f}")
    txt = "\n".join(out)
    (ROOT / "tests/chunking/out/diag/lumber_vs_ward.md").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
