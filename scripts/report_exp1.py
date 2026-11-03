"""실험 1 결과 보고서(md) 만들기: configs/sizes.json + results/retrieval/summary_{all,eval}.json + 질문별 점수 → results/retrieval/exp1_report.md

  source env.sh && .venv311/bin/python -W ignore scripts/report_exp1.py

표만 만든다(숫자는 모두 파일에서 읽음). 해석은 보고서 맨 앞 '요약' 절에 사람이 쓴다(--keep-summary면 기존 요약 절을 유지).
"""
import argparse
import json
import statistics as st
from pathlib import Path

from rag import metrics as M
from rag import tune as T

OUT = M.RESULTS / "exp1_report.md"
DATASETS = ("allganize", "docx_corpus", "gutenqa", "vectara")
LABEL = {"allganize": "allganize(한국어 보고서 PDF)", "docx_corpus": "docx(영어 보고서·정책 문서)", "gutenqa": "GutenQA(영어 소설)",
         "vectara": "vectara(arXiv 논문 PDF)"}
SHORT = {"fixed": "fixed", "recursive": "recursive", "semantic": "semantic", "semantic_lumber": "lumber"}
METRICS = (("doc_hit5", "문서 Hit@5"), ("doc_mrr10", "문서 MRR@10"), ("ev_f1_5", "근거 F1@5"), ("ev_mrr10", "근거 MRR@10"))
SUMMARY_START, SUMMARY_END = "<!-- 요약 시작 -->", "<!-- 요약 끝 -->"


def load(split):
    p = M.RESULTS / f"summary_{split}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def scores(ds, name):
    p = M.RESULTS / ds / f"{name}.all.scores.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


def best_marks(rows, key):
    top = max(r[key] for r in rows)
    return {id(r): r[key] == top for r in rows}


def dataset_section(ds, res_all, res_eval, sizes):
    rows = sorted([r for r in res_all if r["dataset"] == ds], key=lambda r: (r["target"], T.CHUNKERS.index(r["chunker"])))
    if not rows:
        return [f"## {LABEL[ds]}", "", "(아직 결과 없음)", ""]
    size = {(r["target"], r["chunker"]): r for r in sizes if r["dataset"] == ds}
    ev = {(r["target"], r["chunker"]): r for r in res_eval if r["dataset"] == ds}
    nq, ne = rows[0]["questions"], next(iter(ev.values()))["questions"] if ev else 0
    L = [f"## {LABEL[ds]}", "", f"질문 {nq}개(전체), 그중 평가 질문 {ne}개. 굵은 글씨 = 같은 크기 안에서 가장 높은 값.", "",
         "### 크기 맞추기", "", "| 크기 | 청커 | 맞춘 값 | 평균 | 중앙 | 하위10%~상위10% | 최대 | 8,192 초과 | 20토큰 미만 | 청크 수 |", "|" + "---|" * 10]
    for (t, c), s in sorted(size.items(), key=lambda x: (x[0][0], T.CHUNKERS.index(x[0][1]))):
        v = list(s["params"].values())[0]
        L.append(f"| {t} | {SHORT[c]} | {T.KNOB[c]} {v} | {s['mean']:.0f} | {s['median']:.0f} | {s['p10']}~{s['p90']} | {s['max']:,} | "
                 f"{s['over_embed_max']} | {s['under_20']:.1%} | {s['chunks']:,} |")
    L += ["", "### 검색 결과(전체 질문)", "",
          "| 크기 | 청커 | " + " | ".join(n for _, n in METRICS) + " | (R@5) | (P@5) | 상위 5 청크 토큰 합 | 근거 통째 청크 10위 밖 |", "|" + "---|" * 10]
    for t in sorted({r["target"] for r in rows}):
        grp = [r for r in rows if r["target"] == t]
        marks = {k: best_marks(grp, k) for k, _ in METRICS}
        for r in grp:
            sc = scores(ds, r["name"])
            top5 = st.mean(x["top5_tokens"] for x in sc) if sc else float("nan")
            miss = sum(x["ev_rank"] is None for x in sc)
            cells = [f"**{r[k]:.3f}**" if marks[k][id(r)] else f"{r[k]:.3f}" for k, _ in METRICS]
            L.append(f"| {t} | {SHORT[r['chunker']]} | " + " | ".join(cells) + f" | {r['ev_r5']:.3f} | {r['ev_p5']:.3f} | {top5:,.0f} | {miss} ({miss / len(sc):.0%}) |")
    if ev:
        L += ["", "<details><summary>평가 질문만(실험 2와 같은 질문으로 비교할 때)</summary>", "",
              "| 크기 | 청커 | " + " | ".join(n for _, n in METRICS) + " |", "|" + "---|" * 6]
        for (t, c), r in sorted(ev.items(), key=lambda x: (x[0][0], T.CHUNKERS.index(x[0][1]))):
            L.append(f"| {t} | {SHORT[c]} | " + " | ".join(f"{r[k]:.3f}" for k, _ in METRICS) + " |")
        L += ["", "</details>"]
    return L + [""]


def overview(res_all):
    """데이터셋 × 크기마다 지표별 1등 청커, 그리고 청커별 평균 순위."""
    L = ["## 한눈에 보기", "", "같은 (데이터셋, 크기) 안에서 지표마다 가장 높은 청커(동점은 모두). 마지막 표는 네 청커의 순위 평균(1 = 가장 좋음).", "",
         "| 데이터셋 | 크기 | " + " | ".join(n for _, n in METRICS) + " |", "|" + "---|" * 6]
    ranks = {c: [] for c in T.CHUNKERS}
    rank_by = {(c, k): [] for c in T.CHUNKERS for k, _ in METRICS}
    for ds in DATASETS:
        for t in T.TARGETS:
            grp = [r for r in res_all if r["dataset"] == ds and r["target"] == t]
            if len(grp) < 4:
                continue
            cells = []
            for k, _ in METRICS:
                top = max(r[k] for r in grp)
                cells.append(", ".join(SHORT[r["chunker"]] for r in grp if r[k] == top))
                for r in grp:
                    rk = 1 + sum(o[k] > r[k] for o in grp)
                    ranks[r["chunker"]].append(rk)
                    rank_by[(r["chunker"], k)].append(rk)
            L.append(f"| {ds} | {t} | " + " | ".join(cells) + " |")
    L += ["", "| 청커 | " + " | ".join(n for _, n in METRICS) + " | 전체 |", "|" + "---|" * 6]
    for c in T.CHUNKERS:
        if ranks[c]:
            L.append(f"| {SHORT[c]} | " + " | ".join(f"{st.mean(rank_by[(c, k)]):.2f}" for k, _ in METRICS) + f" | {st.mean(ranks[c]):.2f} |")
    return L + [""]


def setup(res_all, sizes):
    from rag.datasets import load as load_ds
    L = ["## 실험 설정", "",
         "- 비교: 같은 데이터셋에서 네 청커(fixed·recursive = LangChain 글자 수 분할, semantic = LangChain SemanticChunker, lumber = 우리 semantic_lumber)의 "
         "**평균 청크 크기를 256 / 512 / 1,024 bge-m3 토큰으로 똑같이 맞춘 뒤** 검색 성능 비교(MoC/Meta-Chunking식 평균 맞춤 + Chroma식 크기 격자)",
         "- 크기 맞추기: 각 청커가 원래 받는 설정값 하나(fixed·recursive chunk_size, semantic 백분위, lumber θ)를 이분 탐색, 데이터셋 전체 문서 평균 기준 ±2%. 알고리즘은 그대로, 겹침 0, 질문은 쓰지 않음",
         "- 검색: bge-m3 dense(fp16) + FAISS 정확 검색, 데이터셋 전체 문서가 코퍼스(방해 문서 포함), 질문마다 상위 100",
         "- 지표: 문서 Hit@5·MRR@10(청크 → 출처 문서), 근거 F1@5(bge-m3 토큰 단위, 상위 5 청크 합집합), 근거 MRR@10(근거 묶음을 통째로 담은 첫 청크, 표는 머리 행+행)",
         "- 질문: 실험 1은 질문으로 고르는 것이 없어 전체 질문(개발 + 평가)으로 채점. 신뢰구간은 보류(질문별 점수는 저장)",
         "- 검사: 청크 위치 = 원문(모든 청크), 저장 청크 분포 = 탐색 분포, 설정마다 질문 50개를 다른 방식으로 다시 채점해 대조", "",
         "| 데이터셋 | 언어 | 문서 | 질문(전체 / 개발 / 평가) | 글자 |", "|---|---|---|---|---|"]
    for ds in DATASETS:
        if not any(r["dataset"] == ds for r in sizes):
            continue
        d = load_ds(ds)
        L.append(f"| {LABEL[ds]} | {d.lang} | {len(d.docs):,} | {len(d.qs):,} / {len(d.questions('tune')):,} / {len(d.questions('eval')):,} | "
                 f"{sum(len(t) for t in d.docs.values()):,} |")
    return L + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-summary", action="store_true")
    a = ap.parse_args()
    res_all, res_eval, sizes = load("all"), load("eval"), T.load_sizes()
    summary = [SUMMARY_START, "## 요약", "", "(결과를 보고 사람이 쓴다)", SUMMARY_END]
    if a.keep_summary and OUT.exists():
        old = OUT.read_text(encoding="utf-8")
        if SUMMARY_START in old and SUMMARY_END in old:
            summary = [old[old.index(SUMMARY_START):old.index(SUMMARY_END) + len(SUMMARY_END)]]
    L = ["# 실험 1: 같은 평균 크기에서 네 청커 검색 비교", ""] + summary + [""] + setup(res_all, sizes) + overview(res_all)
    for ds in DATASETS:
        L += dataset_section(ds, res_all, res_eval, sizes)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
