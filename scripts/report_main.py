"""본 실험 비교표(2026-11-12) → results/main/compare.md. scripts/run_main.py 결과를 읽기만 한다.

  PYTHONPATH=src .venv311/bin/python scripts/report_main.py
본 표 = 질문 전체(all, 사용자 결정 2026-11-12: 질문으로 고르는 것이 없음). 부록 = 평가 질문(eval)만.
지표: 예산(근거 재현율·근거 포함·문서 @1,024/2,048/4,096, 상위 5개), 순위(근거 MRR@10, 문서 MRR@10, 문서 Hit@5, 근거 F1@5),
청크(개수, 평균, 10/50/90%, 표준편차).
"""
import json
import statistics as st

import numpy as np

from common.config import ROOT

RES = ROOT / "results/main"
ORDER = ["fixed", "recursive", "semantic", "paragraph", "struct_rec", "struct", "tree_ward"]
LABEL = {"fixed": "fixed 256", "recursive": "recursive 256", "semantic": "semantic(기본값)", "paragraph": "문단", "struct": "구조(절, max 400)", "struct_rec": "구조 + recursive(max 400)",
         "tree_ward": "**구조 + Ward(우리, θ 400)**"}
DATASETS = ("vectara", "docx_corpus", "allganize")
BUD = [("evrec_top5", "재현율 상위5"), ("evrec_1024", "재현율@1k"), ("evrec_2048", "재현율@2k"), ("evrec_4096", "재현율@4k"),
       ("evfull_1024", "포함@1k"), ("evfull_2048", "포함@2k"), ("evfull_4096", "포함@4k"), ("doc_1024", "문서@1k"), ("doc_2048", "문서@2k")]
RANK = [("ev_mrr10", "근거MRR@10"), ("doc_mrr10", "문서MRR@10"), ("doc_hit5", "문서Hit@5"), ("ev_f1_5", "근거F1@5")]


def chunk_stats(name, ds_name):
    toks = [json.loads(l)["n_tokens"] for l in open(ROOT / "data/chunks" / ds_name / f"{name}.jsonl", encoding="utf-8")]
    t = np.array(toks)
    return {"nchunks": len(t), "mean": t.mean(), "p10": np.percentile(t, 10), "p50": np.median(t), "p90": np.percentile(t, 90), "std": t.std()}


def rank_means(ds_name, name, split):
    xs = [json.loads(l) for l in open(RES / ds_name / f"{name}.all.scores.jsonl", encoding="utf-8")]
    xs = [x for x in xs if split == "all" or x["split"] == split]
    return {k: st.mean(x[k] for x in xs) for k, _ in RANK} | {"n": len(xs)}


def table(rows, cols, md):
    top = {k: max(r[k] for r in rows) for k, _ in cols}
    md.append("| 청커 | 평균 토큰 | " + " | ".join(h for _, h in cols) + " |")
    md.append("|---|---|" + "---|" * len(cols))
    for r in rows:
        md.append(f"| {r['label']} | {r['mean']:.0f} | " + " | ".join(("**%.3f**" if abs(r[k] - top[k]) < 5e-4 else "%.3f") % r[k] for k, _ in cols) + " |")


def main():
    bud = json.loads((RES / "summary_budget.json").read_text(encoding="utf-8"))
    md = ["# 본 실험 비교(2026-11-12)\n",
          "기준선 = 기본값·흔한 값(fixed·recursive 256 bge-m3 토큰, semantic LangChain 기본값, 문단 그대로, 구조 절 단위 max 400), "
          "제목 트리 Ward = 팔꿈치 λ(질문 안 봄). 검색 = bge-m3, 코퍼스 전체, 청크 글만 임베딩. 굵게 = 열 1위.\n"]
    for split, title in (("all", "질문 전체(본 표)"), ("tune", "개발 질문"), ("eval", "평가 질문")):
        md.append(f"\n# {title}\n")
        for ds_name in DATASETS:
            got = {r["chunker"]: r for r in bud if r["dataset"] == ds_name and (r["chunker"] != "tree_ward" or r["name"].startswith("tw_"))}
            if not got:
                continue
            rows = []
            for c in ORDER:
                if c not in got:
                    continue
                r = got[c]
                row = {"label": LABEL[c] + (f" (λ {r['name'].split('_l')[-1].split('_')[0]})" if c == "tree_ward" else ""), "name": r["name"],
                       **r[split], **rank_means(ds_name, r["name"], split)}
                row |= chunk_stats(r["name"], ds_name)
                rows.append(row)
            md.append(f"\n## {ds_name} (질문 {rows[0]['n']:,}개)\n\n예산·상위 5개\n")
            table(rows, BUD, md)
            md.append("\n순위\n")
            table(rows, RANK, md)
            if split == "all":
                md.append("\n| 청커 | 청크 수 | 평균 | 10% | 50% | 90% | 표준편차 |")
                md.append("|---|---|---|---|---|---|---|")
                for r in rows:
                    md.append(f"| {r['label']} | {r['nchunks']:,} | {r['mean']:.0f} | {r['p10']:.0f} | {r['p50']:.0f} | {r['p90']:.0f} | {r['std']:.0f} |")
    (RES / "compare.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("저장", RES / "compare.md")


if __name__ == "__main__":
    main()
