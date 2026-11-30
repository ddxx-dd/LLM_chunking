"""새 최종안(목차 트리 + 경로 점수 찍기 + 기존 올라가기) 보고서(2026-11-23).
모든 지표: ERec 4k/2k/1k, T1/T2, 완전 회수, 근거 적중, 근거 밀도, F1. HiCBench B 절반·전체, GutenQA 25권. HiChunk + AM 같은 지표, 부트스트랩 95%.
결과 reports/목차 트리 경로 점수.md
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/hier_tree"):
    sys.path.insert(0, str(ROOT / p))
BUD = ["4096", "2048", "1024"]; M = ["erec", "full", "hit", "dens", "f1"]
NAMES = {"m05": "기존 최종안(잎만 보고 찍기)", "p433_m05": "**새 최종안: 경로 점수 찍기(잎 0.4·부모 0.3·조부모 0.3)**", "p631_m05": "(참고) 경로 점수 0.6·0.3·0.1"}


def main():
    import grid as GR
    import score as SC
    from bench import data as D, retrieval as BR
    from bench.hichunk_official import normalize_answer as NA
    D.NAMES = tuple(D.NAMES) + ("gutenqa25",); D.ERE_BRANCH["gutenqa25"] = "HiCBench"
    rng = np.random.default_rng(0)
    L = ["# 목차 트리 + 경로 점수 찍기 (2026-11-23)\n",
         "- 바뀐 점: 잎을 찍는 순서를 잎 유사도만이 아니라 **잎 0.4 + 부모 칸 0.3 + 조부모 칸 0.3** 유사도로 정한다(트리의 선으로 문맥을 잇기). 트리와 올라가기는 그대로.",
         "- 비중은 HiCBench A 절반에서만 골랐다(후보 0.6·0.3·0.1 / 0.5·0.3·0.2 / 0.4·0.4·0.2 / 0.4·0.3·0.3). 보고는 B 절반·전체·GutenQA(튜닝 없음). 공정 채점, ×100.\n"]
    for ds, title in (("hicbench", "HiCBench(제목 표시 지움)"), ("gutenqa25", "GutenQA 25권")):
        r = json.loads((HERE / f"out/improve/full_{ds}_base.json").read_text())
        _, qas_all = D.load(ds); docs = set(r["_q_doc"]); qi = [i for i, q in enumerate(qas_all) if q["_id"] in docs]; qas = [qas_all[i] for i in qi]
        hc = {}
        for B in BUD:
            rows = [json.loads(l) for l in open(ROOT / f"experiments/hichunk/out/ctx_HC200AM_{ds}_{B}.jsonl")]
            if ds == "hicbench":
                ctx = [rows[i]["context"] for i in qi]                       # HiCBench index 중복 → 파일 순서
            else:
                Ld = {(x["_id"], x["index"]): x for x in rows}; ctx = [Ld[(q["_id"], q["index"])]["context"] for q in qas]
            hc[B] = [GR.ctx_metrics(ds, q, c, BR, NA) for q, c in zip(qas, ctx)]
        T = {c: np.array([t == c for t in r["_q_T"]]) for c in ("T1", "T2")}
        H = SC.halves(r["_q_doc"]); masks = [("B 절반(보고용)", H["B"]), ("전체 110편", H["all"])] if ds == "hicbench" else [("전체", H["all"])]
        for mn, m in masks:
            L += [f"\n## {title} — {mn}\n", "| 방법 | ERec 4k / 2k / 1k | T1 / T2 (4k) | 완전 회수 | 근거 적중 | 근거 밀도 | F1 |", "|---|---|---|---|---|---|---|"]
            rowsets = [(NAMES[g], r[g]) for g in ("m05", "p433_m05", "p631_m05") if g in r] + [("HiChunk + AM(LLM)", hc)]
            for nm, x in rowsets:
                v = lambda k, B: 100 * np.mean(np.array([y[k] for y in x[B]])[m])  # noqa: E731
                t = lambda c: 100 * np.mean(np.array([y["erec"] for y in x["4096"]])[m & T[c]]) if (m & T[c]).any() else float("nan")  # noqa: E731
                L.append(f"| {nm} | {v('erec','4096'):.1f} / {v('erec','2048'):.1f} / {v('erec','1024'):.1f} | {t('T1'):.1f} / {t('T2'):.1f} | {v('full','4096'):.1f} | {v('hit','4096'):.1f} | {v('dens','4096'):.1f} | {v('f1','4096'):.1f} |")
            for nm2, other in (("기존 최종안", r["m05"]), ("HiChunk", hc)):
                parts = []
                for B in BUD:
                    dd = (np.array([y["erec"] for y in r["p433_m05"][B]]) - np.array([y["erec"] for y in other[B]]))[m]
                    bs = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(5000)]
                    parts.append(f"{B}: {100*dd.mean():+.1f} [{100*np.percentile(bs, 2.5):+.1f}, {100*np.percentile(bs, 97.5):+.1f}]")
                L.append(f"\n새 최종안 − {nm2}(95% 부트스트랩): " + " | ".join(parts))
    L.append("\n지표: ERec(근거 문장 회수율) · 완전 회수(근거 100%) · 근거 적중(하나라도) · 근거 밀도(문맥 중 근거 글자) · F1(ERec·밀도). 전체 110편에는 비중을 고른 A 절반이 포함되어 다소 유리함 → 편향 없는 추정은 B 절반.")
    (ROOT / "reports/목차 트리 경로 점수.md").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    main()
