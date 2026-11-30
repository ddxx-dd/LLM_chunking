"""라운드 방식 트리(잎 200) 큰 표본 비교(2026-11-23): HiCBench B 절반·전체, GutenQA 25권. 모든 지표 + 부트스트랩.
비교: HiChunk(HC200+AM) / 기존 최종안(목차 트리 + 경로 점수 p433 + m05) / 라운드 + 크기 기준 경로(s433) / 라운드 + 부모 경로(p433) / 라운드 + 잎만(m05)
결과 reports/라운드 트리 큰 표본 비교.md
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/hier_tree"):
    sys.path.insert(0, str(ROOT / p))
BUD = ["4096", "2048", "1024"]


def main():
    import grid as GR
    import score as SC
    from bench import data as D, retrieval as BR
    from bench.hichunk_official import normalize_answer as NA
    D.NAMES = tuple(D.NAMES) + ("gutenqa25",); D.ERE_BRANCH["gutenqa25"] = "HiCBench"
    rng = np.random.default_rng(0); OUT = HERE / "out/improve"
    L = ["# 최종안: 라운드 트리 + 경로 점수 + 올라가기 (2026-11-23)\n",
         "- 트리: 처음엔 단락 하나하나가 조각. 한 라운드마다 각 조각이 양옆 중 더 닮은(토큰 가중 평균 벡터 코사인) 이웃을 가리키고, 이어진 조각들을 한꺼번에 합쳐 트리의 한 단계로 만든다. 조각이 하나가 될 때까지 반복. 잎 = 200토큰 이하인 가장 큰 칸. 개수·문턱·θ 탐색 없음.",
         "- 찍기: 잎 순서 = 0.4·잎 + 0.3·부모 칸 + 0.3·조부모 칸 유사도. 올라가기: 부모 칸 평균 ≥ 찍은 잎 − 0.05이면 올라감, 예산까지.",
         "- 경로 비중은 HiCBench A 절반에서 고름(라운드 트리에서도 같은 값이 선택됨). 보고는 B 절반(편향 없음)·전체·GutenQA(튜닝 없음).\n",
         "- 라운드 방식: 단락마다 양옆 중 더 닮은(평균 벡터 코사인) 이웃을 가리키고 이어진 것끼리 한꺼번에 합침, 조각 하나가 될 때까지 반복. 잎 = 200토큰 이하 가장 큰 칸.",
         "- 크기 기준 경로(s433): 잎 0.4 + (300토큰 이상 가장 가까운 조상) 0.3 + (1,200토큰 이상 조상) 0.3. 올라가기는 모두 기존(m05). 공정 채점, ×100.\n"]
    for ds, title in (("hicbench", "HiCBench(제목 표시 지움)"), ("gutenqa25", "GutenQA 25권")):
        b = json.loads((OUT / f"full_{ds}_base.json").read_text()); r = json.loads((OUT / f"full_{ds}_round200.json").read_text())
        assert b["_q_doc"] == r["_q_doc"]
        _, qas_all = D.load(ds); docs = set(b["_q_doc"]); qi = [i for i, q in enumerate(qas_all) if q["_id"] in docs]; qas = [qas_all[i] for i in qi]
        hc = {}
        for B in BUD:
            rows = [json.loads(l) for l in open(ROOT / f"experiments/hichunk/out/ctx_HC200AM_{ds}_{B}.jsonl")]
            if ds == "hicbench":
                ctx = [rows[i]["context"] for i in qi]
            else:
                Ld = {(x["_id"], x["index"]): x for x in rows}; ctx = [Ld[(q["_id"], q["index"])]["context"] for q in qas]
            hc[B] = [GR.ctx_metrics(ds, q, c, BR, NA) for q, c in zip(qas, ctx)]
        sets = [("**최종안: 라운드 트리 + 경로 점수 + 올라가기**", r["p433_m05"]), ("HiChunk + AM(LLM)", hc),
                ("(이전 최종안) 목차 트리 + 경로 점수 + 올라가기", b["p433_m05"]), ("(어블레이션) 라운드 트리, 경로 점수 없이 잎만", r["m05"]),
                ("(어블레이션) 라운드 트리 + 크기 기준 경로", r["s433_m05"])]
        T = {c: np.array([t == c for t in b["_q_T"]]) for c in ("T1", "T2")}
        H = SC.halves(b["_q_doc"]); masks = [("B 절반(보고용)", H["B"]), ("전체 110편", H["all"])] if ds == "hicbench" else [("전체", H["all"])]
        for mn, m in masks:
            L += [f"\n## {title} — {mn}\n", "| 방법 | ERec 4k / 2k / 1k | T1 / T2 (4k) | 완전 회수 | 근거 밀도 | F1 |", "|---|---|---|---|---|---|"]
            for nm, x in sets:
                v = lambda k, B: 100 * np.mean(np.array([y[k] for y in x[B]])[m])  # noqa: E731
                t = lambda c: 100 * np.mean(np.array([y["erec"] for y in x["4096"]])[m & T[c]]) if (m & T[c]).any() else float("nan")  # noqa: E731
                L.append(f"| {nm} | {v('erec','4096'):.1f} / {v('erec','2048'):.1f} / {v('erec','1024'):.1f} | {t('T1'):.1f} / {t('T2'):.1f} | {v('full','4096'):.1f} | {v('dens','4096'):.1f} | {v('f1','4096'):.1f} |")
            for nm2, other in (("HiChunk", hc), ("이전 최종안", b["p433_m05"])):
                parts = []
                for B in BUD:
                    dd = (np.array([y["erec"] for y in r["p433_m05"][B]]) - np.array([y["erec"] for y in other[B]]))[m]
                    bs = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(5000)]
                    parts.append(f"{B}: {100*dd.mean():+.1f} [{100*np.percentile(bs, 2.5):+.1f}, {100*np.percentile(bs, 97.5):+.1f}]")
                L.append(f"\n최종안 − {nm2}(95% 부트스트랩): " + " | ".join(parts))
    (ROOT / "reports/최종안 라운드 트리.md").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    main()
