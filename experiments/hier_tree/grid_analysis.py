"""손잡이 탐색 정리(2026-11-19). 사용: python grid_analysis.py <stage2|final|report>
  stage2  1단계 결과에서 손잡이마다 A(고르기) 기준 상위 2개 값 → 잎 크기·꺾이는 점·최소 조각·이웃 수 조합(16개, 다듬기는 1단계 최선) → out/grid/stage2_configs.json
  final   1·2단계 모든 (설정, 올라가기 규칙) 중 A 기준 최선 → out/grid/final_configs.json([최선, 기준값]), out/grid/final_choice.json
  report  최선·기준값·HiChunk를 B(보고)·전체에서 모든 지표로, GutenQA도 → reports/목차 트리 손잡이 탐색.md
선택 기준(미리 고정): A 문서 질문에서 세 예산(4k·2k·1k) ERec 평균 최대, 같으면 4k.
"""
import glob
import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
G = HERE / "out/grid"
BUD = [4096, 2048, 1024]
KNOBS = ["size", "kmax", "mn", "knn"]


def load(prefix):
    out = {}
    for p in sorted(glob.glob(str(G / f"{prefix}*.json"))):
        if p.endswith(("configs.json", "choice.json")):
            continue
        r = json.loads(Path(p).read_text()); out[Path(p).stem] = r
    return out


def folds(r):
    docs = sorted(set(r["q_doc"])); par = {d: i % 2 for i, d in enumerate(docs)}
    a = np.array([par[d] == 0 for d in r["q_doc"]]); return a, ~a


def score(r, rule, mask):
    return np.mean([np.mean(np.array(r["ctx"][f"{rule}@{B}"]["erec"])[mask]) for B in BUD]), np.mean(np.array(r["ctx"][f"{rule}@4096"]["erec"])[mask])


def best_rule(r, mask):
    rules = sorted({k.split("@")[0] for k in r["ctx"]})
    return max(rules, key=lambda x: score(r, x, mask))


def main():
    mode = sys.argv[1]
    R = load("H_")
    if not R:
        raise SystemExit("결과 없음")
    if mode == "stage2":
        any_r = next(iter(R.values())); A, _ = folds(any_r)
        center = {"size": 180, "kmax": 12, "mn": 50, "knn": 10, "refine": 1}
        top = {}
        for key in KNOBS + ["refine"]:
            cand = [r for r in R.values() if all(r["config"][k] == center[k] for k in center if k != key)]
            ranked = sorted(cand, key=lambda r: score(r, best_rule(r, A), A), reverse=True)
            top[key] = [r["config"][key] for r in ranked[:2 if key != "refine" else 1]]
        cfgs = [dict(zip(KNOBS, v), refine=top["refine"][0]) for v in itertools.product(*[top[k] for k in KNOBS])]
        (G / "stage2_configs.json").write_text(json.dumps(cfgs)); print("상위 값", top, "조합", len(cfgs))
    elif mode == "final":
        any_r = next(iter(R.values())); A, B = folds(any_r)
        best = max(((n, r, best_rule(r, A)) for n, r in R.items()), key=lambda x: score(x[1], x[2], A))
        n, r, rule = best
        center = {"size": 180, "kmax": 12, "mn": 50, "knn": 10, "refine": 1}
        (G / "final_configs.json").write_text(json.dumps([r["config"], center]))
        (G / "final_choice.json").write_text(json.dumps({"name": n, "config": r["config"], "rule": rule, "A_score": score(r, rule, A)}))
        print("최선", n, rule, "A 점수", score(r, rule, A), "B 점수", score(r, rule, B))
    elif mode == "report":
        import report_grid
        report_grid.main()


if __name__ == "__main__":
    main()
