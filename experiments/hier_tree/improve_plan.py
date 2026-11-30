"""개선 탐색 단계 사이 선택(미리 고정한 규칙). 사용: python improve_plan.py <pick3|pick4|report>
  pick3  대리 지표(개발 20편)에서 기본보다 '제목=잎 시작'과 '절 IoU≥0.8' 평균 향상이 큰 상위 3개 + 서로 다른 계열 상위 2개 조합 1개 → plan3.json
  pick4  ③의 모든 (트리, 규칙) 중 A 절반 세 예산 평균 ERec 최대 → plan4.json(최선 트리·규칙과 비교군)
  report 보고서 reports/목차 트리 개선 탐색.md
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; OUT = Path(__import__("os").environ.get("IMP_OUT", HERE / "out/improve"))
BUD = ["4096", "2048", "1024"]


def fold_a(q_doc):
    docs = sorted(set(q_doc)); par = {d: i % 2 for i, d in enumerate(docs)}
    return np.array([par[d] == 0 for d in q_doc])


def val(x):
    return x["erec"] if isinstance(x, dict) else x


def score(res, g, mask):
    return float(np.mean([np.mean(np.array([val(x) for x in res[g][B]])[mask]) for B in BUD]))


def pick3():
    import improve as IM
    P = json.loads((OUT / "proxy.json").read_text()); b = P["base"]
    gain = {n: ((r["head_at_leaf_start"] - b["head_at_leaf_start"]) + (r["iou80"] - b["iou80"])) / 2 for n, r in P.items() if n != "base" and "error" not in r}
    top = sorted(gain, key=lambda n: -gain[n]); top = [n for n in top if gain[n] > 0]
    fam = []
    for n in top:
        if n.split("_")[0] not in [m.split("_")[0] for m in fam]:
            fam.append(n)
    trees = top[:3]
    extra = {}
    if len(fam) >= 2:
        a, c = fam[0], fam[1]; nm = f"C_{a}+{c}"; extra[nm] = {**IM.TREES[a], **IM.TREES[c]}; trees.append(nm)
    (OUT / "extra_trees.json").write_text(json.dumps(extra))
    (OUT / "plan3.json").write_text(json.dumps({"trees": trees, "gain": gain}, ensure_ascii=False, indent=1))
    print("③ 트리:", trees, {n: round(100 * gain[n], 1) for n in top[:6]})


def pick4():
    best = None; table = {}
    for p in sorted(OUT.glob("gates_hicbench_*.json")):
        tree = p.stem[len("gates_hicbench_"):]; res = json.loads(p.read_text()); A = fold_a(res["_q_doc"])
        for g in [k for k in res if not k.startswith("_")]:
            sc = score(res, g, A); table[f"{tree}|{g}"] = sc
            if best is None or sc > best[0]:
                best = (sc, tree, g)
    _, bt, bg = best
    base_best_gate = max((k for k in table if k.startswith("base|")), key=lambda k: table[k]).split("|")[1]
    tree_m05 = f"{bt}|m05"
    pairs = sorted({("base", "m05"), ("base", base_best_gate), (bt, "m05"), (bt, bg)})
    (OUT / "plan4.json").write_text(json.dumps({"best": [bt, bg], "pairs": pairs, "A_table": table}, ensure_ascii=False, indent=1))
    print("④ 최선:", bt, bg, f"A {100 * best[0]:.1f}", "| 비교군:", pairs)


if __name__ == "__main__":
    {"pick3": pick3, "pick4": pick4}[sys.argv[1]]()
