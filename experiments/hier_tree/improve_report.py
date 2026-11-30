"""개선 탐색 보고서(2026-11-20): ② 대리 지표, ①③ A 절반 점수표, ④ B 절반·GutenQA 모든 지표(HiChunk 포함) → reports/목차 트리 개선 탐색.md"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; OUT = Path(__import__("os").environ.get("IMP_OUT", HERE / "out/improve"))
for p in ("src", "experiments/hier_tree", "experiments/candidates", "experiments/hichunk/official"):
    sys.path.insert(0, str(ROOT / p))
BUD = ["4096", "2048", "1024"]; M = ["erec", "full", "hit", "dens", "f1"]
NAMES = {"m05": "기존(출발 잎 −0.05)", "absC30": "G1 적응 기준선 c0.3", "absC50": "G1 적응 기준선 c0.5", "absQ80": "G1 문서 상위 20% 선", "absQ90": "G1 문서 상위 10% 선",
         "sibQ80": "G2 더해지는 부분·상위 20% 선", "sibC50": "G2 더해지는 부분·적응 c0.5", "lift05_2": "G3 향상도≥2(T0.05)", "lift05_3": "G3 향상도≥3(T0.05)",
         "lift10_2": "G3 향상도≥2(T0.1)", "lift10_3": "G3 향상도≥3(T0.1)", "trim_rel": "G4 상위 절반 평균·출발 잎 기준", "trim_Q80": "G4 상위 절반 평균·상위 20% 선",
         "node_Q80": "G6 칸 벡터·상위 20% 선", "node_Q90": "G6 칸 벡터·상위 10% 선", "greedy05": "G5 전체 예산 배분(T0.05)", "greedy10": "G5 전체 예산 배분(T0.1)"}


def fold(q_doc):
    docs = sorted(set(q_doc)); par = {d: i % 2 for i, d in enumerate(docs)}
    a = np.array([par[d] == 0 for d in q_doc]); return a, ~a


def main():
    import improve_plan as PL
    L = ["# 목차 트리 개선 탐색(2026-11-20)\n",
         "- 문제(진 질문 분석): ① 올라가기 판단이 근거와 무관 ② 트리 경계가 실제 절 머리와 어긋남.",
         "- 선택 규칙(미리 고정): HiCBench 평가 110편을 문서 홀짝으로 A(고르기)/B(보고). A에서 세 예산 ERec 평균 최대. 공정 채점. 트리 변형은 개발 20편 대리 지표로 먼저 거름.\n"]
    P = json.loads((OUT / "proxy.json").read_text())
    L += ["## ② 트리 변형 대리 지표(개발 20편, 검색 없음)\n", "| 변형 | 제목 줄=잎 시작 | 실제 절 IoU≥0.8 | IoU 중앙 | 계층 일치 | 잎 평균 | 잎 최소 |", "|---|---|---|---|---|---|---|"]
    for n, r in P.items():
        if "error" in r:
            L.append(f"| {n} | 실패 | | | | | |"); continue
        L.append(f"| {n} | {100*r['head_at_leaf_start']:.1f} | {100*r['iou80']:.1f} | {r['iou_med']:.2f} | {r['lmeasure']:.1f} | {r['leaf_mean']:.0f} | {r['leaf_min']:.0f} |")
    p3 = json.loads((OUT / "plan3.json").read_text()); L.append(f"\n③으로 넘긴 트리: {', '.join(p3['trees'])}\n")
    p4 = json.loads((OUT / "plan4.json").read_text()); tab = p4["A_table"]
    trees = sorted({k.split('|')[0] for k in tab}, key=lambda t: (t != "base", t)); gates = [g for g in NAMES if any(k.endswith('|' + g) for k in tab)]
    L += ["## ①③ A 절반 점수(세 예산 평균 ERec, 트리 × 올라가기 규칙)\n", "| 규칙 | " + " | ".join(trees) + " |", "|---|" + "---|" * len(trees)]
    for g in gates:
        L.append(f"| {NAMES[g]} | " + " | ".join(f"{100*tab[f'{t}|{g}']:.1f}" if f"{t}|{g}" in tab else "-" for t in trees) + " |")
    bt, bg = p4["best"]; L.append(f"\n**A 절반 최선: 트리 {bt} + 규칙 {NAMES[bg]}** ({100*tab[f'{bt}|{bg}']:.1f}, 기존 base+기존 규칙 {100*tab['base|m05']:.1f})\n")
    # ④
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode
    from rag import chunks as C
    from bench import data as D, retrieval as BR
    from bench.hichunk_official import normalize_answer as NA
    import report_grid as RG
    memo = C.memo_encode(make_encode(load_embedder())); bge = AutoTokenizer.from_pretrained("BAAI/bge-m3")
    D.NAMES = tuple(D.NAMES) + ("gutenqa25",); D.ERE_BRANCH["gutenqa25"] = "HiCBench"
    for ds, title in (("hicbench", "HiCBench B 절반(보고, 제목 지운 입력)"), ("gutenqa25", "GutenQA 25권")):
        rows = []; ref = None
        for t, g in p4["pairs"]:
            pth = OUT / f"full_{ds}_{t}.json"
            if not pth.exists():
                continue
            res = json.loads(pth.read_text()); ref = res
            if g not in res:
                continue
            rows.append((f"{t} + {NAMES[g]}" + (" **(최선)**" if [t, g] == [bt, bg] else ""), {B: {m: [x[m] for x in res[g][B]] for m in M} for B in BUD}))
        if ref is None:
            continue
        _, qas_all = D.load(ds); qas = [q for q in qas_all if q["_id"] in set(ref["_q_doc"])][:len(ref["_q_doc"])]
        assert [q["_id"] for q in qas] == ref["_q_doc"]
        hc = RG.hichunk_metrics(ds, qas, memo, bge, NA, BR)
        rows.append(("HiChunk + AM(LLM)", {B: {m: hc["ctx"][f"HC@{B}"][m] for m in M} for B in BUD}))
        mask = fold(ref["_q_doc"])[1] if ds == "hicbench" else np.ones(len(qas), bool)
        T = {c: np.array([x == c for x in ref["_q_T"]]) for c in ("T1", "T2")}
        L += [f"\n## ④ {title}\n", "| 방법 | ERec 4k / 2k / 1k | T1 / T2 (4k) | 완전 회수 | 근거 적중 | 근거 밀도 | F1 |", "|---|---|---|---|---|---|---|"]
        for nm, r in rows:
            m = lambda key, B: 100 * float(np.mean(np.array(r[B][key])[mask]))  # noqa: E731
            t = lambda c: 100 * float(np.mean(np.array(r["4096"]["erec"])[mask & T[c]])) if (mask & T[c]).any() else float("nan")  # noqa: E731
            L.append(f"| {nm} | {m('erec','4096'):.1f} / {m('erec','2048'):.1f} / {m('erec','1024'):.1f} | {t('T1'):.1f} / {t('T2'):.1f} | {m('full','4096'):.1f} | {m('hit','4096'):.1f} | {m('dens','4096'):.1f} | {m('f1','4096'):.1f} |")
        # 부트스트랩: 최선 vs HiChunk, 최선 vs 기존
        rng = np.random.default_rng(0); idx = np.where(mask)[0]
        best_r = next((r for nm, r in rows if "최선" in nm), None); base_r = next((r for nm, r in rows if nm.startswith("base + 기존")), None); hc_r = rows[-1][1]
        for nm2, other in (("HiChunk", hc_r), ("기존 최종안", base_r)):
            if best_r is None or other is None:
                continue
            parts = []
            for B in BUD:
                dd = np.array(best_r[B]["erec"])[idx] - np.array(other[B]["erec"])[idx]
                bs = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(5000)]
                parts.append(f"{B}: {100*dd.mean():+.1f} [{100*np.percentile(bs,2.5):+.1f}, {100*np.percentile(bs,97.5):+.1f}]")
            L.append(f"\n최선 − {nm2}(95% 부트스트랩): " + " | ".join(parts))
    L.append("\n지표: ERec(근거 문장 회수율, 주 지표) · 완전 회수(근거 100%) · 근거 적중(하나라도) · 근거 밀도(문맥 글자 중 근거) · F1(ERec·밀도).")
    (Path(__import__("os").environ.get("IMP_REPORT", ROOT / "reports/목차 트리 개선 탐색.md"))).write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    main()
