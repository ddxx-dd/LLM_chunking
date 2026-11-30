"""손잡이 탐색 결과 보고서(2026-11-19): 최선·기준값·HiChunk를 같은 지표로. HiCBench는 B(보고 절반)·전체, GutenQA 전체.
HiChunk: 문맥 지표는 저장된 HC200+AM 문맥(ctx_HC200AM_*), 순위 지표는 HiChunk 잎(공식 merge_over_chunk·build_hi_tree, 200)을 같은 bge-m3로 순위.
결과 reports/목차 트리 손잡이 탐색.md, experiments/hier_tree/out/grid/report.json
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "experiments/hichunk/official"))
G = HERE / "out/grid"
BUD = [4096, 2048, 1024]
CTXM = ["erec", "full", "hit", "dens", "f1"]


def hichunk_metrics(ds, qas, memo, bge, NA, BR):
    import splitter as SP
    tag = "hicbench" if ds == "hicbench" else "gutenqa25"
    out = {"ctx": {}}
    for B in BUD:
        L = {(x["_id"], x["index"]): x for x in map(json.loads, open(ROOT / f"experiments/hichunk/out/ctx_HC200AM_{tag}_{B}.jsonl"))}
        vals = {m: [] for m in CTXM}
        import grid as GR
        for q in qas:
            m = GR.ctx_metrics(ds, q, L[(q["_id"], q["index"])]["context"], BR, NA)
            for k in vals:
                vals[k].append(m[k])
        out["ctx"][f"HC@{B}"] = vals
    recs = {json.loads(l)["doc"]: json.loads(l) for l in open(ROOT / f"experiments/hichunk/out/splits_{tag}.jsonl")}
    P = {}
    for d in sorted({q["_id"] for q in qas}):
        s = [[c, int(l)] for c, l in recs[d]["splits"] if c.strip()]
        s = SP.merge_over_chunk(s, bge, 200); P[d] = [p["text"] for p in SP.build_hi_tree(s, {"_id": d}, [], 0, len(s), 1, 200, tag)[1]]
    fx = lambda s: NA(s.replace(". ", "."))  # noqa: E731
    rk = {"mrr": [], "r5": [], "r10": []}; Q = memo([q["input"].lower() for q in qas]); V = {d: np.asarray(memo([t.lower() for t in P[d]])) for d in P}
    for k, q in enumerate(qas):
        d = q["_id"]; o = list(np.argsort(-(V[d] @ Q[k]), kind="stable")[:128])
        evs = [fx(e.lstrip("# ")) for e in q["evidences"] if e.strip()]; evl = {i for i, t in enumerate(P[d]) if any(e and e in fx(t) for e in evs)}
        if not evl:
            rk["mrr"].append(0.0); rk["r5"].append(0.0); rk["r10"].append(0.0); continue
        first = next((r for r, i in enumerate(o) if i in evl), None)
        rk["mrr"].append(1.0 / (first + 1) if first is not None else 0.0)
        rk["r5"].append(len(evl & set(o[:5])) / len(evl)); rk["r10"].append(len(evl & set(o[:10])) / len(evl))
    out["rank"] = rk
    return out


def row(name, ctx, rank, rule_prefix, mask, T, extra):
    m = lambda key, B: 100 * float(np.mean(np.array(ctx[f"{rule_prefix}@{B}"][key])[mask]))  # noqa: E731
    t = lambda cl: 100 * float(np.mean(np.array(ctx[f"{rule_prefix}@4096"]["erec"])[mask & T[cl]]))  # noqa: E731
    rk = lambda key: 100 * float(np.mean(np.array(rank[key])[mask]))  # noqa: E731
    return (f"| {name} | **{m('erec', 4096):.1f}** / {m('erec', 2048):.1f} / {m('erec', 1024):.1f} | {t('T1'):.1f} / {t('T2'):.1f} | {m('full', 4096):.1f} | {m('hit', 4096):.1f} | "
            f"{m('dens', 4096):.1f} | {m('f1', 4096):.1f} | {rk('mrr'):.1f} / {rk('r5'):.1f} / {rk('r10'):.1f} | {extra} |")


def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode
    from rag import chunks as C
    from bench import data as D, retrieval as BR
    from bench.hichunk_official import normalize_answer as NA
    import grid_analysis as GA
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    memo = C.memo_encode(make_encode(load_embedder())); bge = AutoTokenizer.from_pretrained("BAAI/bge-m3")
    D.NAMES = tuple(D.NAMES) + ("gutenqa25",); D.ERE_BRANCH["gutenqa25"] = "HiCBench"
    choice = json.loads((G / "final_choice.json").read_text()); R = GA.load("H_")
    best = R[choice["name"]]; center = R.get("H_s180_k12_m50_n10_r1")
    L = ["# 목차 트리 손잡이 탐색 결과(2026-11-19)\n",
         f"- 선택 규칙(미리 고정): HiCBench 평가 110편을 문서 홀짝으로 A(고르기)/B(보고) 반분, A에서 세 예산 ERec 평균 최대. 공정 채점(모든 문맥에 '. '→'.' 같은 규칙).",
         f"- **최선**: {choice['config']} + 올라가기 {choice['rule']} (A 점수 {100 * choice['A_score'][0]:.1f})\n"]
    # 1단계 손잡이별 효과(A)
    any_r = next(iter(R.values())); A, B = GA.folds(any_r)
    L += ["## 1. 손잡이별 효과(1단계, A 절반, 각 설정의 최선 올라가기 기준으로 세 예산 평균 ERec)\n", "| 손잡이 | 값: 점수 |", "|---|---|"]
    c0 = {"size": 180, "kmax": 12, "mn": 50, "knn": 10, "refine": 1}
    for key in ["size", "kmax", "mn", "knn", "refine"]:
        cand = sorted([r for r in R.values() if all(r["config"][k] == c0[k] for k in c0 if k != key)], key=lambda r: r["config"][key])
        L.append(f"| {key} | " + ", ".join(f"{r['config'][key]}: {100 * GA.score(r, GA.best_rule(r, A), A)[0]:.1f}" for r in cand) + " |")
    rules = sorted({k.split("@")[0] for k in best["ctx"]})
    L += ["\n## 2. 올라가기 기준(최선 트리, A 절반, 세 예산 평균)\n", "| 규칙 | 점수 |", "|---|---|"] + [f"| {x} | {100 * GA.score(best, x, A)[0]:.1f} |" for x in rules]
    report = {}
    for ds, key in (("hicbench", "H_"), ("gutenqa25", "G_")):
        docs0, qas_all = D.load(ds)
        rows = {}
        if ds == "hicbench":
            ref = best
        else:
            gp = G / f"G_{GA.load('H_')[choice['name']] and ''}"
            gb = json.loads((G / ("G_" + choice["name"][2:] + ".json")).read_text()) if (G / ("G_" + choice["name"][2:] + ".json")).exists() else None
            gc_ = json.loads((G / "G_s180_k12_m50_n10_r1.json").read_text()) if (G / "G_s180_k12_m50_n10_r1.json").exists() else None
            ref = gb or gc_
            if ref is None:
                continue
        idx = {(q["_id"], q["input"]): q for q in qas_all}
        qas = [q for q in qas_all if q["_id"] in set(ref["q_doc"])]
        assert [q["_id"] for q in qas] == ref["q_doc"], "질문 순서 불일치"
        T = {cl: np.array([t == cl for t in ref["q_T"]]) for cl in ("T1", "T2")}
        mask_all = np.ones(len(qas), bool)
        Bm = GA.folds(ref)[1] if ds == "hicbench" else mask_all
        hc = hichunk_metrics(ds, qas, memo, bge, NA, BR)
        tbl = ["| 방법 | ERec 4k / 2k / 1k | T1 / T2 (4k) | 완전 회수 | 근거 적중 | 근거 밀도 | F1 | 근거 잎 MRR / R@5 / R@10 | 트리(계층 일치·경계 F1·문서당 초) |",
               "|---|---|---|---|---|---|---|---|---|"]
        for nm, r, rule in ((f"**우리 최선**", ref, choice["rule"]), ("우리 기준값(τ 0.05)", center if ds == "hicbench" else (gc_ if ds != "hicbench" else None), "mean0.05")):
            if r is None:
                continue
            tbl.append(row(nm, r["ctx"], r["rank"], rule, Bm, T, f"{r['Lmeasure']:.1f} · {r['bound_F1_pm1']:.1f} · {r['build_s_per_doc']:.2f}"))
        tbl.append(row("HiChunk + AM", hc["ctx"], hc["rank"], "HC", Bm, T, "LLM 사용"))
        title = "HiCBench(B 보고 절반, 제목 지운 입력)" if ds == "hicbench" else "GutenQA 25권(구조 없는 소설)"
        L += [f"\n## 3. {title}\n"] + tbl
        report[ds] = {"hc": {k: {kk: float(np.mean(v)) for kk, v in d.items()} for k, d in hc["ctx"].items()}}
    L.append("\n지표: ERec(근거 문장 회수율, 주 지표) · 완전 회수(근거 100% 담은 질문 비율) · 근거 적중(하나라도 담음) · 근거 밀도(문맥 글자 중 근거 글자) · F1(ERec·밀도 조화) · "
             "근거 잎 MRR/R@k(예산과 무관한 검색 정확도) · 트리 지표(실제 목차 대비, HiCBench만).")
    (ROOT / "reports/목차 트리 손잡이 탐색.md").write_text("\n".join(L), encoding="utf-8")
    (G / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
