"""HiCBench 안에서 튜닝하면 좋아지는지(tests 전용, 2026-11-16).

분할: 문서 130편 중 20편 = 튜닝, 110편 = 평가. 20편은 분야(문서 이름 둘째 칸: academic/law/administration/manual/finance)별 비율대로 seed 0으로 고름.
방법: 최종안(A안 규칙, climb_over). 손잡이 δ·ε을 넓은 격자(δ .01~.08, ε 0~.03)에서 20편 질문 ERec 최고로 예산마다 고름.
비교(같은 110편 질문): HiCBench 튜닝 값 / Qasper 튜닝 값(over.json) / 기준선(semantic, struct, C200, 저장된 문맥 — 파일 순서 = 질문 순서).
부트스트랩 10,000회. 결과 experiments/official/out/chunkers/{hic_tune.json, hic_tune.md}
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "src")); sys.path.insert(0, str(HERE.parents[1] / "experiments/rag"))
import climb_over as A  # noqa: E402
import official_chunkers as O  # noqa: E402
import official_eval as OE  # noqa: E402

OUT = O.OUT
DELTAS = [0.01, 0.02, 0.03, 0.05, 0.08]
EPSS = [0.0, 0.01, 0.02, 0.03]
N_TUNE = 20


def split_docs(docs):
    dom = {d: d.split("_")[1] if "_" in d else "?" for d in docs}
    rng = np.random.default_rng(0)
    by = {}
    for d in sorted(docs):
        by.setdefault(dom[d], []).append(d)
    quota = {k: len(v) * N_TUNE / len(docs) for k, v in by.items()}
    n = {k: int(np.floor(q)) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: -(quota[k] - n[k]))[: N_TUNE - sum(n.values())]:
        n[k] += 1
    tune = set()
    for k, v in by.items():
        tune |= set(rng.choice(v, n[k], replace=False).tolist())
    return tune, dom


def main():
    import torch
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    docs, qas = OE.build_data()["HiCBench"]
    tune_docs, dom = split_docs(docs)
    ti = [i for i, q in enumerate(qas) if q["_id"] in tune_docs]
    ei = [i for i, q in enumerate(qas) if q["_id"] not in tune_docs]
    O.log(f"튜닝 문서 {len(tune_docs)}편(분야 {sorted(dom[d] for d in tune_docs)}), 질문 {len(ti)} / 평가 질문 {len(ei)}")
    cx = O.Ctx()
    srecs = {d: O.srec_of(t) for d, t in docs.items()}
    Q = cx.lmemo([q["input"].lower() for q in qas])
    m, info = O.build_tree(cx, O.chunk_docs(cx, "ours", None, docs, srecs), docs, srecs, "S2")
    O.log(f"트리 {info}")
    qtune = json.loads((OUT / "over.json").read_text())["tune"]
    tq, te = [qas[i] for i in ti], [qas[i] for i in ei]
    Qt, Qe = Q[ti], Q[ei]
    res, L = {}, ["# HiCBench 20편 튜닝 대 Qasper 튜닝(평가 = 나머지 110편, ERec ×100, 대괄호 95% 구간)\n",
                  "| 예산 | HiCBench 튜닝 값 | 개발 ERec(20편) | 평가: HiCBench 튜닝 | 평가: Qasper 튜닝 | 차이 | 대 semantic | 대 struct | 대 고정 200 |",
                  "|---|---|---|---|---|---|---|---|---|"]
    for B in O.BUDGETS:
        grid = []
        for dl in DELTAS:
            for ep in EPSS:
                ctxs, fo = A.contexts(cx, m, docs, tq, Qt, dl, ep, B)
                sc = 100 * float(np.mean(O.erec_list("HiCBench", tq, ctxs)))
                grid.append({"delta": dl, "eps": ep, "erec": sc, "over": fo})
        best = max(grid, key=lambda g: g["erec"])
        qb = qtune[str(B)]
        O.log(f"@{B} 격자 최고 {best} / Qasper 값 δ {qb['delta']} ε {qb['eps']} 의 개발 ERec "
              f"{next(g['erec'] for g in grid if g['delta'] == qb['delta'] and g['eps'] == qb['eps']):.2f}")
        eh = np.array(O.erec_list("HiCBench", te, A.contexts(cx, m, docs, te, Qe, best["delta"], best["eps"], B)[0]))
        eq = np.array(O.erec_list("HiCBench", te, A.contexts(cx, m, docs, te, Qe, qb["delta"], qb["eps"], B)[0]))
        rng = np.random.default_rng(0); idx = rng.integers(0, len(ei), size=(10000, len(ei)))
        ci = lambda d: "%+.1f [%+.1f, %+.1f]" % (100 * d.mean(), 100 * np.percentile(d[idx].mean(1), 2.5), 100 * np.percentile(d[idx].mean(1), 97.5))  # noqa: E731
        base = {n: np.array([json.loads(l)["erec"] for l in open(OUT / f"ctx_{n}_HiCBench_{B}.jsonl")])[ei] for n in ("semantic", "struct", "C200")}
        res[B] = {"grid": grid, "best": best, "eval_hic": 100 * eh.mean(), "eval_qasper": 100 * eq.mean(),
                  **{f"eval_{n}": 100 * v.mean() for n, v in base.items()}}
        L.append(f"| {B} | δ {best['delta']} ε {best['eps']} | {best['erec']:.1f} | {100 * eh.mean():.1f} | {100 * eq.mean():.1f} | {ci(eh - eq)} | "
                 f"{ci(eh - base['semantic'])} | {ci(eh - base['struct'])} | {ci(eh - base['C200'])} |")
        O.log(L[-1])
    L.append("\n(참고) 같은 110편에서 기준선 ERec: " + "; ".join(f"@{B} semantic {res[B]['eval_semantic']:.1f}, struct {res[B]['eval_struct']:.1f}, 고정200 {res[B]['eval_C200']:.1f}" for B in O.BUDGETS))
    (OUT / "hic_tune.json").write_text(json.dumps({"tune_docs": sorted(tune_docs), "results": res}, ensure_ascii=False, indent=1, default=float))
    (OUT / "hic_tune.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    O.log("ALLDONE")


if __name__ == "__main__":
    main()
