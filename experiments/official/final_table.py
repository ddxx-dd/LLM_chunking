"""최종 결과표(각 데이터셋 자체 튜닝, tests 전용, 2026-11-16).

Qasper: 튜닝 = 검증 분할(공식 규칙 판), 평가 = 시험 분할 1,372문항 (official_chunkers + climb_over 저장 결과).
HiCBench: 튜닝 = 20편(hic_tune의 분할), 평가 = 나머지 110편 1,011문항.
  최종안(A안) δ·ε = hic_tune 최고값. struct + HIRO식도 같은 20편에서 δ 튜닝(공정). 평면 청커는 저장된 문맥(파일 순서 = 질문 순서)에서 110편만.
지표 ERec ×100(공식), HiCBench는 T1/T2도. 부트스트랩 10,000회: 최종안 − 각 청커.
결과 experiments/official/out/chunkers/final_table.md
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "src")); sys.path.insert(0, str(HERE.parents[1] / "experiments/rag"))
import climb_over as A  # noqa: E402
import hic_tune as HT  # noqa: E402
import official_chunkers as O  # noqa: E402
import official_eval as OE  # noqa: E402

OUT = O.OUT
FLAT = ["C200", "fixed", "recursive", "semantic", "struct", "ours"]
LAB = {"C200": "고정 200(공식)", "fixed": "fixed", "recursive": "recursive", "semantic": "semantic(크기 맞춤)", "struct": "struct",
       "ours": "우리 정적", "hiro": "struct + HIRO식", "final": "**우리 최종안**"}


def load_er(name, ds, B):
    return np.array([json.loads(l)["erec"] for l in open(OUT / f"ctx_{name}_{ds}_{B}.jsonl")])


def ci(d, idx):
    bs = d[idx].mean(1)
    return f"{100 * d.mean():+.1f} [{100 * np.percentile(bs, 2.5):+.1f}, {100 * np.percentile(bs, 97.5):+.1f}]"


def main():
    import torch
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    docs, qas = OE.build_data()["HiCBench"]
    ht = json.loads((OUT / "hic_tune.json").read_text())
    tune_docs = set(ht["tune_docs"])
    ti = [i for i, q in enumerate(qas) if q["_id"] in tune_docs]
    ei = [i for i, q in enumerate(qas) if q["_id"] not in tune_docs]
    cx = O.Ctx()
    srecs = {d: O.srec_of(t) for d, t in docs.items()}
    Q = cx.lmemo([q["input"].lower() for q in qas])
    mf, _ = O.build_tree(cx, O.chunk_docs(cx, "ours", None, docs, srecs), docs, srecs, "S2")
    sz = json.loads((OUT / "sizes.json").read_text())["HiCBench"]["struct"][0]
    mh, _ = O.build_tree(cx, O.chunk_docs(cx, "struct", sz, docs, srecs), docs, srecs, "S1")
    tq, te = [qas[i] for i in ti], [qas[i] for i in ei]
    hic = {}
    for B in O.BUDGETS:
        b = ht["results"][str(B)]["best"]
        hic[("final", B)] = np.array(O.erec_list("HiCBench", te, A.contexts(cx, mf, docs, te, Q[ei], b["delta"], b["eps"], B)[0]))
        grid = [(float(np.mean(O.erec_list("HiCBench", tq, O.climb_contexts(cx, mh, docs, tq, Q[ti], dl, -9.0, B)[0]))), dl) for dl in HT.DELTAS]
        dl = max(grid)[1]
        hic[("hiro", B)] = np.array(O.erec_list("HiCBench", te, O.climb_contexts(cx, mh, docs, te, Q[ei], dl, -9.0, B)[0]))
        hic[("hiro_param", B)] = dl
        for n in FLAT:
            hic[(n, B)] = load_er(n, "HiCBench", B)[ei]
        O.log(f"@{B} 최종안 {100 * hic[('final', B)].mean():.1f}, HIRO(δ {dl}) {100 * hic[('hiro', B)].mean():.1f}")
    qtune = json.loads((OUT / "over.json").read_text())["tune"]
    erj = json.loads((OUT / "erec.json").read_text())
    L = ["# 최종 결과표: 공식 틀 ERec(×100), 각 데이터셋 자체 튜닝\n",
         "- Qasper: 검증 분할에서 튜닝 → 시험 분할 1,372문항. HiCBench: 20편에서 튜닝 → 나머지 110편 1,011문항(튜닝 문서 제외).",
         "- 기준선 크기 = 데이터셋마다 우리 정적 청커 평균(bge 토큰)에 맞춤. 고정 200은 공식 그대로. 예산 = Llama-3.1-8B 토큰.",
         "- 최종안 = Ward 잎 + 통합 계층 + 올라가기(조건 ①②③ + A안 넘침 칸). 대괄호 = 최종안 − 그 청커의 95% 구간(부트스트랩).\n"]
    L.append("## 튜닝된 값\n\n| 데이터 | 예산 | 최종안 δ / ε | struct + HIRO식 δ |\n|---|---|---|---|")
    for B in O.BUDGETS:
        L.append(f"| Qasper | {B} | {qtune[str(B)]['delta']} / {qtune[str(B)]['eps']} | {erj['tune'][f'hiro@{B}']['best']['delta']} |")
    for B in O.BUDGETS:
        b = ht["results"][str(B)]["best"]
        L.append(f"| HiCBench | {B} | {b['delta']} / {b['eps']} | {hic[('hiro_param', B)]} |")
    names = FLAT + ["hiro", "final"]
    for B in O.BUDGETS:
        qa = {n: load_er(n if n != "final" else "final_over", "qasper_all", B) for n in names}
        rq = np.random.default_rng(0); iq = rq.integers(0, len(qa["final"]), size=(10000, len(qa["final"])))
        rh = np.random.default_rng(0); ih = rh.integers(0, len(ei), size=(10000, len(ei)))
        T = {cl: np.array([cl in (qas[i].get("all_classes") or []) for i in ei]) for cl in ("T1", "T2")}
        L += [f"\n## 예산 {B}" + (" (공식)" if B == 4096 else " (보조)") + "\n",
              "| 청커 | Qasper | 최종안 − 이것 | HiCBench | T1 | T2 | 최종안 − 이것 |", "|---|---|---|---|---|---|---|"]
        for n in names:
            h = hic[(n, B)]
            L.append(f"| {LAB[n]} | {100 * qa[n].mean():.1f} | {'' if n == 'final' else ci(qa['final'] - qa[n], iq)} | "
                     f"{100 * h.mean():.1f} | {100 * h[T['T1']].mean():.1f} | {100 * h[T['T2']].mean():.1f} | "
                     f"{'' if n == 'final' else ci(hic[('final', B)] - h, ih)} |")
    sp = json.loads((OUT / "semantic_paper.json").read_text())
    L.append("\n## 원 논문 수치 재현(전체 문항, 참고)\n\n| 청커 | Qasper@4k | HiCBench T1@4k | T2@4k | 원 논문(T1 / T2 / Qasper) |\n|---|---|---|---|---|")
    c2 = erj["results"]
    L.append(f"| 고정 200 | {c2['qasper_all']['4096']['C200']['erec']:.1f} | {c2['HiCBench']['4096']['C200']['erec_T1']:.1f} | {c2['HiCBench']['4096']['C200']['erec_T2']:.1f} | 74.8 / 74.6 / 84.1 |")
    L.append(f"| semantic(원 논문 판: 백분위 74) | {sp['qasper_all']['4096']['erec']:.1f} | {sp['HiCBench']['4096']['T1']:.1f} | {sp['HiCBench']['4096']['T2']:.1f} | 72.1 / 73.5 / 82.1 |")
    L.append("| LumberChunker(인용) | – | – | – | 76.6 / 76.1 / 87.1 |\n| HiChunk(인용) | – | – | – | 78.5 / 78.8 / 86.2 |\n| HiChunk + Auto-Merge(인용) | – | – | – | 81.6 / 81.0 / 87.5 |")
    (OUT / "final_table.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    O.log("ALLDONE")


if __name__ == "__main__":
    main()
