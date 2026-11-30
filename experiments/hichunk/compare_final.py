"""최종 결과표 + HiChunk(우리 재현) 직접 비교(2026-11-17).

같은 공식 틀(ERec, Llama 토큰 예산 4,096/2,048/1,024, 같은 질문)에서 질문별 ERec를 짝지어 비교.
  우리 최종안 = StructClimb(A안), δ·ε은 Qasper 검증 분할에서 고른 값(옮겨 쓰기, experiments/official/out/chunkers/ctx_final_over_*)
  기준선 = 같은 폴더의 ctx_<청커>_* (크기 맞춤), HiChunk = experiments/hichunk/out/ctx_HC200·HC200AM_*
  HiCBench 데이터별 튜닝 판(20편 튜닝/110편 평가)은 final_table.md 값을 함께 적음(질문별 파일 없음 → 평균만).
부트스트랩 10,000회(질문 단위) 95% 구간: 우리 최종안 − 각 청커.
결과 experiments/hichunk/out/compare_final.md
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OFF = ROOT / "experiments/official/out/chunkers"
HC = ROOT / "experiments/hichunk/out"
BUDGETS = [4096, 2048, 1024]
NAMES = [("C200", "고정 200(공식)", OFF), ("semantic", "semantic(크기 맞춤)", OFF), ("recursive", "recursive", OFF),
         ("struct", "struct", OFF), ("hiro", "struct + HIRO식", OFF),
         ("HC200", "**HiChunk HC200(재현, LLM)**", HC), ("HC200AM", "**HiChunk + Auto-Merge(재현, LLM)**", HC),
         ("HC300", "HiChunk HC300(재현, 우리 잎 크기에 맞춤)", HC), ("HC300AM", "HiChunk HC300 + Auto-Merge(크기 맞춤)", HC),
         ("final_over", "**우리 최종안(StructClimb)**", OFF)]
DSN = {"qasper": "qasper_all", "hicbench": "HiCBench"}      # 공식 틀 파일 이름의 데이터셋 표기


def load(name, ds, B, base):
    tag = ds if base == HC else DSN[ds]
    p = base / f"ctx_{name}_{tag}_{B}.jsonl"
    return np.array([json.loads(l)["erec"] for l in open(p)]) if p.exists() else None


def main():
    qas = {ds: [json.loads(l) for l in open(ROOT / f"data/bench/{ds}.jsonl")] for ds in DSN}
    T = {cl: np.array([cl in (q.get("all_classes") or []) for q in qas["hicbench"]]) for cl in ("T1", "T2")}
    L = ["# 최종 결과표 + HiChunk 직접 비교(공식 틀 ERec ×100)\n",
         "- 같은 질문·같은 예산(Llama 토큰)·같은 검색기(bge-m3, 문서별 상위 128). HiChunk는 공개 모델을 우리 환경에서 재현(transformers, 수식 동일 호환 수정).",
         "- 우리 최종안의 δ·ε은 Qasper 검증 분할에서 고른 값(HiCBench에는 옮겨 씀). 대괄호 = 우리 최종안 − 그 청커(95% 구간), 굵게 = 유의.\n"]
    for B in BUDGETS:
        L += [f"\n## 예산 {B}" + (" (공식)" if B == 4096 else " (보조)") + "\n",
              "| 청커 | Qasper(1,372) | 우리 − 이것 | HiCBench(1,200) | T1 | T2 | 우리 − 이것 |", "|---|---|---|---|---|---|---|"]
        ours = {ds: load("final_over", ds, B, OFF) for ds in DSN}
        idx = {ds: np.random.default_rng(0).integers(0, len(qas[ds]), size=(10000, len(qas[ds]))) for ds in DSN}

        def ci(ds, x):
            d = ours[ds] - x; bs = d[idx[ds]].mean(1); lo, hi = np.percentile(bs, [2.5, 97.5])
            s = f"{100 * d.mean():+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"
            return f"**{s}**" if lo > 0 or hi < 0 else s
        for name, lab, base in NAMES:
            q, h = load(name, "qasper", B, base), load(name, "hicbench", B, base)
            cq = "" if name == "final_over" or q is None else ci("qasper", q)
            ch = "" if name == "final_over" or h is None else ci("hicbench", h)
            fq = f"{100 * q.mean():.1f}" if q is not None else "–"
            fh = (f"{100 * h.mean():.1f} | {100 * h[T['T1']].mean():.1f} | {100 * h[T['T2']].mean():.1f}" if h is not None else "– | – | –")
            L.append(f"| {lab} | {fq} | {cq} | {fh} | {ch} |")
    L += ["\n## 원 논문 수치(인용, Llama-3.1-8B 행, ERec@4,096)\n",
          "| 청커 | Qasper | HiCBench T1 | T2 |", "|---|---|---|---|",
          "| 고정 200 | 84.1 | 74.8 | 74.6 |", "| semantic | 82.1 | 72.1 | 73.5 |", "| LumberChunker | 87.1 | 76.6 | 76.1 |",
          "| HiChunk HC200 | 86.2 | 78.5 | 78.8 |", "| HiChunk + Auto-Merge | 87.5 | 81.6 | 81.0 |",
          "\n## HiCBench 데이터별 튜닝 판(20편 튜닝 / 110편 평가, 평균만, final_table.md)\n",
          "HiCBench 110편 우리 최종안: 4k 81.2(T1 83.1, T2 79.0), 2k 61.7, 1k 40.0."]
    (HC / "compare_final.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
