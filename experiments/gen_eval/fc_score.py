"""Fact-Cov 집계(2026-11-26): 표본 400문항, 청커 4종, 예산 4k·1k.
전체 Fact-Cov = Σ맞은 사실 / Σ사실 ×100(공식 의도). 유의성 = 질문별 (맞은 사실 수 − 기준) / 평균 사실 수 로 비율 차이를 문서 단위 부트스트랩.
해석 실패(attributed=None)는 따로 세고, 비교는 모든 청커에서 판정된 질문만."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments/hier_tree"), str(HERE)]
import gen, vs_hc as VH
NAMES = {"round": "현재 최종안", "hc": "HiChunk+AM", "c200": "고정 200", "rec": "recursive"}
qas = gen.questions("hicbench"); rng = np.random.default_rng(0)
for B in ("4096", "1024"):
    suf = "" if B == "4096" else "_b1024"; R = {}
    for nm in NAMES:
        p = HERE / "out" / f"fc_hicbench_{nm}{suf}.jsonl"
        if p.exists(): R[nm] = {json.loads(l)["k"]: json.loads(l)["attributed"] for l in open(p)}
    if "round" not in R: continue
    fail = {nm: sum(v is None for v in r.values()) for nm, r in R.items()}
    ks = sorted(set.intersection(*[{k for k, v in r.items() if v is not None} for r in R.values()]))
    nf = np.array([len(qas[k]["facts"]) for k in ks], float); docs = np.array([qas[k]["_id"] for k in ks])
    hit = {nm: np.array([sum(R[nm][k]) for k in ks], float) for nm in R}
    print(f"\n### 예산 {B}: 비교 질문 {len(ks)}개, 해석 실패 {fail}")
    print("| 청커 | Fact-Cov | 현재 최종안 대비 | HiChunk+AM 대비 |\n|---|---|---|---|")
    for nm in R:
        fc = 100 * hit[nm].sum() / nf.sum(); c = []
        for b in ("round", "hc"):
            if b not in R or nm == b: c.append("–"); continue
            d = (hit[nm] - hit[b]) / nf.mean(); lo, hi = VH.boot(d, docs, rng); c.append(f"{100 * d.mean():+.1f}{'*' if lo > 0 or hi < 0 else ''}")
        print(f"| {NAMES[nm]} | {fc:.1f} | {c[0]} | {c[1]} |")
