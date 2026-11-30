"""결과 점수표 출력(2026-11-20). improve.py가 만든 out/improve/gates_*.json, full_*.json을 읽어 ERec(×100)를 표로 보여 준다.
사용:
  python score.py                     # HiCBench 모든 트리 × 규칙, A 절반(고르기용) 세 예산 + 평균, 평균 높은 순
  python score.py --half B            # B 절반(보고용)으로
  python score.py --half all          # 전체 110편으로
  python score.py --gate m05          # 한 규칙만
  python score.py --full              # full_*.json(모든 지표: ERec·완전 회수·근거 적중·근거 밀도·F1), HiCBench B 절반 / GutenQA 전체
  python score.py --compare 트리A:규칙 트리B:규칙   # 두 설정 차이 + 95% 부트스트랩(HiCBench B 절반)
"""
import argparse
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "out/improve"
BUD = ["4096", "2048", "1024"]


def halves(q_doc):
    docs = sorted(set(q_doc)); par = {d: i % 2 for i, d in enumerate(docs)}
    a = np.array([par[d] == 0 for d in q_doc]); return {"A": a, "B": ~a, "all": np.ones(len(q_doc), bool)}


def val(x, key="erec"):
    return x[key] if isinstance(x, dict) else x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--half", default="A", choices=["A", "B", "all"]); ap.add_argument("--gate"); ap.add_argument("--full", action="store_true")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        res = {}
        for spec in a.compare:
            t, g = spec.split(":"); p = OUT / f"gates_hicbench_{t}.json"
            if not p.exists():
                p = OUT / f"full_hicbench_{t}.json"
            r = json.loads(p.read_text()); res[spec] = r
        r0 = res[a.compare[0]]; m = halves(r0["_q_doc"])["B"]; idx = np.where(m)[0]; rng = np.random.default_rng(0)
        print(f"{a.compare[0]} − {a.compare[1]} (HiCBench B 절반, 95% 부트스트랩)")
        for B in BUD:
            x = [np.array([val(v) for v in res[s][s.split(':')[1]][B]]) for s in a.compare]
            dd = (x[0] - x[1])[idx]; bs = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(5000)]
            print(f"  {B}: {100*x[0][idx].mean():.1f} vs {100*x[1][idx].mean():.1f}  차 {100*dd.mean():+.1f} [{100*np.percentile(bs, 2.5):+.1f}, {100*np.percentile(bs, 97.5):+.1f}]")
        return
    if a.full:
        for p in sorted(OUT.glob("full_*.json")):
            r = json.loads(p.read_text()); ds = p.stem.split("_")[1]; tree = p.stem.split("_", 2)[2]
            m = halves(r["_q_doc"])["B" if ds == "hicbench" else "all"]
            print(f"\n[{ds} / 트리 {tree}] ({'B 절반' if ds == 'hicbench' else '전체'})  ERec 4k/2k/1k | 완전 회수 | 근거 적중 | 근거 밀도 | F1 (모두 4k)")
            for g in [k for k in r if not k.startswith("_")]:
                e = [100 * np.mean(np.array([val(x) for x in r[g][B]])[m]) for B in BUD]
                o = {k: 100 * np.mean(np.array([val(x, k) for x in r[g]["4096"]])[m]) for k in ("full", "hit", "dens", "f1")}
                print(f"  {g:10s} {e[0]:.1f} / {e[1]:.1f} / {e[2]:.1f} | {o['full']:.1f} | {o['hit']:.1f} | {o['dens']:.1f} | {o['f1']:.1f}")
        return
    rows = []
    for p in sorted(OUT.glob("gates_hicbench_*.json")):
        tree = p.stem[len("gates_hicbench_"):]; r = json.loads(p.read_text()); m = halves(r["_q_doc"])[a.half]
        for g in [k for k in r if not k.startswith("_")]:
            if a.gate and g != a.gate:
                continue
            e = [100 * np.mean(np.array([val(x) for x in r[g][B]])[m]) for B in BUD]; rows.append((np.mean(e), tree, g, e))
    print(f"HiCBench {a.half} 절반, ERec ×100 (4k / 2k / 1k / 평균), 평균 높은 순")
    for s, t, g, e in sorted(rows, reverse=True):
        print(f"  {t:28s} {g:10s} {e[0]:5.1f} / {e[1]:5.1f} / {e[2]:5.1f} / {s:5.1f}")


if __name__ == "__main__":
    main()
