"""16단계(2026-11-19): 평평한 트리 / 목차 트리 개선 — 잎 크기 × 올라가기 δ를 '공정 채점'으로 개발 20편에서 고르고, 평가 110편에서 HiChunk와 비교.
공정 채점: 모든 문맥(HiChunk 포함)에 context.replace('. ', '.') 적용 후 공식 ERec 식.
선택 규칙(미리 정함): 개발 20편에서 세 예산(4k·2k·1k) 공정 ERec 평균 최대.
결과 out/p16.json
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments/candidates")); sys.path.insert(0, str(HERE))
sys.setrecursionlimit(50000)
import cands as K  # noqa: E402
import phase10 as P10  # noqa: E402
import phase14 as P14  # noqa: E402
import phase2 as P2  # noqa: E402

OUT = P2.OUT
log = K.log
SIZES = [120, 150, 180]
DELTAS = [0.01, 0.02, 0.03, 0.05]


def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode, make_token_counter
    from rag import chunks as C
    from bench import data as D, retrieval as BR
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    enc = make_encode(load_embedder()); count = make_token_counter(); memo = C.memo_encode(enc)
    docs0, qas_all = D.load("hicbench")
    texts_all, gold, units = pickle.loads((P2.CACHE / "p2_hicbench_nohead.pkl").read_bytes())
    alld = sorted(d for d in units if units[d][0]); dev = sorted(units)[::6][:20]; ev = [d for d in alld if d not in dev]
    U = {d: (units[d][0], units[d][1].astype(np.float64), np.array([u["tok"] for u in units[d][0]])) for d in alld}
    kinds = sys.argv[1].split(",") if len(sys.argv) > 1 else ["flat", "toc"]
    rng = np.random.default_rng(0)
    HC = {B: [json.loads(l) for l in open(ROOT / f"experiments/hichunk/out/ctx_HC200AM_hicbench_{B}.jsonl")] for B in P2.BUDGETS}
    def run(docs, kind, size, deltas, with_hc):
        P10.TARGET = float(size)
        f, texts, struct, _ = P14.make(U, docs, kind, memo, llama, texts_all)
        qi = [i for i, q in enumerate(qas_all) if q["_id"] in set(docs)]; qas = [qas_all[i] for i in qi]
        Q = memo([q["input"].lower() for q in qas]); T = {cl: np.array([cl in (q.get("all_classes") or []) for q in qas]) for cl in ("T1", "T2")}
        out = {}
        for dl in deltas:
            r = {}
            for B in P2.BUDGETS:
                ctx = BR.climb_contexts(f, texts, texts_all, qas, Q, dl, None, llama, B)[0]
                er = np.array(BR.erec("hicbench", qas, [c.replace(". ", ".") for c in ctx])); r[f"@{B}"] = 100 * float(er.mean())
                if with_hc:
                    hc = np.array(BR.erec("hicbench", qas, [HC[B][i]["context"].replace(". ", ".") for i in qi]))
                    d_ = er - hc; bs = d_[rng.integers(0, len(d_), (5000, len(d_)))].mean(1)
                    r[f"HC@{B}"] = 100 * float(hc.mean()); r[f"diff@{B}"] = [100 * float(d_.mean()), 100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))]
                    for cl, m in T.items():
                        r[f"@{B}_{cl}"] = 100 * float(er[m].mean()); r[f"HC@{B}_{cl}"] = 100 * float(hc[m].mean())
                    doms = sorted({q["_id"].split("_")[1] for q in qas})
                    for dm in doms:
                        m = np.array([q["_id"].split("_")[1] == dm for q in qas]); r[f"@{B}_{dm}"] = 100 * float(er[m].mean()); r[f"HC@{B}_{dm}"] = 100 * float(hc[m].mean())
            out[dl] = r
        return out
    res = {}
    for kind in kinds:
        grid = {}
        for size in SIZES:
            o = run(dev, kind, size, DELTAS, False)
            for dl, r in o.items():
                grid[(size, dl)] = r; log(f"[개발] {kind} 잎 {size} δ {dl}: 4k {r['@4096']:.1f} 2k {r['@2048']:.1f} 1k {r['@1024']:.1f}")
        best = max(grid, key=lambda k: np.mean([grid[k][f"@{B}"] for B in P2.BUDGETS]))
        log(f"[개발] {kind} 선택: 잎 {best[0]}, δ {best[1]}")
        r = run(ev, kind, best[0], [best[1]], True)[best[1]]
        res[kind] = {"size": best[0], "delta": best[1], "dev_grid": {f"{k[0]}_{k[1]}": v for k, v in grid.items()}, "eval": r}
        (OUT / f"p16_{"_".join(kinds)}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        log(f"[평가 110편] {kind}: " + " | ".join(f"{B}: {r[f'@{B}']:.1f} vs HC {r[f'HC@{B}']:.1f} 차 {r[f'diff@{B}'][0]:+.1f} [{r[f'diff@{B}'][1]:+.1f},{r[f'diff@{B}'][2]:+.1f}]" for B in P2.BUDGETS))
    log("ALLDONE")


if __name__ == "__main__":
    main()
