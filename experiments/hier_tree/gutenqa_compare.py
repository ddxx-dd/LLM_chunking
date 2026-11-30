"""GutenQA 비교 마무리: 우리 질문별 ERec(erec15_*) + HiChunk(ctx_HC200AM_gutenqa25_*) → 차이·95% 구간을 p15.json에 덧붙임."""
import json
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "experiments/hier_tree/out"
qas = [json.loads(l) for l in open(ROOT / "data/bench/gutenqa25.jsonl")]; keep = np.array([not q.get("excluded") for q in qas])
res = json.loads((OUT / "p15.json").read_text()); rng = np.random.default_rng(0)
for kind, r in res.items():
    for B in (4096, 2048, 1024):
        p = OUT / f"erec15_{kind}_{B}.npy"; hp = ROOT / f"experiments/hichunk/out/ctx_HC200AM_gutenqa25_{B}.jsonl"
        if not (p.exists() and hp.exists()):
            continue
        er = np.load(p); hc = np.array([json.loads(l)["erec"] for l in open(hp)]); d = er - hc
        bs = d[rng.integers(0, len(d), (5000, len(d)))].mean(1)
        r[f"HC@{B}"] = 100 * float(hc.mean()); r[f"HC@{B}_kept"] = 100 * float(hc[keep].mean())
        r[f"diff@{B}"] = [100 * float(d.mean()), 100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))]
(OUT / "p15.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
for k, r in res.items():
    print(k, {x: (round(v, 1) if isinstance(v, float) else [round(y, 1) for y in v] if isinstance(v, list) else v) for x, v in r.items() if "@" in x})
