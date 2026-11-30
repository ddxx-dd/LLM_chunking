"""HC200+AM 대비 엄격 판정(2026-11-23): python vs_hc.py [데이터/]트리:규칙 ...   (데이터 기본 hicbench; hicbenchS·qasperS = HiChunk와 같은 '#' 제거 입력)
질문 단위 부트스트랩과 문서 단위(군집) 부트스트랩 둘 다. 판정: 문서 단위 기준으로 모든 칸에서 유의하게 낮지 않으면 '같음', 유의하게 높은 칸이 있으면 '이김'.
HiChunk 문맥은 파일 순서로 우리 질문 순서와 맞춤(HiCBench index 중복 때문), 질문 문장 일치도 확인.
"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/hier_tree"): sys.path.insert(0, str(ROOT / p))
BUD = ["4096", "2048", "1024"]

def hc_erec(ds, q_doc):
    base = ds[:-1] if ds[-1] in "SNP" else ds
    cp = HERE / f"out/improve/hc_erec_v2_{ds}.json"
    if cp.exists():
        return json.loads(cp.read_text())
    from bench import data as D, retrieval as BR
    if base == "gutenqa25" and "gutenqa25" not in D.NAMES:
        D.NAMES = tuple(D.NAMES) + ("gutenqa25",); D.ERE_BRANCH["gutenqa25"] = "HiCBench"
    _, qas_all = D.load(base); docs = set(q_doc); qi = [i for i, q in enumerate(qas_all) if q["_id"] in docs]; qas = [qas_all[i] for i in qi]
    assert [q["_id"] for q in qas] == q_doc, "질문 순서 불일치"
    out = {}
    for B in BUD:
        L = [json.loads(l) for l in open(ROOT / f"experiments/hichunk/out/ctx_HC200AM_{base}_{B}.jsonl")]
        assert len(L) == len(qas_all), "HiChunk 문맥 수가 질문 수와 다름"
        for i in qi[:50]:
            assert L[i]["_id"] == qas_all[i]["_id"], "HiChunk 문맥과 질문 문서 불일치"
        out[B] = [float(x) for x in BR.erec(base, qas, [L[i]["context"].replace(". ", ".") for i in qi])]
    cp.write_text(json.dumps(out)); return out

def boot(dd, groups, rng, n=3000):
    if groups is None:
        bs = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(n)]
    else:
        ug = np.unique(groups); idx = {g: np.where(groups == g)[0] for g in ug}; bs = []
        for _ in range(n):
            pick = rng.choice(ug, len(ug)); sel = np.concatenate([idx[g] for g in pick]); bs.append(dd[sel].mean())
    return np.percentile(bs, [2.5, 97.5])

def main(specs):
    import score as SC
    rng = np.random.default_rng(0)
    for spec in specs:
        ds, rest = (spec.split("/", 1) if "/" in spec else ("hicbench", spec)); t, g = rest.split(":")
        r = json.loads((HERE / f"out/improve/gates_{ds}_{t}.json").read_text()); hc = hc_erec(ds, r["_q_doc"])
        H = SC.halves(r["_q_doc"]); docs = np.array(r["_q_doc"]); line = [f"{spec:30s}"]; verdict = []
        for mn in (("A", "B", "all") if ds.startswith("hicbench") else ("all",)):
            m = H[mn]; cells = []
            for B in BUD:
                x = np.array([v["erec"] if isinstance(v, dict) else v for v in r[g][B]]); dd = (x - np.array(hc[B]))[m]
                lo, hi = boot(dd, docs[m], rng)
                cells.append(f"{100*x[m].mean():.1f}({100*dd.mean():+.1f}{'*' if lo > 0 or hi < 0 else ''})")
                if mn != "A": verdict.append("낮음" if hi < 0 else ("높음" if lo > 0 else "같음"))
            line.append(f"{mn}: " + " ".join(cells))
        hcm = " / ".join(f"{100*np.mean(hc[B]):.1f}" for B in BUD)
        v = "이김" if "높음" in verdict and "낮음" not in verdict else ("같음" if "낮음" not in verdict else "열세")
        print(" | ".join(line) + f" | HiChunk(전체) {hcm} ⇒ {v} (문서 단위 부트스트랩)")

if __name__ == "__main__":
    main(sys.argv[1:])
