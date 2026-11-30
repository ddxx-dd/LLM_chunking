"""15단계(2026-11-19): GutenQA 25권(구조 없는 긴 소설) — HiChunk와 같은 조건(공식 eval.py: GutenQA = 근거 목록 ERec, 검색 예산, bge-m3, 문서별 검색).
책: 100권 중 번호 순 4권마다 1권(guten00, 04, …, 96), 질문 750개(책마다 30개, 근거 = LumberChunker 'Chunk Must Contain' 그대로).
우리: toc / hyb1024 / hyb<균형점>(14단계에서 고른 값) / flat — 잎 평균 180, 50토큰 미만 합치기, 잎에서 올라가기(δ 0.01).
HiChunk: hc_eval.py(공식 HC200·Auto-Merge)로 만든 ctx_HC200AM_gutenqa25_<B>.jsonl.
추가 지표: 장 경계(원문 'CHAPTER …' 줄) 대비 첫 분할·모든 칸 경계 F1(±1 문단), 트리 깊이, 만드는 시간. 결과 out/p15.json
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments/candidates")); sys.path.insert(0, str(HERE))
sys.setrecursionlimit(100000)
import cands as K  # noqa: E402
import phase14 as P14  # noqa: E402
import phase2 as P2  # noqa: E402
import semtoc2 as S2  # noqa: E402

OUT = P2.OUT
log = K.log
CHAP = re.compile(r"^(CHAPTER|Chapter|BOOK|Book|PART|Part)\b[^\n]{0,60}$", re.M)


def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode, make_token_counter
    from rag import chunks as C
    from bench import data as D, retrieval as BR
    D.NAMES = tuple(D.NAMES) + ("gutenqa25",); D.ERE_BRANCH["gutenqa25"] = "HiCBench"
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    enc = make_encode(load_embedder()); count = make_token_counter(); memo = C.memo_encode(enc)
    docs, qas = D.load("gutenqa25")
    best = json.loads((OUT / "p14.json").read_text()).get("best_switch", 1024)
    t0 = time.time(); U = {}
    for d in sorted(docs):
        us, _ = K.doc_units(docs[d], {"headings": [], "tables": []}, count)
        U[d] = (us, K.unit_vecs(us, memo).astype(np.float64), np.array([u["tok"] for u in us]))
    log(f"단위: 책 {len(U)}, 문단 {sum(len(u[0]) for u in U.values()):,}, 최대 {max(len(u[0]) for u in U.values()):,} ({time.time() - t0:.0f}s)")
    Q = memo([q["input"].lower() for q in qas]); keep = np.array([not q.get("excluded") for q in qas])
    chap = {}
    for d, (us, _, _) in U.items():
        st = {u["main"][0]: i for i, u in enumerate(us)}
        chap[d] = sorted(st[m.start()] for m in CHAP.finditer(docs[d]) if m.start() in st)
    rp = OUT / "p15_fair.json"; res = json.loads(rp.read_text()) if rp.exists() else {}
    rng = np.random.default_rng(0)
    for kind in ["toc", "hyb1024"] + ([f"hyb{best}"] if best != 1024 else []) + ["flat"]:
        if kind in res:
            continue
        f, texts, struct, bs = P14.make(U, sorted(U), kind, memo, llama, docs)
        r = {"build_s_per_doc": bs, "leaves": f.n, "inner": len(f.nodes) - f.n}
        acc_t, acc_a, dep = np.zeros(4), np.zeros(4), []
        for d, (tn, root) in struct.items():
            bounds = sorted({nd["lo"] for nd in tn if nd["lo"] > 0}); tops = [tn[k]["lo"] for k in tn[root]["kids"] if tn[k]["lo"] > 0]
            acc_t += S2.prf(tops, chap[d], 1); acc_a += S2.prf(bounds, chap[d], 1)
        f1 = lambda a: 200 * (a[0] / max(a[1], 1)) * (a[3] / max(a[2], 1)) / max(a[0] / max(a[1], 1) + a[3] / max(a[2], 1), 1e-9)  # noqa: E731
        r["chapter_F1_top_pm1"] = f1(acc_t); r["chapter_F1_all_pm1"] = f1(acc_a)
        for B in P2.BUDGETS:
            ctx = BR.climb_contexts(f, texts, docs, qas, Q, 0.01, None, llama, B)[0]
            r[f"official@{B}"] = 100 * float(np.mean(BR.erec("gutenqa25", qas, ctx)))
            er = np.array(BR.erec("gutenqa25", qas, [c.replace(". ", ".") for c in ctx]))      # 공정 채점
            np.save(OUT / f"erec15f_{kind}_{B}.npy", er); r[f"@{B}"] = 100 * float(er.mean()); r[f"@{B}_kept"] = 100 * float(er[keep].mean())
            hp = ROOT / f"experiments/hichunk/out/ctx_HC200AM_gutenqa25_{B}.jsonl"
            if hp.exists():
                hcl = [json.loads(l) for l in open(hp)]; r[f"HC_official@{B}"] = 100 * float(np.mean([x["erec"] for x in hcl]))
                hc = np.array(BR.erec("gutenqa25", qas, [x["context"].replace(". ", ".") for x in hcl])); d_ = er - hc
                bsm = d_[rng.integers(0, len(d_), (5000, len(d_)))].mean(1)
                r[f"HC@{B}"] = 100 * float(hc.mean()); r[f"HC@{B}_kept"] = 100 * float(hc[keep].mean())
                r[f"diff@{B}"] = [100 * float(d_.mean()), 100 * float(np.percentile(bsm, 2.5)), 100 * float(np.percentile(bsm, 97.5))]
        res[kind] = r; rp.write_text(json.dumps(res, ensure_ascii=False, indent=1))
        log(f"{kind}: " + ", ".join(f"{k} {v:.1f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
    log("ALLDONE")


if __name__ == "__main__":
    main()
