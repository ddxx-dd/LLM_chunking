"""20단계(2026-11-19): 올라가서 구역 찾고, 구역 안에서 위→아래로 채우기(목차 트리 고정).
  region{δr}: 잎에서 올라가며 cos(칸) ≥ cos(잎) − δr 인 가장 높은 칸 = 구역(크기 무관).
              구역이 남은 예산에 들면 통째로. 아니면 구역 안 하위 칸들을 칸 벡터 코사인 순(최우선 큐)으로 꺼내 들어가면 통째로, 안 들어가면 그 자식들을 큐에 넣음.
              잎 단위까지 내려가도 안 들어가면 건너뜀. 구역을 다 보거나 예산이 차면 다음 순위 잎.
  비교: mean(지금 최선, 잎 평균 0.05), region0.03 / region0.05 / region0.08
HiCBench 평가 110편 / GutenQA 25권, 공정 채점. 결과 out/p20_<데이터셋>.json
"""
import heapq
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments/candidates")); sys.path.insert(0, str(HERE))
sys.setrecursionlimit(100000)
import cands as K  # noqa: E402
import phase14 as P14  # noqa: E402
import phase18 as P18  # noqa: E402
import phase2 as P2  # noqa: E402

OUT = P2.OUT
log = K.log


def select_region(f, kids, order, qv, budget, dr):
    nodes = f.nodes; cosv = {}
    c = lambda v: cosv.setdefault(v, float(f.E[v] @ qv) if f.ok[v] else -9.0)  # noqa: E731
    items, used, covered = [], 0, set()
    def free(v):
        return not any(i in covered for i in range(nodes[v]["lo"], nodes[v]["hi"] + 1))
    for leaf in order:
        if used >= budget:
            break
        if leaf in covered:
            continue
        cur = leaf
        while nodes[cur]["parent"] is not None and c(nodes[cur]["parent"]) >= c(leaf) - dr:
            cur = nodes[cur]["parent"]
        heap = [(-c(cur), cur)]
        while heap and used < budget:
            _, v = heapq.heappop(heap)
            if not free(v):
                if v >= f.n:                               # 일부가 이미 담김 → 자식으로
                    for k in kids.get(v, []):
                        heapq.heappush(heap, (-c(k) if f.ok[k] else 9.0, k))
                continue
            if used + nodes[v]["tok"] <= budget:
                items.append(v); used += nodes[v]["tok"]; covered |= set(range(nodes[v]["lo"], nodes[v]["hi"] + 1))
            elif v >= f.n:
                for k in kids.get(v, []):
                    heapq.heappush(heap, (-c(k) if f.ok[k] else 9.0, k))
    return items, None


def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode, make_token_counter
    from rag import chunks as C, climb
    from bench import data as D, retrieval as BR
    ds = sys.argv[1]
    if ds == "gutenqa25":
        D.NAMES = tuple(D.NAMES) + ("gutenqa25",); D.ERE_BRANCH["gutenqa25"] = "HiCBench"
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    enc = make_encode(load_embedder()); count = make_token_counter(); memo = C.memo_encode(enc)
    docs, qas_all = D.load(ds)
    if ds == "hicbench":
        texts_all, gold, units = pickle.loads((P2.CACHE / "p2_hicbench_nohead.pkl").read_bytes())
        alld = sorted(d for d in units if units[d][0]); dev = sorted(units)[::6][:20]; use = [d for d in alld if d not in dev]
        U = {d: (units[d][0], units[d][1].astype(np.float64), np.array([u["tok"] for u in units[d][0]])) for d in use}
    else:
        texts_all = docs; use = sorted(docs); U = {}
        for d in use:
            us, _ = K.doc_units(docs[d], {"headings": [], "tables": []}, count)
            U[d] = (us, K.unit_vecs(us, memo).astype(np.float64), np.array([u["tok"] for u in us]))
    f, texts, _, _ = P14.make(U, use, "toc", memo, llama, texts_all)
    # 칸 벡터가 없는 큰 칸(4,096토큰 초과)도 구역 판단에 쓰도록 임베딩(앞 8,192토큰까지)
    miss = [v for v in range(f.n, len(f.nodes)) if not f.ok[v]]
    if miss:
        X = np.asarray(memo([texts_all[f.docs[f.nodes[v]["lo"]]][f.starts[f.nodes[v]["lo"]]:f.ends[f.nodes[v]["hi"]]].lower() for v in miss]), np.float32)
        f.E[miss] = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12); f.ok[miss] = True
    kids = {}
    for v, nd in enumerate(f.nodes):
        if nd["parent"] is not None:
            kids.setdefault(nd["parent"], []).append(v)
    ltok = np.array([f.nodes[i]["tok"] for i in range(f.n)], float)
    qi = [i for i, q in enumerate(qas_all) if q["_id"] in set(use)]; qas = [qas_all[i] for i in qi]
    Q = memo([q["input"].lower() for q in qas])
    T = {cl: np.array([cl in (q.get("all_classes") or []) for q in qas]) for cl in ("T1", "T2")}
    tag = "hicbench" if ds == "hicbench" else "gutenqa25"
    rng = np.random.default_rng(0); res = {}
    for name in ("mean", "region0.03", "region0.05", "region0.08"):
        r = {}
        for B in P2.BUDGETS:
            ctx = []
            for k, q in enumerate(qas):
                qv = Q[k].astype(np.float32); order = climb.rank_in_doc(f, q["_id"], qv, 128)
                if name == "mean":
                    s_leaf = np.full(f.n, -9.0); ks = f.leaves_of[q["_id"]]; s_leaf[ks] = f.E[ks] @ qv
                    items, over = P18.select_rule(f, order, qv, B, "mean", s_leaf, ltok)
                else:
                    items, over = select_region(f, kids, order, qv, B, float(name[6:]))
                ctx.append(climb.render(f, texts_all, items, over, llama, B, texts))
            er = np.array(BR.erec(ds, qas, [c.replace(". ", ".") for c in ctx]))
            hl = [json.loads(l) for l in open(ROOT / f"experiments/hichunk/out/ctx_HC200AM_{tag}_{B}.jsonl")]
            hc = np.array(BR.erec(ds, qas, [hl[i]["context"].replace(". ", ".") for i in qi])); d_ = er - hc
            bs = d_[rng.integers(0, len(d_), (5000, len(d_)))].mean(1)
            r[f"@{B}"] = 100 * float(er.mean()); r[f"HC@{B}"] = 100 * float(hc.mean())
            r[f"diff@{B}"] = [100 * float(d_.mean()), 100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))]
            np.save(OUT / f"erec20_{ds}_{name}_{B}.npy", er)
            if ds == "hicbench" and B == 4096:
                for cl, m in T.items():
                    r[f"@4096_{cl}"] = 100 * float(er[m].mean())
        res[name] = r; (OUT / f"p20_{ds}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        log(f"{ds} {name}: " + " | ".join(f"{B}: {r[f'@{B}']:.1f} (HC {r[f'HC@{B}']:.1f}, 차 {r[f'diff@{B}'][0]:+.1f} [{r[f'diff@{B}'][1]:+.1f},{r[f'diff@{B}'][2]:+.1f}])" for B in P2.BUDGETS)
            + (f" | T1 {r['@4096_T1']:.1f} T2 {r['@4096_T2']:.1f}" if ds == "hicbench" else ""))
    log("ALLDONE")


if __name__ == "__main__":
    main()
