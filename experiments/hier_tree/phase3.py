"""3단계 진단(2026-11-18): 잎은 후보 알고리즘, 위 칸은 기존 통합 계층(hierarchy.build_forest: 제목 뼈대 + 절 안 Ward 병합)으로 조립.
→ 제목 있는 판에서 후보가 81.6보다 낮았던 원인이 '잎(알고리즘)'인지 '조립 방식'인지 가른다. 제목 지운 판도 같은 조립으로 비교.
사용: python phase3.py <hicbench> <nohead|headed> <알고리즘:유사도,...>   결과 out/p3_<데이터셋>_<모드>.json/.md
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments/candidates")); sys.path.insert(0, str(HERE))
sys.setrecursionlimit(50000)
import cands as K  # noqa: E402
import nohead as N  # noqa: E402
import phase2 as P2  # noqa: E402

OUT, CACHE = P2.OUT, P2.CACHE
log = K.log


def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode, make_token_counter
    from rag import chunks as C
    from bench import data as D, retrieval as BR
    ds, mode = sys.argv[1], sys.argv[2]
    configs = [tuple(x.split(":")) for x in sys.argv[3].split(",")]
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    enc = make_encode(load_embedder()); count = make_token_counter(); memo = C.memo_encode(enc)
    docs0, qas = D.load(ds)
    texts_all, gold, units = pickle.loads((CACHE / f"p2_{ds}_{mode}.pkl").read_bytes())
    lexs = pickle.loads((CACHE / f"p2_{ds}_{mode}_lex.pkl").read_bytes()) if (CACHE / f"p2_{ds}_{mode}_lex.pkl").exists() else {}
    srecs = {d: (D.srec_of(t) if mode == "headed" else {"headings": [], "tables": []}) for d, t in texts_all.items()}
    rp = OUT / f"p3_{ds}_{mode}.json"
    res = json.loads(rp.read_text()) if rp.exists() else {}
    Q = memo([q["input"].lower() for q in qas])
    for algo, sk in configs:
        name = f"{algo}:{sk}"
        if "climb@1024" in res.get(name, {}):
            log(f"{name} 있음, 건너뜀"); continue
        t0 = time.time(); trees = {}
        for d in sorted(units):
            us, V, hl = units[d]
            if not us:
                continue
            S = P2.sims2(V.astype(np.float64), lexs.get(d), sk); tk = np.array([u["tok"] for u in us])
            nodes, root = (P2.headed_tree(algo, S, tk, V.astype(np.float64), hl, None) if mode == "headed"
                           else P2.body_tree(algo, S, tk, V.astype(np.float64), None))
            trees[d] = (us, nodes, root, tk)
        th, _ = K.match_theta([(n_, r_, t_) for _, n_, r_, t_ in trees.values()], P2.TARGET)
        leaves = {}
        for d, (us, nodes, root, tk) in trees.items():
            lv, _ = K.cut(nodes, root, tk, th); t = texts_all[d]
            leaves[d] = [{"start": us[a]["main"][0], "end": us[b]["main"][1], "text": t[us[a]["main"][0]:us[b]["main"][1]]} for a, b in lv]
        f, ltx = BR.build_structclimb(texts_all, srecs, leaves, memo, llama)
        lt = np.array(count(ltx))
        r = {"cut": int(th), "leaves": f.n, "inner": len(f.nodes) - f.n, "leaf_tok_mean": float(lt.mean()), "leaf_tok_median": float(np.median(lt)), "build_s": time.time() - t0}
        log(f"{ds} {mode} {name} (통합 계층 조립): 잎 {f.n:,}(평균 {lt.mean():.0f}·중앙 {np.median(lt):.0f}), 위 칸 {r['inner']:,}, {r['build_s']:.0f}s")
        chunks = {}
        for i in range(f.n):
            chunks.setdefault(f.docs[i], []).append({"text": ltx[i]})
        for B in P2.BUDGETS:
            r[f"flat@{B}"] = 100 * float(np.mean(BR.erec(ds, qas, BR.flat_contexts(chunks, qas, Q, memo, llama, B))))
            er = np.array(BR.erec(ds, qas, BR.climb_contexts(f, ltx, texts_all, qas, Q, P2.DELTA, None, llama, B)[0]))
            r[f"climb@{B}"] = 100 * float(er.mean()); np.save(OUT / f"erec3_{ds}_{mode}_{algo}_{sk}_{B}.npy", er)
        res[name] = r; rp.write_text(json.dumps(res, ensure_ascii=False, indent=1))
        log(f"{ds} {mode} {name}: " + ", ".join(f"{k} {v:.1f}" for k, v in r.items() if "@" in k))
    L = [f"# 3단계: 후보 잎 + 기존 통합 계층 조립, {ds} {mode} (ERec ×100)\n", "| 설정 | 잎 평균/중앙 | 위 칸 | 평면 4k/2k/1k | 올라가기 4k/2k/1k |", "|---|---|---|---|---|"]
    for k, r in res.items():
        if "climb@1024" in r:
            L.append(f"| {k} | {r['leaf_tok_mean']:.0f}/{r['leaf_tok_median']:.0f} | {r['inner']:,} | {r['flat@4096']:.1f}/{r['flat@2048']:.1f}/{r['flat@1024']:.1f} | "
                     f"**{r['climb@4096']:.1f}**/{r['climb@2048']:.1f}/{r['climb@1024']:.1f} |")
    (OUT / f"p3_{ds}_{mode}.md").write_text("\n".join(L), encoding="utf-8")
    log("ALLDONE")


if __name__ == "__main__":
    main()
