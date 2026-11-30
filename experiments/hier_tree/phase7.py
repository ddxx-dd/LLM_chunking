"""7단계 진단(2026-11-19): 같은 트리(가장 단순한 형태 = 코사인 kNN 그래프 + 순서 제약 구조 엔트로피 재귀 분할, 제목 없음)에서
질문 시점 규칙만 바꿔 본다: 우리 올라가기(δ 0.01) 대 HiChunk Auto-Merge(공식 retrieval_algo.tree_chunk_retrieval_auto_merge를 우리 숲에 그대로 옮김).
Auto-Merge 규칙(공식 코드): 잎을 순위대로 담고, 담을 때마다 부모 p에 대해
  ① 같은 부모 아래 담긴 칸 ≥ 2  ② 그 칸들의 글자 수 ≥ (현재 문맥 토큰/T)·len(p)/3 + len(p)/3  ③ p에서 아직 안 담긴 토큰 ≤ 남은 예산
  이면 p로 바꾸고 위로 반복. 문맥 = 담긴 칸들의 잎 글을 '\n'(칸 안)·'\n\n'(칸 사이)으로 이어 붙여 예산에서 자름.
결과 out/p7.json, out/p7.md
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
import phase2 as P2  # noqa: E402

OUT, CACHE = P2.OUT, P2.CACHE
log = K.log


def auto_merge(f, ltx, order, tok, T):
    par = [nd["parent"] for nd in f.nodes]
    kids = {}
    for v, p in enumerate(par):
        if p is not None:
            kids.setdefault(p, []).append(v)
    chars = np.array([len(x) for x in ltx]); cc = np.concatenate([[0], np.cumsum(chars)])
    span = lambda v: (f.nodes[v]["lo"], f.nodes[v]["hi"])  # noqa: E731
    def ctx_of(sel):
        return "\n\n".join("\n".join(ltx[i] for i in range(span(v)[0], span(v)[1] + 1)) for v in sel)
    ntok = lambda s: len(tok.encode(s, add_special_tokens=False))  # noqa: E731
    sel = []; ctx = ""
    for leaf in order:
        lo, hi = span(leaf)
        if any(span(v)[0] <= lo and hi <= span(v)[1] for v in sel):
            continue
        p0 = par[leaf]
        if p0 is not None and len(kids.get(p0, [])) == 1:
            leaf = p0
        sel.append(leaf); node = leaf; p = par[node]
        while p is not None:
            same = [v for v in sel if par[v] == p]
            plo, phi = span(p); pch = cc[phi + 1] - cc[plo]
            cur = ntok(ctx)
            c1 = sum(cc[span(v)[1] + 1] - cc[span(v)[0]] for v in same) >= cur / T * pch / 3 + pch / 3
            c2 = len(same) >= 2
            had = ntok("\n".join(ltx[i] for v in sel for i in range(span(v)[0], span(v)[1] + 1) if plo <= i <= phi))
            ptok = ntok("\n".join(ltx[i] for i in range(plo, phi + 1)))
            c3 = (ptok - had) <= T - cur
            if not (c1 and c2 and c3):
                break
            sel[sel.index(same[0])] = p
            sel = [v for v in sel if v == p or not (plo <= span(v)[0] and span(v)[1] <= phi)]
            node, p = p, par[p]; ctx = ctx_of(sel)
            if ntok(ctx) >= T:
                break
        ctx = ctx_of(sel)
        if ntok(ctx) >= T:
            break
    ids = tok.encode(ctx, add_special_tokens=False)[:T]
    return tok.decode(ids, skip_special_tokens=True)


def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode, make_token_counter
    from rag import chunks as C, climb
    from bench import data as D, retrieval as BR
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    enc = make_encode(load_embedder()); count = make_token_counter(); memo = C.memo_encode(enc)
    res = {}
    for ds, budgets in (("hicbench", [4096, 2048, 1024]), ("qasper", [4096, 2048, 1024])):
        docs0, qas = D.load(ds)
        texts_all, gold, units = pickle.loads((CACHE / f"p2_{ds}_nohead.pkl").read_bytes())
        trees = {}
        for d in sorted(units):
            us, V, hl = units[d]
            if not us:
                continue
            V = V.astype(np.float64); S = P2.sims2(V, None, "raw"); tk = np.array([u["tok"] for u in us])
            trees[d] = (us, *P2.body_tree("sentropy", S, tk, V, None), tk)
        th, _ = K.match_theta([(n_, r_, t_) for _, n_, r_, t_ in trees.values()], P2.TARGET)
        per = {d: (us, *K.cut(nodes, root, tk, th)) for d, (us, nodes, root, tk) in trees.items()}
        f, ltx = K.make_forest(texts_all, per, memo, llama)
        Q = memo([q["input"].lower() for q in qas])
        orders = [climb.rank_in_doc(f, q["_id"], Q[i].astype(np.float32), 128) for i, q in enumerate(qas)]
        for B in budgets:
            ours = np.array(BR.erec(ds, qas, BR.climb_contexts(f, ltx, texts_all, qas, Q, P2.DELTA, None, llama, B)[0]))
            am = np.array(BR.erec(ds, qas, [auto_merge(f, ltx, o, llama, B) for o in orders]))
            np.save(OUT / f"erec7_{ds}_ours_{B}.npy", ours); np.save(OUT / f"erec7_{ds}_am_{B}.npy", am)
            r = {"ours": 100 * float(ours.mean()), "am": 100 * float(am.mean())}
            if ds == "hicbench":
                for cl in ("T1", "T2"):
                    m = np.array([cl in (q.get("all_classes") or []) for q in qas])
                    r[f"ours_{cl}"] = 100 * float(ours[m].mean()); r[f"am_{cl}"] = 100 * float(am[m].mean())
            res[f"{ds}@{B}"] = r; log(f"{ds} @{B}: {r}")
            (OUT / "p7.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    log("ALLDONE")


if __name__ == "__main__":
    main()
