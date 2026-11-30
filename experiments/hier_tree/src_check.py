"""src 최종안(chunking.round_tree + rag.tree_select)이 실험판(round200e8 + p333_bfnr)과 같은지 대조(2026-11-30). 출력만.
① 문장 단위: src sentence_units == 실험 캐시 단위(위치·토큰)
② 트리: 캐시 단위 벡터로 src rounds+cut → 실험 숲의 잎 원문 위치·부모 구조와 같음
③ 숲: src build_forest로 다시 만든 숲 == 실험 숲(노드·토큰·임베딩 있음 표시, 임베딩 값 최대 차이)
④ 선택·문맥·ERec: 실험 숲 위에서 src 선택 → 모든 질문 × 예산 3개의 ERec이 실험 결과 파일과 같음
사용: python src_check.py 데이터(hicbenchP|gutenqa25P|qasperP) [--forest](③은 다시 임베딩하므로 선택)"""
import json, pickle, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree"): sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)


def main():
    ds = sys.argv[1]; base = ds[:-1]
    import grid as GR
    from bench import data as D, retrieval as BR
    from chunking import round_tree as RT
    from rag import tree_select as TS, climb
    from common.models import load_embedder, make_encode, make_token_counter
    from rag import chunks as C
    from transformers import AutoTokenizer
    GR.register(base); _, qas_all = D.load(base)
    count = make_token_counter(); llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    texts_all, U = pickle.loads((HERE / f"cache/{ds}_units.pkl").read_bytes())
    o = pickle.loads((HERE / f"cache/imp_forest_{ds}_round200e8.pkl").read_bytes()); f, ftexts = o["f"], o["texts"]; N = f.nodes
    docs = sorted(f.leaves_of); lang = "ko" if base == "allganize" else "en"
    # ① 단위
    bad = 0
    for d in docs:
        us = RT.sentence_units(texts_all[d], count, lang); ref = U[d][0]
        bad += not (len(us) == len(ref) and all(a["main"] == b["main"] and a["tok"] == b["tok"] for a, b in zip(us, ref)))
    print(f"① 문장 단위: 문서 {len(docs)}개 중 다른 문서 {bad}개")
    # ② 트리(캐시 단위 벡터 사용)
    bad = 0; per = {}
    for d in docs:
        us, V, tk = U[d]; nodes, root = RT.rounds(V, tk); lv, inner = RT.cut(nodes, root, tk); per[d] = (us, lv, inner)
        sp = [(us[a]["main"][0], us[b]["main"][1]) for a, b in lv]; ref = [(f.starts[i], f.ends[i]) for i in f.leaves_of[d]]
        bad += sp != ref
    print(f"② 트리 잎 위치: 다른 문서 {bad}개")
    # ③ 숲(다시 임베딩)
    if "--forest" in sys.argv:
        memo = C.memo_encode(make_encode(load_embedder()))
        g, gt = RT.build_forest({d: texts_all[d] for d in docs}, per, memo, count, llama)
        same_nodes = [(a["lo"], a["hi"], a["parent"], a["tok"], a["doc"]) for a in g.nodes] == [(a["lo"], a["hi"], a["parent"], a["tok"], a["doc"]) for a in N]
        need = set()
        for i in range(f.n):
            p_ = N[i]["parent"]
            if p_ is not None: need.add(p_); need.add(N[p_]["parent"])
        need.discard(None); need |= set(range(f.n))
        extra = [v for v in range(len(N)) if f.ok[v] and not g.ok[v]]; miss = [v for v in range(len(N)) if g.ok[v] and not f.ok[v]]
        both = g.ok & f.ok
        print(f"③ 숲: 노드 구조·토큰 같음 {same_nodes}, 잎 글 같음 {gt == ftexts}, 임베딩 있음 표시 차이: 실험판에만 {len(extra)}개(그중 부모·조부모 {sum(v in need for v in extra)}개), src에만 {len(miss)}개, "
              f"공통 임베딩 최대 차이 {float(np.abs(g.E[both] - f.E[both]).max()):.2e}")
    # ④ 선택·문맥·ERec
    qas = [q for q in qas_all if q["_id"] in set(docs)]
    memo = C.memo_encode(make_encode(load_embedder())) if "--forest" not in sys.argv else memo
    Q = np.asarray(memo([q["input"].lower() for q in qas]), np.float32)
    ref = json.loads((HERE / "out/improve" / f"full_{ds}_round200e8.json").read_text())["p333_bfnr"]
    name = "gutenqa25" if base == "gutenqa25" else base
    if base == "gutenqa25":
        D.ERE_BRANCH["gutenqa25"] = "HiCBench"
    mx, n = 0.0, 0
    for k, q in enumerate(qas):
        for B in (4096, 2048, 1024):
            ctx, _ = TS.retrieve(f, q["_id"], Q[k], B, texts_all, llama, ftexts)
            e = BR.erec(name, [q], [ctx.replace(". ", ".")])[0]; r = ref[str(B)][k]; r = r["erec"] if isinstance(r, dict) else r
            mx = max(mx, abs(e - r)); n += 1
    print(f"④ ERec: {n}건(질문 {len(qas)} × 예산 3) 실험 결과와 최대 차이 {mx:.2e}")
    if "--forest" in sys.argv:                                   # ⑤ src로 다시 만든 숲 위에서 끝까지(임베딩 fp16 배치 차이가 결과를 바꾸는지)
        diff, tot = 0, {B: [0.0, 0.0] for B in (4096, 2048, 1024)}
        for k, q in enumerate(qas):
            for B in (4096, 2048, 1024):
                ctx, _ = TS.retrieve(g, q["_id"], Q[k], B, texts_all, llama, gt)
                e = BR.erec(name, [q], [ctx.replace(". ", ".")])[0]; r = ref[str(B)][k]; r = r["erec"] if isinstance(r, dict) else r
                diff += abs(e - r) > 1e-9; tot[B][0] += e; tot[B][1] += r
        print(f"⑤ src 숲 끝까지: ERec이 달라진 건 {diff}/{n}, 평균 ERec(src / 실험) " + " | ".join(f"{B}: {100*a/len(qas):.2f} / {100*b/len(qas):.2f}" for B, (a, b) in tot.items()))


if __name__ == "__main__":
    main()
