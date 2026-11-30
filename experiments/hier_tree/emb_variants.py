"""찍기 후보(2026-11-25): 최종안 숲(round200e8, 문장 단위)에서 임베딩만 바꾼 숲을 저장. 트리·검색 규칙은 그대로.
 ctx1 = 잎 임베딩을 '부모 칸 첫 문장 + 잎 본문'으로(LLM 없는 contextual chunk, HiChunk의 제목+본문과 같은 발상)
 cen2a = 위 칸 임베딩 = 칸 안 잎 벡터의 토큰 가중 평균(MatRAG식 중심)
 med2b = 위 칸 임베딩 = 칸 안에서 중심에 가장 가까운 잎의 벡터(SVD-RAG식 대표)
사용: python emb_variants.py <ds P>   → cache/imp_forest_<ds>_{ctx1,cen2a,med2b}e8.pkl
"""
import copy, os, pickle, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree"): sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)

def main(ds):
    from preprocess.sentences import split
    from common.models import load_embedder, make_encode
    from rag import chunks as C
    memo = C.memo_encode(make_encode(load_embedder()))
    o = pickle.loads((HERE / f"cache/imp_forest_{ds}_round200e8.pkl").read_bytes()); f, texts = o["f"], o["texts"]; N = f.nodes; n = f.n
    lt = np.array([N[i]["tok"] for i in range(n)], float); lang = "ko" if ds.startswith("allganize") else "en"
    first = {}
    def first_sent(i):
        if i not in first:
            ss = split(texts[i], lang); first[i] = ss[0] if ss else texts[i][:200]
        return first[i]
    # 1) 잎 = 부모 첫 문장 + 잎 본문
    f1 = copy.copy(f); E1 = f.E.copy(); txt = []
    for i in range(n):
        p = N[i]["parent"]; head = first_sent(N[p]["lo"]) if p is not None and N[p]["parent"] is not None else ""
        txt.append((head + "\n" + texts[i]).strip() if head and N[p]["lo"] != i else texts[i])
    E1[:n] = np.asarray(memo([t.lower() for t in txt]), np.float32); f1.E = E1
    # 2a / 2b: 위 칸 = 잎 중심 / 대표 잎
    LE = f.E[:n]
    f2a = copy.copy(f); E2a = f.E.copy(); ok2 = f.ok.copy()
    f2b = copy.copy(f); E2b = f.E.copy()
    for v in range(n, len(N)):
        lo, hi = N[v]["lo"], N[v]["hi"]; w = lt[lo:hi + 1, None]; c = (LE[lo:hi + 1] * w).sum(0); c /= np.linalg.norm(c) + 1e-12
        E2a[v] = c; ok2[v] = True
        E2b[v] = LE[lo + int(np.argmax(LE[lo:hi + 1] @ c))]
    f2a.E, f2a.ok = E2a, ok2; f2b.E, f2b.ok = E2b, ok2.copy()
    for name, ff in (("ctx1e8", f1), ("cen2ae8", f2a), ("med2be8", f2b)):
        oo = dict(o); oo["f"] = ff; p = HERE / f"cache/imp_forest_{ds}_{name}.pkl"; tmp = p.with_suffix(".tmp"); tmp.write_bytes(pickle.dumps(oo)); os.replace(tmp, p)
        print(ds, name, "저장", flush=True)
    same = [i for i in range(n) if txt[i] == texts[i]]
    print(f"{ds}: 잎 {n:,}개 중 맥락이 붙은 잎 {n - len(same):,}개({100*(n-len(same))/n:.0f}%), 위 칸 {len(N) - n:,}개")

if __name__ == "__main__":
    main(sys.argv[1])
