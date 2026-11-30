"""근거 청크는 왜 질문과 안 닮았나(2026-11-25): 우리 잎 / HiChunk HC200 / 고정 200을 같은 기준으로. HiCBench 평가 질문(우리 결과 파일 순서). 출력만."""
import json, pickle, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree", "experiments/hichunk"): sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)

def main():
    from bench import data as D, chunkers as CH
    from bench.hichunk_official import normalize_answer as NA
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode, make_token_counter
    from rag import chunks as C
    import hc_eval as HE
    from official import splitter as SP
    fx = lambda s: NA(s.replace(". ", "."))  # noqa: E731
    memo = C.memo_encode(make_encode(load_embedder())); count = make_token_counter()
    docs0, qas_all = D.load("hicbench")
    qd = json.loads((HERE / "out/improve/full_hicbenchP_round200e8.json").read_text())["_q_doc"]; use = sorted(set(qd))
    qas = [q for q in qas_all if q["_id"] in set(use)]; assert [q["_id"] for q in qas] == qd
    Q = np.asarray(memo([q["input"].lower() for q in qas]), np.float32)
    chunks = {}
    o = pickle.loads((HERE / "cache/imp_forest_hicbenchP_round200e8.pkl").read_bytes()); f, texts = o["f"], o["texts"]
    chunks["우리 현재 잎"] = {d: [texts[i] for i in f.leaves_of[d]] for d in use}
    bge = AutoTokenizer.from_pretrained("BAAI/bge-m3"); recs = {json.loads(l)["doc"]: json.loads(l) for l in open(ROOT / "experiments/hichunk/out/splits_hicbench.jsonl")}
    hc = {}
    for d in use:
        sp = [[c, int(l)] for c, l in recs[d]["splits"] if c.strip()]; sp = HE.merge_max_level(sp, 10); sp = SP.merge_over_chunk(sp, bge, 200)
        _, ch = SP.build_hi_tree(sp, {"_id": d}, [], 0, len(sp), 1, 200, "hicbench"); hc[d] = [(c["title"] + " " + c["text"]).strip() for c in ch]
    chunks["HiChunk HC200"] = hc
    texts_all = pickle.loads((HERE / "cache/hicbenchS_units.pkl").read_bytes())[0]
    c200 = CH.chunk_docs("C200", None, {d: texts_all[d] for d in use}, {}, count, memo); chunks["고정 200"] = {d: [c["text"] for c in c200[d]] for d in use}
    print("| 청커 | 문서당 청크 | 근거 청크 수(평균) | 근거 청크 중 '중앙값보다 덜 닮음' | 근거 청크 중 상위 10% 안 | 근거 청크 순위(백분위 중앙) | 첫 근거 청크 순위(중앙) |")
    print("|---|---|---|---|---|---|---|")
    ex = None
    for nm, C_ in chunks.items():
        E = {d: np.asarray(memo([t.lower() for t in C_[d]]), np.float32) for d in use}; F = {d: [fx(t) for t in C_[d]] for d in use}
        below, top10, pct, first, nev = [], [], [], [], []
        for k, q in enumerate(qas):
            d = q["_id"]; s = E[d] @ Q[k]; n = len(s); med = np.median(s); order = np.argsort(-s); rk = np.empty(n, int); rk[order] = np.arange(n)
            evs = [fx(e.lstrip("# ")) for e in q["evidences"] if e.strip()]
            evc = [i for i in range(n) if any(e and (e in F[d][i] or (len(F[d][i]) > 20 and F[d][i] in e)) for e in evs)]
            if not evc: continue
            nev.append(len(evc)); first.append(min(rk[evc]))
            for i in evc:
                below.append(s[i] < med); top10.append(rk[i] < max(1, n * 0.1)); pct.append(100 * rk[i] / n)
            if nm == "우리 현재 잎" and ex is None and len(evc) >= 6:
                ex = (q, [(int(rk[i]), n, float(s[i]), C_[d][i][:110]) for i in sorted(evc, key=lambda i: rk[i])])
        print(f"| {nm} | {np.mean([len(C_[d]) for d in use]):.0f} | {np.mean(nev):.1f} | {100*np.mean(below):.0f}% | {100*np.mean(top10):.0f}% | {np.median(pct):.0f}% | {np.median(first):.0f} |")
    q, rows = ex
    print(f"\n예시 질문: {q['input'][:200]}")
    for r, n, s, t in rows[:3] + [("…",) * 4] + rows[-3:] if len(rows) > 6 else rows:
        print("   ", "…" if r == "…" else f"순위 {r + 1}/{n} 유사도 {s:.2f} | {' '.join(t.split())}")

if __name__ == "__main__":
    main()
