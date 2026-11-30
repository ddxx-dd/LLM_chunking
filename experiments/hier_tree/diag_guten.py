"""GutenQA 약한 칸 진단(2026-11-23): 칸 평균 우선순위(bf) vs recursive, 정답 기준."""
import json, pickle, sys, heapq, collections
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree"): sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)

def main():
    from bench import data as D
    from bench.hichunk_official import normalize_answer as NA
    from common.models import load_embedder, make_encode
    from rag import chunks as C
    D.NAMES = tuple(D.NAMES) + ("gutenqa25",); D.ERE_BRANCH["gutenqa25"] = "HiCBench"
    o = pickle.loads((HERE / "cache/imp_forest_gutenqa25_round200.pkl").read_bytes()); f, texts = o["f"], o["texts"]; nodes = f.nodes
    _, qas_all = D.load("gutenqa25"); qas = [q for q in qas_all if q["_id"] in set(f.leaves_of)]
    memo = C.memo_encode(make_encode(load_embedder())); Q = np.asarray(memo([q["input"].lower() for q in qas]), np.float32)
    ltok = np.array([nodes[i]["tok"] for i in range(f.n)], float); fx = lambda s: NA(s.replace(". ", "."))  # noqa: E731
    g = json.loads((HERE / "out/improve/gates_gutenqa25_round200.json").read_text())
    rc = json.loads((HERE / "out/bench2/gutenqa25_recursive.json").read_text())
    ev_tok, n_evl, best, frac_whole = [], [], [], []
    for k, q in enumerate(qas):
        lv = f.leaves_of[q["_id"]]; qv = Q[k]; s = np.full(len(nodes), -9.0); s[lv] = f.E[lv] @ qv
        evs = [fx(e.lstrip("# ")) for e in q["evidences"] if e.strip()]
        inleaf = [any(e and e in fx(texts[i]) for i in lv) for e in evs]                       # 근거 문장이 잎 하나에 통째로 들어 있나
        evl = [i for i in lv if any(e and e in fx(texts[i]) for e in evs)]
        order = sorted(lv, key=lambda i: -s[i]); rk = {l: r for r, l in enumerate(order)}
        ev_tok.append(sum(len(e.split()) for e in evs)); n_evl.append(len(evl)); best.append(min([rk[i] for i in evl], default=999)); frac_whole.append(np.mean(inleaf) if evs else 0)
    ev_tok, n_evl, best, frac_whole = map(np.array, (ev_tok, n_evl, best, frac_whole))
    print(f"질문 {len(qas)}개: 근거 문장 수 중앙 {np.median([len([e for e in q['evidences'] if e.strip()]) for q in qas]):.0f}, 근거 단어 수 중앙 {np.median(ev_tok):.0f}")
    print(f"근거 문장이 우리 잎 하나에 통째로 든 비율 평균 {100*frac_whole.mean():.0f}%, 근거가 걸친 잎 수 중앙 {np.median(n_evl):.0f}, 첫 근거 잎 순위(잎 유사도) 중앙 {np.median(best):.0f}")
    for B in ("2048", "1024"):
        ours = np.array(g["p433_bf"][B]); rec = np.array(rc[B]); lose = rec - ours >= 0.2; win = ours - rec >= 0.2
        print(f"\n[{B}] recursive에 진 질문 {lose.sum()} / 이긴 질문 {win.sum()} / 전체 {len(ours)}")
        for nm, m in (("진 질문", lose), ("이긴 질문", win), ("전체", np.ones(len(ours), bool))):
            print(f"   {nm}: 근거 걸친 잎 수 중앙 {np.median(n_evl[m]):.0f}, 근거 통째 비율 {100*frac_whole[m].mean():.0f}%, 첫 근거 잎 순위 중앙 {np.median(best[m]):.0f}, 근거 단어 중앙 {np.median(ev_tok[m]):.0f}")

if __name__ == "__main__":
    main()
