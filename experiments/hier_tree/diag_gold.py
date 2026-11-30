"""정답 기준 파이프라인 진단(2026-11-23): 최종안(round200 + 경로 p433 + m05). HiCBench 평가 110편, 예산 4k·2k.
정답 = QA 근거 문장(잎 글에서 위치 확인), 실제 목차(지운 제목). 단계별 '정답대로면 vs 실제'.
"""
import json, pickle, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree"): sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)

def main(tree="round200"):
    from bench import data as D
    from bench.hichunk_official import normalize_answer as NA
    from common.models import load_embedder, make_encode
    from rag import chunks as C
    import nohead as N, phase2 as P2
    o = pickle.loads((HERE / f"cache/imp_forest_hicbench_{tree}.pkl").read_bytes()); f, texts = o["f"], o["texts"]; nodes = f.nodes
    docs0, qas_all = D.load("hicbench"); qas = [q for q in qas_all if q["_id"] in set(f.leaves_of)]
    texts_all = pickle.loads((P2.CACHE / "p2_hicbench_nohead.pkl").read_bytes())[0]
    memo = C.memo_encode(make_encode(load_embedder())); Q = np.asarray(memo([q["input"].lower() for q in qas]), np.float32)
    ltok = np.array([nodes[i]["tok"] for i in range(f.n)], float); fx = lambda s: NA(s.replace(". ", "."))  # noqa: E731
    gold = {}
    for d in f.leaves_of:
        t = texts_all[d]; _, g = N.strip_heads(docs0[d]); g = sorted(g); L = len(t); secs = []
        for i, (a, _, l) in enumerate(g):
            e = next((g[j][0] for j in range(i + 1, len(g)) if g[j][2] <= l), L); secs.append((a, e))
        gold[d] = secs
    out = {B: [] for B in (4096, 2048)}
    for k, q in enumerate(qas):
        d = q["_id"]; lv = f.leaves_of[d]; qv = Q[k]; s = np.full(len(nodes), -9.0); s[lv] = f.E[lv] @ qv; cache = {}
        def nsc(v):
            if v not in cache:
                if v < f.n: cache[v] = s[v]
                elif f.ok[v]: cache[v] = float(f.E[v] @ qv)
                else:
                    lo, hi = nodes[v]["lo"], nodes[v]["hi"]; w = ltok[lo:hi + 1]; cache[v] = float((s[lo:hi + 1] * w).sum() / w.sum())
            return cache[v]
        def ps(v):
            p1 = nodes[v]["parent"]; p2 = nodes[p1]["parent"] if p1 is not None else None; ws, val = .4, .4 * nsc(v)
            if p1 is not None: ws += .3; val += .3 * nsc(p1)
            if p2 is not None: ws += .3; val += .3 * nsc(p2)
            return val / ws
        evs = [fx(e.lstrip("# ")) for e in q["evidences"] if e.strip()]
        ev_leaf = {j: [i for i in lv if e and e in fx(texts[i])] for j, e in enumerate(evs)}
        found = [j for j in ev_leaf if ev_leaf[j]]                         # 잎 하나 안에 통째로 들어 있는 근거 문장
        evl = sorted({i for j in found for i in ev_leaf[j]})
        order = sorted(lv, key=lambda i: -ps(i))[:128]; rank = {l: r for r, l in enumerate(order)}
        lca = None
        if evl:
            lca = evl[0]
            while not (nodes[lca]["lo"] <= evl[0] and evl[-1] <= nodes[lca]["hi"]): lca = nodes[lca]["parent"]
            a, b = f.starts[evl[0]], f.ends[evl[-1]]
            cand = [(e_ - s_, s_, e_) for s_, e_ in gold[d] if s_ <= a + 5 and b <= e_ + 5]
            gsec = min(cand) if cand else None
        for Bud in (4096, 2048):
            r = {"n_ev": len(evs), "n_found": len(found), "n_evl": len(evl)}
            if evl:
                # ① 오라클: 근거 잎만(근거 많은 순) 예산까지
                used, got = 0, set()
                for i in sorted(evl, key=lambda i: -sum(i in ev_leaf[j] for j in found) / ltok[i]):
                    if used + ltok[i] <= Bud: used += ltok[i]; got.add(i)
                r["oracle_leaf"] = sum(any(i in got for i in ev_leaf[j]) for j in found) / len(evs)
                r["ev_leaf_purity"] = float(np.mean([sum(len(evs[j]) for j in found if i in ev_leaf[j]) / max(len(fx(texts[i])), 1) for i in evl]))
                # ② 묶음
                r["lca_tok"] = nodes[lca]["tok"]; r["ev_span_tok"] = float(sum(ltok[min(evl):max(evl) + 1]))
                r["gold_tok"] = (gsec[0] / max(b - a, 1)) * r["ev_span_tok"] if gsec else np.nan   # 실제 절 크기(글자 비례로 토큰 환산)
                r["lca_fits"] = nodes[lca]["tok"] <= Bud
                # ③ 찍기
                r["best_rank"] = min(rank.get(i, 999) for i in evl)
            # ④⑤ 실제 선택 추적
            items, used, covered, ev_start, wasted = [], 0, set(), [], 0
            for leaf in order:
                if used >= Bud: break
                if leaf in covered: continue
                cur, why = leaf, "뿌리"
                while nodes[cur]["parent"] is not None:
                    P = nodes[cur]["parent"]; lo, hi = nodes[P]["lo"], nodes[P]["hi"]; w = ltok[lo:hi + 1]
                    if float((s[lo:hi + 1] * w).sum() / w.sum()) < s[leaf] - 0.05: why = "기준"; break
                    ins = [it for it in items if lo <= nodes[it]["lo"] and nodes[it]["hi"] <= hi]
                    if used + nodes[P]["tok"] - sum(nodes[it]["tok"] for it in ins) > Bud: why = "예산"; break
                    cur = P
                Nn = nodes[cur]; ins = [it for it in items if Nn["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= Nn["hi"]]
                items = [it for it in items if it not in ins] + [cur]; used += Nn["tok"] - sum(nodes[it]["tok"] for it in ins)
                covered |= set(range(Nn["lo"], Nn["hi"] + 1))
                if leaf in evl: ev_start.append((why, lca is not None and Nn["lo"] <= nodes[lca]["lo"] and nodes[lca]["hi"] <= Nn["hi"]))
            r["actual_leafbased"] = sum(any(i in covered for i in ev_leaf[j]) for j in found) / len(evs) if evs else 0
            r["ev_start"] = ev_start
            r["waste"] = sum(nodes[it]["tok"] for it in items if not any(nodes[it]["lo"] <= i <= nodes[it]["hi"] for i in evl)) / max(used, 1)
            out[Bud].append(r)
    json.dump(out, open(HERE / f"out/diag_gold_{tree}.json", "w"), default=float)
    for Bud, R in out.items():
        E = [r for r in R if r["n_evl"]]; m = lambda key: np.nanmean([r[key] for r in E])  # noqa: E731
        starts = [x for r in E for x in r["ev_start"]]
        print(f"\n### 예산 {Bud} (질문 {len(R)}개, 근거 잎 확인된 질문 {len(E)}개)")
        print(f"| 근거 문장 중 잎 하나 안에 통째로 든 비율 | {100*np.mean([r['n_found']/max(r['n_ev'],1) for r in R]):.1f}% |")
        print(f"| ① 오라클(근거 잎만 담기) 근거 회수 | {100*m('oracle_leaf'):.1f} |")
        print(f"| ① 근거 잎의 순도(잎 글 중 근거 비율) | {100*m('ev_leaf_purity'):.1f}% |")
        print(f"| 실제 근거 회수(같은 계산법) | {100*m('actual_leafbased'):.1f} |")
        print(f"| ② 근거 잎 수(중앙) / 근거 폭(중앙 토큰) | {np.median([r['n_evl'] for r in E]):.0f} / {np.median([r['ev_span_tok'] for r in E]):.0f} |")
        print(f"| ② 근거 모두 담는 우리 칸(중앙) / 실제 절(중앙) | {np.median([r['lca_tok'] for r in E]):.0f} / {np.nanmedian([r['gold_tok'] for r in E]):.0f} 토큰 |")
        print(f"| ② 그 칸이 예산 안에 드는 질문 | {100*np.mean([r['lca_fits'] for r in E]):.0f}% |")
        print(f"| ③ 첫 근거 잎 순위(중앙) / 1등 / 3등 안 | {np.median([r['best_rank'] for r in E]):.0f} / {100*np.mean([r['best_rank']==0 for r in E]):.0f}% / {100*np.mean([r['best_rank']<3 for r in E]):.0f}% |")
        print(f"| ④ 근거 잎에서 출발해 근거 칸 전체까지 담은 비율 | {100*np.mean([c for _, c in starts]):.0f}% |")
        print(f"| ④ 근거 잎 출발 시 멈춘 이유: 기준 / 예산 / 뿌리 | {100*np.mean([w=='기준' for w,_ in starts]):.0f}% / {100*np.mean([w=='예산' for w,_ in starts]):.0f}% / {100*np.mean([w=='뿌리' for w,_ in starts]):.0f}% |")
        print(f"| ⑤ 근거 없는 칸이 쓴 예산 | {100*m('waste'):.0f}% |")

if __name__ == "__main__":
    main()
