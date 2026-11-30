"""2단계(2026-11-28): 현재 최종안(round200e8 + p333_bfnr) 단계별 손실 분석, 정답(목차·근거) 기준. 출력만.
측정 단위 = 근거 잎 회수(근거 문장을 품거나 근거 문장 안에 드는 잎 중 문맥에 담긴 비율; ERec과 거의 같이 움직임, 앞 진단에서 확인).
 ① 근거 문장이 잎 경계에서 잘린 비율
 ② 잎: 정답 제목이 잎 시작인 비율, 잎 안에 제목이 끼어 절이 섞인 비율
 ③ 트리: 근거 절(근거가 든 가장 깊은 정답 절)이 칸으로 있는 비율(잎 겹침 ≥0.9), 근거 잎을 모두 품는 가장 작은 칸 / 절 크기
 ④ 찍기: 첫 근거 잎 순위, 근거 절별 최고 순위
 ⑤ 담기: 건드린 근거 절 중 일부만 담은 비율
상한(같은 예산): A 실제 / B 찍기 완벽(근거 잎 점수만 올림, 트리·담기 그대로) / C 트리 오라클(우리 트리 칸 중 근거/토큰 큰 순) / D 절 오라클(정답 절 + 잎을 칸으로) / E 잎 오라클."""
import bisect, json, pickle, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree"): sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)
BUD = 4096


def greedy(cands, evl, lt, B):
    cov, used = set(), 0.0
    while True:
        best = None
        for c in cands:
            new = c - cov
            if not new: continue
            g = len(new & evl); add = lt[list(new)].sum()
            if g == 0 or used + add > B: continue
            if best is None or g / add > best[0]: best = (g / add, c, add)
        if best is None: return cov
        cov |= best[1]; used += best[2]


def run(ds, base, kind, memo, B):
    import improve as IM, grid as GR, tree_eval as TE
    from bench import data as D
    from bench.hichunk_official import normalize_answer as NA
    fx = lambda s: NA(s.replace(". ", "."))  # noqa: E731
    GR.register(base); docs0, qas_all = D.load(base)
    texts_all = pickle.loads((HERE / f"cache/{ds}_units.pkl").read_bytes())[0]
    o = pickle.loads((HERE / f"cache/imp_forest_{ds}_round200e8.pkl").read_bytes()); f, texts = o["f"], o["texts"]; N = f.nodes
    qas = [q for q in qas_all if q["_id"] in set(f.leaves_of)]; lt = np.array([N[i]["tok"] for i in range(f.n)], float)
    Q = np.asarray(memo([q["input"].lower() for q in qas]), np.float32); ft = [fx(t) for t in texts]
    kids = {}
    for v, nd in enumerate(N):
        if nd["parent"] is not None: kids.setdefault(nd["parent"], []).append(v)
    dn = {}
    for v, nd in enumerate(N): dn.setdefault(nd["doc"], []).append(v)
    # ② 잎 단계(문서마다)
    st_start, st_mix, H = [], [], {}
    for d in sorted(f.leaves_of):
        lv = sorted(f.leaves_of[d]); hs = sorted(p for p, _ in TE.gold(docs0[d], texts_all[d], kind)); H[d] = hs
        starts = [f.starts[i] for i in lv]; ends = [f.ends[i] for i in lv]
        for h in hs:
            j = bisect.bisect_right(starts, h) - 1
            if j < 0: continue
            st_start.append(abs(starts[j] - h) <= 2 or (j + 1 < len(starts) and abs(starts[j + 1] - h) <= 2))
        st_mix += [any(s + 2 < h < e - 2 for h in hs) for s, e in zip(starts, ends)]
    R = []
    for k, q in enumerate(qas):
        d = q["_id"]; lv = sorted(f.leaves_of[d]); hs = H[d]; sec = lambda i: bisect.bisect_right(hs, f.starts[i])  # noqa: E731
        evs = [fx(e.lstrip("# ")) for e in q["evidences"] if e.strip()]
        whole = [[i for i in lv if e and e in ft[i]] for e in evs]; part = [[i for i in lv if len(ft[i]) > 20 and ft[i] in e] for e in evs]
        evl = {i for w in whole for i in w} | {i for p in part for i in p}
        if not evl: continue
        r = {"cut": np.mean([not w and bool(p) for w, p in zip(whole, part)])}
        P = IM.path_scores(f, lv, Q[k], lt); order = sorted(lv, key=lambda i: -P[i]); rk = {i: j for j, i in enumerate(order)}
        r["first"] = min(rk[i] for i in evl)
        secs = {}
        for i in lv: secs.setdefault(sec(i), set()).add(i)
        evsec = {sec(i) for i in evl}
        r["secrank"] = [min(rk[i] for i in evl if sec(i) == c) for c in evsec]
        cells = [set(range(N[v]["lo"], N[v]["hi"] + 1)) for v in dn[d] if N[v]["parent"] is not None]
        ex, ratio = [], []
        for c in evsec:
            S = secs[c]; ex.append(any(len(S & C) / len(S | C) >= 0.9 for C in cells))
            E = {i for i in evl if sec(i) == c}; m = min((C for C in cells if E <= C), key=len, default=None)
            ratio.append(lt[list(m)].sum() / lt[list(S)].sum() if m else np.nan)
        r["cell"] = np.mean(ex); r["ratio"] = np.nanmedian(ratio); r["evsec"] = len(evsec); r["secsize"] = np.median([lt[list(secs[c])].sum() for c in evsec])
        def rec(cov): return len(evl & cov) / len(evl)
        items, _ = IM.select_bestfirst(f, lv, P, B, lt, noroot=True); cov = {i for v in items for i in range(N[v]["lo"], N[v]["hi"] + 1)}
        r["A"] = rec(cov)
        touched = [c for c in evsec if any(sec(i) == c for i in cov & evl)]
        r["partial"] = np.mean([not ({i for i in evl if sec(i) == c} <= cov) for c in touched]) if touched else np.nan
        P2 = dict(P); top = max(P.values())
        for i in evl: P2[i] = P[i] + top + 1
        items2, _ = IM.select_bestfirst(f, lv, P2, B, lt, noroot=True); r["B"] = rec({i for v in items2 for i in range(N[v]["lo"], N[v]["hi"] + 1)})
        r["C"] = rec(greedy(cells + [{i} for i in lv], evl, lt, B))
        r["D"] = rec(greedy([secs[c] for c in secs] + [{i} for i in lv], evl, lt, B))
        r["E"] = rec(greedy([{i} for i in lv], evl, lt, B))
        R.append(r)
    m = lambda key: np.nanmean([x[key] for x in R])  # noqa: E731
    print(f"\n################ {base} (질문 {len(R)}개, 예산 {B})")
    print(f"① 근거 문장이 잎 경계에서 잘림: {100*m('cut'):.1f}%")
    print(f"② 잎: 정답 제목이 잎 시작 {100*np.mean(st_start):.0f}% | 잎 안에 제목이 끼어 섞임 {100*np.mean(st_mix):.0f}% (잎 {len(st_mix)}개)")
    print(f"③ 트리: 질문당 근거 절 {m('evsec'):.1f}개(크기 중앙 {np.median([x['secsize'] for x in R]):.0f}토큰) | 근거 절이 칸으로 있음 {100*m('cell'):.0f}% | 근거 잎을 모두 품는 가장 작은 칸 / 절 크기 중앙 {np.nanmedian([x['ratio'] for x in R]):.1f}배")
    sr = [y for x in R for y in x["secrank"]]
    print(f"④ 찍기: 첫 근거 잎 순위 중앙 {np.median([x['first'] for x in R])+1:.0f}등 | 근거 절별 최고 순위 중앙 {np.median(sr)+1:.0f}등, 10등 밖 {100*np.mean(np.array(sr)>=10):.0f}%")
    print(f"⑤ 담기: 건드린 근거 절 중 일부만 담음 {100*m('partial'):.0f}%")
    print(f"상한(근거 잎 회수): A 실제 {100*m('A'):.1f} | B 찍기 완벽 {100*m('B'):.1f} | C 트리 오라클 {100*m('C'):.1f} | D 절 오라클 {100*m('D'):.1f} | E 잎 오라클 {100*m('E'):.1f}")


def main():
    from common.models import load_embedder, make_encode
    from rag import chunks as C
    memo = C.memo_encode(make_encode(load_embedder()))
    for B in (4096, 1024):
        run("hicbenchP", "hicbench", "#", memo, B)
        run("gutenqa25P", "gutenqa25", "ch", memo, B)


if __name__ == "__main__":
    main()
