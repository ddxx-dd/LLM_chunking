"""왜 경계를 잘 나누는데 검색이 안 좋은가(2026-11-24): HiCBench(문장 단위)에서 현재(round200e8) vs 새 후보(bsl200e8) 질문별 단계 추적.
최종 규칙 p333_bfnr(같은 비중 경로 점수, 뿌리 제외, 칸 평균 담기)를 그대로 재현. 결과는 출력만(보고서 파일 없음).
"""
import json, pickle, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree"): sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)
TREES = (("현재", "round200e8"), ("새 후보", "lavg200e8"))


def analyse(ds, base, budget, memo):
    import improve as IM
    from bench import data as D
    from bench.hichunk_official import normalize_answer as NA
    fx = lambda s: NA(s.replace(". ", "."))  # noqa: E731
    _, qas_all = D.load(base); out = {}
    for nm, tree in TREES:
        o = pickle.loads((HERE / f"cache/imp_forest_{ds}_{tree}.pkl").read_bytes()); f, texts = o["f"], o["texts"]; N = f.nodes
        qas = [q for q in qas_all if q["_id"] in set(f.leaves_of)]
        Q = np.asarray(memo([q["input"].lower() for q in qas]), np.float32); lt = np.array([N[i]["tok"] for i in range(f.n)], float)
        er = json.loads((HERE / f"out/improve/full_{ds}_{tree}.json").read_text())["p333_bfnr"][str(budget)]
        ft = [fx(t) for t in texts]; rows = []
        for k, q in enumerate(qas):
            lv = f.leaves_of[q["_id"]]; qv = Q[k]; s = {i: float(f.E[i] @ qv) for i in lv}; cache = {}
            def nsc(v):
                if v in s: return s[v]
                if v not in cache:
                    if f.ok[v]: cache[v] = float(f.E[v] @ qv)
                    else:
                        lo, hi = N[v]["lo"], N[v]["hi"]; w = lt[lo:hi + 1]; cache[v] = float(np.dot([s[i] for i in range(lo, hi + 1)], w) / w.sum())
                return cache[v]
            def ps(i):
                p1 = N[i]["parent"]; p2 = N[p1]["parent"] if p1 is not None else None
                if p2 is not None and N[p2]["parent"] is None: p2 = None
                if p1 is not None and N[p1]["parent"] is None: p1 = None
                xs = [s[i]] + [nsc(u) for u in (p1, p2) if u is not None]; return sum(xs) / len(xs)
            P = {i: ps(i) for i in lv}
            evs = [fx(e.lstrip("# ")) for e in q["evidences"] if e.strip()]
            whole = {j: [i for i in lv if evs[j] and evs[j] in ft[i]] for j in range(len(evs))}           # 근거 문장이 잎 하나에 통째로
            part = {j: [i for i in lv if len(ft[i]) > 20 and ft[i] in evs[j]] for j in range(len(evs))}   # 잎이 근거 문장 안에 통째로(근거가 잎 여러 개로 잘림)
            evl = sorted({i for j in whole for i in whole[j]} | {i for j in part for i in part[j]})
            r = {"erec": er[k]["erec"] if isinstance(er[k], dict) else er[k], "n_ev": len(evs), "n_evl": len(evl),
                 "ev_cut": sum(1 for j in range(len(evs)) if not whole[j] and part[j]) / max(len(evs), 1)}
            if evl:
                order = sorted(lv, key=lambda i: -P[i]); rk = {i: j for j, i in enumerate(order)}
                r["rank"] = min(rk[i] for i in evl)
                lca = evl[0]
                while not (N[lca]["lo"] <= evl[0] and evl[-1] <= N[lca]["hi"]): lca = N[lca]["parent"]
                span = lt[evl[0]:evl[-1] + 1].sum(); r["span"] = span; r["lca"] = N[lca]["tok"]; r["ev_tok"] = lt[evl].sum()
                r["evl_size"] = float(np.mean(lt[evl])); r["anc_has"] = []
                p = N[order[0]]["parent"]
                items, _ = IM.select_bestfirst(f, lv, P, budget, lt, noroot=True)
                used = sum(N[v]["tok"] for v in items); cov = set()
                for v in items: cov |= set(range(N[v]["lo"], N[v]["hi"] + 1))
                r["n_items"] = len(items); r["ev_leaf_cov"] = len(cov & set(evl)) / len(evl)
                r["ev_budget"] = sum(N[v]["tok"] for v in items if any(N[v]["lo"] <= i <= N[v]["hi"] for i in evl)) / max(used, 1)
                r["item_tok"] = float(np.mean([N[v]["tok"] for v in items])); r["big_items"] = sum(N[v]["tok"] > 200 for v in items)
                # 첫 근거 잎의 부모·조부모가 근거 잎을 얼마나 품나
                i0 = min(evl, key=lambda i: rk[i]); a1 = N[i0]["parent"]; a2 = N[a1]["parent"] if a1 is not None else None
                for key, a in (("par_ev", a1), ("gp_ev", a2)):
                    r[key] = (sum(N[a]["lo"] <= i <= N[a]["hi"] for i in evl) / len(evl)) if a is not None else np.nan
                    r[key.replace("ev", "tok")] = N[a]["tok"] if a is not None else np.nan
            rows.append(r)
        out[nm] = (rows, lt, [q["_id"] for q in qas])
    return out


def main():
    from common.models import load_embedder, make_encode
    from rag import chunks as C
    memo = C.memo_encode(make_encode(load_embedder()))
    for budget in (2048, 1024):
        out = analyse("hicbenchP", "hicbench", budget, memo)
        (R0, lt0, q0), (R1, lt1, q1) = out["현재"], out["새 후보"]; assert q0 == q1
        e0 = np.array([r["erec"] for r in R0]); e1 = np.array([r["erec"] for r in R1])
        lose = e0 - e1 >= 0.2; win = e1 - e0 >= 0.2; ok = np.array([("rank" in a) and ("rank" in b) for a, b in zip(R0, R1)])
        print(f"\n######## HiCBench 예산 {budget}: ERec 현재 {100*e0.mean():.1f} / 새 후보 {100*e1.mean():.1f} | 새 후보이 진 질문 {lose.sum()}, 이긴 질문 {win.sum()}, 전체 {len(e0)}")
        print(f"잎: 현재 {len(lt0):,}개(평균 {lt0.mean():.0f}, 50토큰 미만 {100*np.mean(lt0<50):.0f}%) | 새 후보 {len(lt1):,}개(평균 {lt1.mean():.0f}, 50토큰 미만 {100*np.mean(lt1<50):.0f}%)")
        keys = [("n_evl", "근거가 걸친 잎 수", "{:.1f}"), ("ev_cut", "근거 문장이 잎 경계에서 잘린 비율", "{:.0%}"), ("evl_size", "근거 잎 평균 크기", "{:.0f}"),
                ("rank", "첫 근거 잎 순위(0=1등)", "{:.1f}"), ("span", "근거 구간 토큰(첫~끝 근거 잎)", "{:.0f}"), ("lca", "근거 잎을 모두 품는 가장 작은 칸", "{:.0f}"),
                ("par_ev", "첫 근거 잎의 부모가 품은 근거 잎 비율", "{:.0%}"), ("par_tok", "그 부모 크기", "{:.0f}"), ("gp_ev", "조부모가 품은 근거 잎 비율", "{:.0%}"), ("gp_tok", "그 조부모 크기", "{:.0f}"),
                ("n_items", "담은 칸 수", "{:.1f}"), ("item_tok", "담은 칸 평균 크기", "{:.0f}"), ("ev_leaf_cov", "근거 잎 중 담긴 비율", "{:.0%}"), ("ev_budget", "예산 중 근거 있는 칸 비율", "{:.0%}")]
        for lab, mask in (("전체", ok), ("새 후보이 진 질문", ok & lose), ("새 후보이 이긴 질문", ok & win)):
            print(f"\n[{lab}] 질문 {mask.sum()}개" + (f" (ERec 현재 {100*e0[mask].mean():.1f} / 새 후보 {100*e1[mask].mean():.1f})" if mask.sum() else ""))
            for k, name, fmt in keys:
                a = np.nanmedian([R0[i][k] for i in np.where(mask)[0]]) if k in ("rank", "span", "lca", "par_tok", "gp_tok") else np.nanmean([R0[i][k] for i in np.where(mask)[0]])
                b = np.nanmedian([R1[i][k] for i in np.where(mask)[0]]) if k in ("rank", "span", "lca", "par_tok", "gp_tok") else np.nanmean([R1[i][k] for i in np.where(mask)[0]])
                agg = "중앙" if k in ("rank", "span", "lca", "par_tok", "gp_tok") else "평균"
                print(f"   {name:32s}({agg}) 현재 {fmt.format(a):>6s} | 새 후보 {fmt.format(b):>6s}")


if __name__ == "__main__":
    main()
