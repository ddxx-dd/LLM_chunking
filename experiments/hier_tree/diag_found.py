"""A 진단(2026-11-28): 놓친 근거 잎이 '이미 담은 것'과 닮았나. 출력만.
질문마다(4k에서 근거를 일부 담은 경우만) 담지 않은 잎을 놓친 근거 / 비근거로 나누고, 둘을 가르는 힘(AUC, 문서 안 비교의 평균)을 잰다.
 신호: (a) 질문 유사도(잎) (b) 경로 점수 (c) 담은 잎들과의 최대 코사인(실제로 쓸 수 있음) (d) 담은 '근거' 잎과의 최대 코사인(정답을 앎 = 상한)
       (e) 경로 점수 상위 5잎과의 최대 코사인(실제로 쓸 수 있음) (f) 인접성: 담은 잎과의 최소 거리(잎 개수, 작을수록 가까움 → 부호 반대)"""
import pickle, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree"): sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0: return np.nan
    x = np.concatenate([pos, neg]); r = x.argsort().argsort() + 1.0
    # 동률 평균 순위
    from scipy.stats import rankdata
    r = rankdata(x); return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def run(ds, base, memo, B):
    import improve as IM, grid as GR
    from bench import data as D
    from bench.hichunk_official import normalize_answer as NA
    fx = lambda s: NA(s.replace(". ", "."))  # noqa: E731
    GR.register(base); _, qas_all = D.load(base)
    o = pickle.loads((HERE / f"cache/imp_forest_{ds}_round200e8.pkl").read_bytes()); f, texts = o["f"], o["texts"]; N = f.nodes
    qas = [q for q in qas_all if q["_id"] in set(f.leaves_of)]; lt = np.array([N[i]["tok"] for i in range(f.n)], float)
    Q = np.asarray(memo([q["input"].lower() for q in qas]), np.float32); ft = [fx(t) for t in texts]
    A = {k: [] for k in "abcdefgh"}; nq = 0
    for k, q in enumerate(qas):
        d = q["_id"]; lv = sorted(f.leaves_of[d]); qv = Q[k]
        P = IM.path_scores(f, lv, qv, lt); items, _ = IM.select_bestfirst(f, lv, P, B, lt, noroot=True)
        cov = sorted({i for v in items for i in range(N[v]["lo"], N[v]["hi"] + 1)})
        evs = [fx(e.lstrip("# ")) for e in q["evidences"] if e.strip()]
        evl = {i for i in lv if any(e and (e in ft[i] or (len(ft[i]) > 20 and ft[i] in e)) for e in evs)}
        found = [i for i in cov if i in evl]; rest = [i for i in lv if i not in set(cov)]
        miss = [i for i in rest if i in evl]; neg = [i for i in rest if i not in evl]
        if not found or not miss or not neg: continue
        nq += 1; E = f.E; top5 = sorted(lv, key=lambda i: -P[i])[:5]; cv = np.array(cov)
        def sig(ii):
            ii = np.array(ii); X = E[ii]
            return {"a": X @ qv, "b": np.array([P[i] for i in ii]), "c": (X @ E[cv].T).max(1), "d": (X @ E[found].T).max(1),
                    "e": (X @ E[top5].T).max(1), "f": -np.abs(ii[:, None] - cv[None, :]).min(1)}
        sp, sn = sig(miss), sig(neg)
        from scipy.stats import rankdata
        for a_, b_, key in (("b", "c", "g"), ("b", "f", "h")):           # 순위 평균 결합(숫자 없음)
            x = np.concatenate([sp[a_], sn[a_]]); y = np.concatenate([sp[b_], sn[b_]]); z = rankdata(x) + rankdata(y)
            sp[key], sn[key] = z[:len(miss)], z[len(miss):]
        for key in A: A[key].append(auc(sp[key], sn[key]))
    nm = {"a": "질문 유사도(잎)", "b": "경로 점수(현재)", "c": "담은 잎들과의 최대 코사인", "d": "담은 '근거' 잎과의 최대 코사인(상한)", "e": "경로 점수 상위 5잎과의 최대 코사인", "f": "담은 잎과의 거리(가까울수록)", "g": "경로 점수 + 담은 잎 유사도(순위 평균)", "h": "경로 점수 + 거리(순위 평균)"}
    print(f"\n######## {base} 예산 {B}: 비교 질문 {nq}개 — 놓친 근거 대 안 담은 비근거를 가르는 AUC(0.5 = 무작위, 문서 안 비교 평균)")
    for key in A: print(f"   {nm[key]:28s} {np.nanmean(A[key]):.3f}")


def main():
    from common.models import load_embedder, make_encode
    from rag import chunks as C
    memo = C.memo_encode(make_encode(load_embedder()))
    for B in (4096, 1024): run("hicbenchP", "hicbench", memo, B)


if __name__ == "__main__":
    main()
