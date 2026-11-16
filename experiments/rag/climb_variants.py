"""올라가기 개선 변형 시험(tests 전용, 2026-11-14). 5번(우리 잎 + 올라가기, 데이터셋별 튜닝된 δ·ε 고정)에 한 가지씩 더해 본다.

변형
  base           지금 5번
  cap_abs=K      올라간 칸 크기 ≤ K토큰(400/600/800)
  cap_ratio=r    올라간 칸 크기 ≤ r × 처음 잎 크기(2/3)
  beta=b         부모 코사인을 크기로 깎아서 비교: cos(P) − b·ln(tok(P)/tok(잎)) (0.01/0.02/0.04)
고르기: 개발 질문 점수(평균 근거 MRR@10, @1k, @2k, @4k) 최대. 보고는 평가 질문(13개 지표 중 주요 + 포함·F1), struct(크기 맞춤)와 함께.
트리·벡터는 experiments/rag/out/climb 것을 그대로(새 임베딩 없음, CPU).

  source env.sh && PYTHONPATH=src .venv311/bin/python -W ignore experiments/rag/climb_variants.py
결과 experiments/rag/out/climb/variants.json, variants.md
"""
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src")); sys.path.insert(0, str(HERE))
import climb_exp as CE  # noqa: E402
from rag import chunks as C, index as I  # noqa: E402
from rag.datasets import load  # noqa: E402

VARIANTS = [("base", {})] + [(f"cap_abs={k}", {"cap_abs": k}) for k in (400, 600, 800)] + \
           [(f"cap_ratio={r}", {"cap_ratio": r}) for r in (2, 3)] + [(f"beta={b}", {"beta": b}) for b in (0.01, 0.02, 0.04)]
SHOW = [("evrec_top5", "상위5"), ("evrec_1024", "@1k"), ("evrec_2048", "@2k"), ("evrec_4096", "@4k"), ("evfull_1024", "포함@1k"),
        ("evfull_2048", "포함@2k"), ("ev_mrr10", "근거MRR"), ("ev_f1_5", "F1@5"), ("ret_mean", "칸평균")]


def make_climb(cap_abs=None, cap_ratio=None, beta=None):
    def climb(m, order, qv, delta, eps, Bud):
        nodes = m.nodes; cos = {}
        c = lambda v: cos.setdefault(v, float(m.E[v] @ qv) if (v < m.n or m.ok[v]) else -9.0)  # noqa: E731
        adj = lambda v, leaf: c(v) - (beta * math.log(max(nodes[v]["tok"], 1) / max(nodes[leaf]["tok"], 1)) if beta else 0.0)  # noqa: E731
        items, used, covered = [], 0, set()
        for li, leaf in enumerate(order):
            if used >= Bud:
                break
            if leaf in covered:
                continue
            cur = leaf
            if delta is not None:
                while nodes[cur]["parent"] is not None:
                    P = nodes[cur]["parent"]; NP = nodes[P]
                    if cap_abs and NP["tok"] > cap_abs:
                        break
                    if cap_ratio and NP["tok"] > cap_ratio * nodes[leaf]["tok"]:
                        break
                    inside = sum(nodes[it]["tok"] for it in items if NP["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= NP["hi"])
                    if adj(P, leaf) < c(leaf) - delta or used + NP["tok"] - inside > Bud:
                        break
                    nxt = next((x for x in order[li + 1:] if x not in covered and not (NP["lo"] <= x <= NP["hi"])), None)
                    if nxt is not None and adj(P, leaf) < c(nxt) + eps:
                        break
                    cur = P
            N = nodes[cur]
            ins = [it for it in items if N["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= N["hi"]]
            if ins:
                pos = min(items.index(it) for it in ins); items = [it for it in items if it not in ins]; items.insert(pos, cur)
                used += N["tok"] - sum(nodes[it]["tok"] for it in ins)
            else:
                items.append(cur); used += N["tok"]
            covered |= set(range(N["lo"], N["hi"] + 1))
        return items, covered
    return climb


def main():
    allres, md = {}, ["# 올라가기 개선 변형(데이터셋별 δ·ε 고정, 지표 ×100)\n"]
    orig = CE.climb
    for dn in ("docx_corpus", "vectara", "qasper"):
        ds = load(dn)
        qs, qpos, QV, starts = CE.setup(ds)
        t5 = json.loads((CE.OUT / f"tune_{dn}_ours.json").read_text())
        tr = pickle.loads((CE.OUT / "trees" / f"{dn}_ours.pkl").read_bytes())
        m = CE.Method(ds, t5["leaf_name"], C.CHUNKS_DIR, I.INDEX_DIR, tr)
        orders = m.orders(ds, qs, qpos, QV)
        d, e = t5["best"]["delta"], t5["best"]["eps"]
        ev = json.loads((CE.OUT / f"eval_{dn}.json").read_text())["results"]
        res = {}
        for name, kw in VARIANTS:
            CE.climb = make_climb(**kw)
            sc = CE.score_method(m, qs, orders, QV, qpos, starts, d, e)
            dev, evl = CE.mean_by(sc, "tune"), CE.mean_by(sc, "eval")
            res[name] = {"dev_score": CE.tune_score(dev), "eval": evl}
            CE.log(f"{dn} {name}: 개발 점수 {100 * res[name]['dev_score']:.2f} | 평가 근거MRR {100 * evl['ev_mrr10']:.1f} @1k {100 * evl['evrec_1024']:.1f} "
                   f"포함@1k {100 * evl['evfull_1024']:.1f} F1 {100 * evl['ev_f1_5']:.1f} 칸평균 {evl['ret_mean']:.0f}")
        CE.climb = orig
        best = max(res, key=lambda k: res[k]["dev_score"])
        allres[dn] = {"variants": res, "best": best}
        md.append(f"\n## {dn} (δ={d}, ε={e}) — 개발 점수 최고 변형: **{best}**\n")
        md.append("| 판 | 개발 점수 | " + " | ".join(h for _, h in SHOW) + " |\n|---|---|" + "---|" * len(SHOW))
        for lab, src in (("struct(크기 맞춤)", ev["struct"]["eval"]), ("우리 정적", ev["우리 정적"]["eval"])):
            md.append(f"| {lab} | | " + " | ".join(f"{src[k]:.0f}" if k == "ret_mean" else f"{100 * src[k]:.1f}" for k, _ in SHOW) + " |")
        for name, r in res.items():
            md.append(f"| {'**' + name + '**' if name == best else name} | {100 * r['dev_score']:.2f} | " +
                      " | ".join(f"{r['eval'][k]:.0f}" if k == "ret_mean" else f"{100 * r['eval'][k]:.1f}" for k, _ in SHOW) + " |")
    (CE.OUT / "variants.json").write_text(json.dumps(allres, ensure_ascii=False, indent=1))
    (CE.OUT / "variants.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
