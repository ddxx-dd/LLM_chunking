"""A·B·C 확인 실험(tests 전용, 2026-11-15, Qasper만, 정답 논문 안 검색). 단계마다 결과를 저장해 끊겨도 이어 돌린다.

공통: 올라가기 = climb_exp.climb(조건 ① cos(부모) ≥ cos(처음 잎) − δ, ② cos(부모) ≥ cos(부모 밖 다음 잎) + ε, ③ 예산).
      트리 = combo16.Builder(절 안 묶기 M, 제목 계층 S2). 튜닝: 조합마다 개발 질문(검증 분할)에서 δ ∈ {.01,.02,.03}, ε ∈ {.01,.02}(R1은 ② 끔),
      점수 = 평균(근거 MRR@10, @1k, @2k, @4k). 보고: 평가 질문(시험 분할). 부트스트랩 2,000회(질문 단위, seed 0).

A 2×2×2: 잎 L{L1 Ward 잎(tree_ward λ*), L2 struct 잎(max 340, 같은 평균 크기)} × 범위 S{S1 절 안, S2 제목 계층까지} × 규칙 R{R1, R2}, 절 안 묶기 = M2(Ward).
  → 주효과(L, S, R)와 두 요인 상호작용(L×S, S×R, L×R), 근거 MRR@10·재현율@2k(+ F1@5, 상위5).
B 구조 손상: 제목을 0·50·100% 지움(문서마다 고정 seed로 섞은 순서의 앞부분, 100%는 50%를 포함). 지운 구조로 잎을 다시 자르고 트리도 다시 만듦.
  조합: 잎{L1, L2} × 절 안 묶기{M2 Ward, M1 위치}, S2 + R2 고정, + L2 정적(struct 기준). → 손상 수준마다 Ward 잎 효과(L1−L2)·Ward 트리 효과(M2−M1).
C 층별(A 결과 재사용): 근거가 '여러 잎으로 나뉜 절'(크기로 채우거나 Ward로 자른 큰 절) 안인 질문 대 아닌 질문에서 L 효과.

  source env.sh && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore experiments/rag/abc_qasper.py
결과 experiments/rag/out/abc/{A.json, B_<level>.json, C.json, report.md}
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(HERE))
import climb_exp as CE  # noqa: E402
import combo16 as CB  # noqa: E402
from chunking import section_struct as SS, tree_ward as TW  # noqa: E402
from preprocess import structure as STRUCT  # noqa: E402
from rag import chunks as C, index as I  # noqa: E402
from rag.datasets import load  # noqa: E402

OUT = HERE / "out" / "abc"
DS = "qasper"
LAM, THETA, L2_MAX = 42.1697, 400, 340
DELTAS, EPSS = [0.01, 0.02, 0.03], [0.01, 0.02]
KEYS = ["ev_mrr10", "evrec_2048", "evrec_1024", "evrec_4096", "evrec_top5", "ev_f1_5", "ret_mean"]
log = CE.log


def lightweight_method(rows, V, tree):
    m = CE.Method.__new__(CE.Method)
    m.rows, m.V, m.name, m.n, m.spans = rows, np.ascontiguousarray(V, dtype=np.float32), tree["name"], len(rows), {}
    m.nodes = tree["nodes"]
    m.E = np.zeros((len(m.nodes), m.V.shape[1]), dtype=np.float32); m.E[:m.n] = m.V
    m.ok = np.zeros(len(m.nodes), dtype=bool); m.ok[:m.n] = True
    if tree["inner"]:
        m.E[tree["inner"]] = tree["E_inner"]; m.ok[tree["inner"]] = True
    return m


def tune_eval(ds, m, qs, qpos, QV, starts, orders, rule):
    dev = [q for q in qs if q.split == "tune"]
    grid = []
    for dl in DELTAS:
        for ep in (EPSS if rule == "R2" else [-9.0]):
            grid.append((CE.tune_score(CE.mean_by(CE.score_method(m, dev, orders, QV, qpos, starts, dl, ep), None)), dl, ep))
    best = max(grid)
    sc = CE.score_method(m, qs, orders, QV, qpos, starts, best[1], best[2])
    per = {x["qid"]: {k: x[k] for k in KEYS} for x in sc if x["split"] == "eval"}
    return {"dev": best[0], "delta": best[1], "eps": best[2], "eval": CE.mean_by(sc, "eval"), "per": per}


def boot(diff, rng_idx):
    bs = diff[rng_idx].mean(1)
    return {"diff": float(diff.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5))}


# ---------- A ----------

def run_A(ds, ctx):
    p = OUT / "A.json"
    if p.exists():
        log("A 있음, 건너뜀"); return json.loads(p.read_text())
    qs, qpos, QV, starts, enc = ctx
    hinfo = CB.heading_info(ds)
    sets = {"L1": (CE.our_name(ds), C.CHUNKS_DIR, I.INDEX_DIR),
            "L2": (json.loads((CE.OUT / f"match_small_{DS}.json").read_text())["name"], CE.CH_ROOT, CE.IX_ROOT)}
    cells, leafinfo = {}, {}
    for lf, (name, cr, ir) in sets.items():
        rows, V = I.load_vectors(ds, name, cr, ir)
        keys = CB.leaf_keys(rows, hinfo)
        secs = {}
        for i, k in enumerate(keys):
            secs.setdefault(k, []).append(i)
        leafinfo[lf] = {"rows": rows, "keys": keys, "secs": secs}
        b = CB.Builder(rows, np.ascontiguousarray(V, dtype=np.float32), ds, {}); b.enc = enc
        nodes, roots = b.section_trees(secs, "M2")
        trees = {"S1": CB.finalize(b, name, [dict(x) for x in nodes]),
                 "S2": CB.finalize(b, name, b.add_headings([dict(x) for x in nodes], roots, hinfo))}
        log(f"A {lf}: 잎 {len(rows):,}, S1 위 칸 {len(trees['S1']['nodes']) - len(rows):,}, S2 위 칸 {len(trees['S2']['nodes']) - len(rows):,}, "
            f"절 섞임 {CB.check(trees['S1']['nodes'], len(rows), keys)}")
        for s, tr in trees.items():
            m = lightweight_method(rows, V, tr)
            orders = m.orders(ds, qs, qpos, QV)
            for r in ("R1", "R2"):
                cells[(lf, s, r)] = tune_eval(ds, m, qs, qpos, QV, starts, orders, r)
                e = cells[(lf, s, r)]["eval"]
                log(f"A {lf}-{s}-{r}: 개발 {100 * cells[(lf, s, r)]['dev']:.2f} | 평가 MRR {100 * e['ev_mrr10']:.1f} @2k {100 * e['evrec_2048']:.1f} "
                    f"F1 {100 * e['ev_f1_5']:.1f} 칸 {e['ret_mean']:.0f}")
    ids = sorted(cells[("L1", "S1", "R1")]["per"])
    rng = np.random.default_rng(0); idx = rng.integers(0, len(ids), size=(2000, len(ids)))
    eff = {}
    for k in ("ev_mrr10", "evrec_2048", "evrec_top5", "ev_f1_5"):
        a = {c: np.array([cells[c]["per"][i][k] for i in ids]) for c in cells}
        g = lambda L, S, R: a[(L, S, R)]  # noqa: E731
        allc = [(L, S, R) for L in ("L1", "L2") for S in ("S1", "S2") for R in ("R1", "R2")]
        main = {"L(Ward 잎)": np.mean([g("L1", S, R) - g("L2", S, R) for S in ("S1", "S2") for R in ("R1", "R2")], 0),
                "S(통합 트리)": np.mean([g(L, "S2", R) - g(L, "S1", R) for L in ("L1", "L2") for R in ("R1", "R2")], 0),
                "R(조건 ②)": np.mean([g(L, S, "R2") - g(L, S, "R1") for L in ("L1", "L2") for S in ("S1", "S2")], 0),
                "L×S": np.mean([(g("L1", "S2", R) - g("L1", "S1", R)) - (g("L2", "S2", R) - g("L2", "S1", R)) for R in ("R1", "R2")], 0),
                "S×R": np.mean([(g(L, "S2", "R2") - g(L, "S2", "R1")) - (g(L, "S1", "R2") - g(L, "S1", "R1")) for L in ("L1", "L2")], 0),
                "L×R": np.mean([(g("L1", S, "R2") - g("L1", S, "R1")) - (g("L2", S, "R2") - g("L2", S, "R1")) for S in ("S1", "S2")], 0),
                "최종(L1-S2-R2) − 지금 5번(L1-S1-R2)": g("L1", "S2", "R2") - g("L1", "S1", "R2"),
                "최종(L1-S2-R2) − struct+올라가기(L2-S1-R1)": g("L1", "S2", "R2") - g("L2", "S1", "R1")}
        eff[k] = {n: boot(v, idx) for n, v in main.items()}
        _ = allc
    out = {"cells": {"-".join(c): {kk: v for kk, v in d.items() if kk != "per"} for c, d in cells.items()}, "effects": eff,
           "per": {"-".join(c): d["per"] for c, d in cells.items()}}
    p.write_text(json.dumps(out, ensure_ascii=False))
    pickle.dump({lf: {"keys": v["keys"], "rows": [(r["doc_id"], r["start"], r["end"]) for r in v["rows"]]} for lf, v in leafinfo.items()},
                open(OUT / "A_leaves.pkl", "wb"))
    return out


# ---------- B ----------

def damaged_srecs(ds, frac):
    out = {}
    for d in sorted(ds.docs):
        srec = STRUCT.for_text(ds.docs[d])
        heads = list(srec["headings"])
        rng = np.random.default_rng(abs(hash(d)) % (2 ** 32) if False else int.from_bytes(d.encode()[:8].ljust(8, b"\0"), "little") % (2 ** 32))
        order = rng.permutation(len(heads))
        drop = set(order[: int(round(frac * len(heads)))].tolist())
        out[d] = {**srec, "headings": [h for i, h in enumerate(heads) if i not in drop]}
    return out


def hinfo_from(ds, srecs):
    out = {}
    for d, srec in srecs.items():
        heads = sorted(srec["headings"], key=lambda h: h["start"])
        lv = SS.levels_of(ds.docs[d], heads)
        par, stack = [], []
        for i, l in enumerate(lv):
            while stack and stack[-1][0] >= l:
                stack.pop()
            par.append(stack[-1][1] if stack else -1)
            stack.append((l, i))
        out[d] = ([h["start"] for h in heads], par)
    return out


def chunk_rows(ds, srecs, kind, count, unit_enc):
    rows = []
    for d in sorted(ds.docs):
        text = ds.docs[d]
        if kind == "L1":
            chs = TW.chunk_spans(text, unit_enc, count, LAM, THETA, srec=srecs[d], lang=ds.lang)
        else:
            chs = SS.chunk_spans(text, count, L2_MAX, srec=srecs[d], lang=ds.lang)
        tx = [SS.chunk_text(text, c) for c in chs]
        for i, (c, t, n) in enumerate(zip(chs, tx, count(tx) if tx else [])):
            r = {"chunk_id": f"{d}#{i}", "doc_id": d, "i": i, "start": c["main"][0], "end": c["main"][1], "n_tokens": int(n), "text": t}
            if c["copies"]:
                r["copies"] = [list(x) for x in c["copies"]]
            rows.append(r)
    return rows


def run_B(ds, ctx, level):
    p = OUT / f"B_{level}.json"
    if p.exists():
        log(f"B {level}% 있음, 건너뜀"); return json.loads(p.read_text())
    from common.models import make_token_counter
    qs, qpos, QV, starts, enc = ctx
    count = make_token_counter()
    memo = C.memo_encode(lambda t: I.embed(t, enc, log=None)[0])
    srecs = damaged_srecs(ds, level / 100)
    hinfo = hinfo_from(ds, srecs)
    nh = sum(len(s["headings"]) for s in srecs.values())
    res = {"level": level, "headings_left": nh, "cells": {}, "per": {}}
    for lf in ("L1", "L2"):
        t0 = time.time()
        rows = chunk_rows(ds, srecs, lf, count, memo)
        V = np.asarray(memo([r["text"] for r in rows]), dtype=np.float32); V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
        keys = CB.leaf_keys(rows, hinfo)
        secs = {}
        for i, k in enumerate(keys):
            secs.setdefault(k, []).append(i)
        b = CB.Builder(rows, V, ds, {}); b.enc = enc
        log(f"B {level}% {lf}: 제목 {nh:,}개 남음, 잎 {len(rows):,}(평균 {np.mean([r['n_tokens'] for r in rows]):.0f}토큰), 절 {len(secs):,} ({time.time() - t0:.0f}s)")
        name = f"B{level}_{lf}"
        for mm in ("M2", "M1"):
            nodes, roots = b.section_trees(secs, mm)
            tr = CB.finalize(b, name, b.add_headings([dict(x) for x in nodes], roots, hinfo))
            m = lightweight_method(rows, V, tr)
            orders = m.orders(ds, qs, qpos, QV)
            r = tune_eval(ds, m, qs, qpos, QV, starts, orders, "R2")
            lab = f"{lf}-{mm}"
            res["cells"][lab] = {k: v for k, v in r.items() if k != "per"}; res["per"][lab] = r["per"]
            e = r["eval"]
            log(f"B {level}% {lab}: 개발 {100 * r['dev']:.2f} | 평가 MRR {100 * e['ev_mrr10']:.1f} @2k {100 * e['evrec_2048']:.1f} F1 {100 * e['ev_f1_5']:.1f} 칸 {e['ret_mean']:.0f}")
            if lf == "L2" and mm == "M2":                      # struct 정적(기준)
                sc = CE.score_method(m, qs, orders, QV, qpos, starts, None, None)
                res["cells"]["L2-정적"] = {"eval": CE.mean_by(sc, "eval"), "dev": CE.tune_score(CE.mean_by(sc, "tune"))}
                res["per"]["L2-정적"] = {x["qid"]: {k: x[k] for k in KEYS} for x in sc if x["split"] == "eval"}
    ids = sorted(res["per"]["L1-M2"]); rng = np.random.default_rng(0); idx = rng.integers(0, len(ids), size=(2000, len(ids)))
    res["effects"] = {}
    for k in ("ev_mrr10", "evrec_2048"):
        a = {c: np.array([res["per"][c][i][k] for i in ids]) for c in res["per"]}
        res["effects"][k] = {"Ward 잎(L1−L2, M2)": boot(a["L1-M2"] - a["L2-M2"], idx),
                             "Ward 트리(M2−M1, L1)": boot(a["L1-M2"] - a["L1-M1"], idx),
                             "최종(L1-M2) − struct 정적": boot(a["L1-M2"] - a["L2-정적"], idx)}
    p.write_text(json.dumps(res, ensure_ascii=False))
    return res


# ---------- C ----------

def run_C(ds, A):
    leaves = pickle.load(open(OUT / "A_leaves.pkl", "rb"))
    big = set()                                            # struct 잎(L2) 기준 여러 잎으로 나뉜 절 = 크기로 채운 큰 절
    cnt = {}
    for k in leaves["L2"]["keys"]:
        cnt[k] = cnt.get(k, 0) + 1
    span = {}
    for (d, s, e), k in zip(leaves["L2"]["rows"], leaves["L2"]["keys"]):
        if cnt[k] > 1:
            span.setdefault(d, []).append((s, e))
    qs = {q.qid: q for q in ds.questions("eval")}
    for qid, q in qs.items():
        if any(a < ev_e and ev_s < b for ev_s, ev_e in q.evidence for a, b in span.get(q.doc_id, [])):
            big.add(qid)
    out = {"n_big": len(big), "n_other": len(qs) - len(big)}
    for k in ("ev_mrr10", "evrec_2048"):
        out[k] = {}
        for grp, sel in (("큰 절", big), ("그 밖", set(qs) - big)):
            ids = sorted(sel); rng = np.random.default_rng(0); idx = rng.integers(0, len(ids), size=(2000, len(ids)))
            d = np.mean([np.array([A["per"][f"L1-{S}-{R}"][i][k] - A["per"][f"L2-{S}-{R}"][i][k] for i in ids])
                         for S in ("S1", "S2") for R in ("R1", "R2")], 0)
            out[k][grp] = boot(d, idx)
    (OUT / "C.json").write_text(json.dumps(out, ensure_ascii=False))
    return out


def report(A, Bs, Cr):
    f = lambda e: f"{100 * e['diff']:+.1f} [{100 * e['lo']:+.1f}, {100 * e['hi']:+.1f}]"  # noqa: E731
    L = ["# A·B·C 확인 실험(Qasper, 평가 질문 1,309개, 지표 ×100, 대괄호 = 95% 구간)\n", "## A. 2×2×2(잎 × 범위 × 규칙, 절 안 묶기 Ward)\n",
         "| 조합 | 개발 점수 | 근거 MRR | 재현율@2k | 상위5 | F1@5 | 돌려준 칸 |", "|---|---|---|---|---|---|---|"]
    for c, d in sorted(A["cells"].items(), key=lambda kv: -kv[1]["dev"]):
        e = d["eval"]
        L.append(f"| {c} | {100 * d['dev']:.2f} | {100 * e['ev_mrr10']:.1f} | {100 * e['evrec_2048']:.1f} | {100 * e['evrec_top5']:.1f} | {100 * e['ev_f1_5']:.1f} | {e['ret_mean']:.0f} |")
    L += ["\n| 효과 | 근거 MRR | 재현율@2k | 상위5 | F1@5 |", "|---|---|---|---|---|"]
    for n in A["effects"]["ev_mrr10"]:
        L.append(f"| {n} | " + " | ".join(f(A["effects"][k][n]) for k in ("ev_mrr10", "evrec_2048", "evrec_top5", "ev_f1_5")) + " |")
    L += ["\n## B. 구조 손상(S2 + R2, 지운 구조로 잎·트리를 다시 만듦)\n", "| 제목 삭제 | 남은 제목 | 판 | 근거 MRR | 재현율@2k | F1@5 | 돌려준 칸 |", "|---|---|---|---|---|---|---|"]
    for B in Bs:
        for c, d in B["cells"].items():
            e = d["eval"]
            L.append(f"| {B['level']}% | {B['headings_left']:,} | {c} | {100 * e['ev_mrr10']:.1f} | {100 * e['evrec_2048']:.1f} | {100 * e['ev_f1_5']:.1f} | {e['ret_mean']:.0f} |")
    L += ["\n| 제목 삭제 | 효과 | 근거 MRR | 재현율@2k |", "|---|---|---|---|"]
    for B in Bs:
        for n in B["effects"]["ev_mrr10"]:
            L.append(f"| {B['level']}% | {n} | {f(B['effects']['ev_mrr10'][n])} | {f(B['effects']['evrec_2048'][n])} |")
    L += [f"\n## C. 층별: Ward 잎 효과(L1 − L2, 네 조합 평균)\n", "| 질문 묶음 | 문항 | 근거 MRR | 재현율@2k |", "|---|---|---|---|"]
    for g, n in (("큰 절", Cr["n_big"]), ("그 밖", Cr["n_other"])):
        L.append(f"| 근거가 {g} | {n} | {f(Cr['ev_mrr10'][g])} | {f(Cr['evrec_2048'][g])} |")
    (OUT / "report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


def main():
    import torch
    from common.models import load_embedder, make_encode
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    OUT.mkdir(parents=True, exist_ok=True)
    ds = load(DS)
    qs, qpos, QV, starts = CE.setup(ds)
    enc = make_encode(load_embedder())
    ctx = (qs, qpos, QV, starts, enc)
    A = run_A(ds, ctx); log("A 끝")
    Bs = []
    for level in (0, 50, 100):
        Bs.append(run_B(ds, ctx, level)); torch.cuda.empty_cache(); log(f"B {level}% 끝")
    Cr = run_C(ds, A); log("C 끝")
    report(A, Bs, Cr)
    log("ALLDONE")


if __name__ == "__main__":
    main()
