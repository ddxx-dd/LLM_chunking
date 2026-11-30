"""목차 트리 손잡이 탐색 + 다면 지표(2026-11-19).

설계(미리 고정):
  데이터  HiCBench 평가 110편(제목 지운 입력, 개발 20편 제외)을 문서 번호 순 홀짝으로 A(고르기) / B(보고)로 나눔. GutenQA 25권은 마지막 확인용.
  선택    A에서 세 예산(4k·2k·1k) ERec 평균 최대(같으면 4k). 보고는 B(+ 참고로 전체).
  트리    toc_clean.build(꺾이는 점 + 최소 조각 + 나눈 직후 경계 다듬기, 사후 보정 없음)에 손잡이 추가: 잎 크기, 꺾이는 점 최대 개수, 최소 조각, 이웃 수, 다듬기 켬/끔
  올라가기 잎 평균 기준 τ ∈ {0.02, 0.03, 0.05, 0.07, 0.10} + 올라가지 않음(트리를 다시 만들지 않고 검색 단계에서만 바꿈)
  지표    질문마다: ERec(공정), 완전 회수(=1), 근거 적중(>0), 근거 밀도(문맥 글자 중 찾은 근거 글자), F1(ERec·밀도),
          근거 잎 MRR·회수율@5·@10(예산 무관), + 트리 지표(계층 일치 L-measure, 경계 F1 ±1), 문서당 만드는 시간
사용  python grid.py <단계 1|2|smoke> <작업자 번호 0|1> <작업자 수 2>
결과  out/grid/<설정 이름>.json(질문별 값 포함, 다 쓴 뒤 바꿔치기), 실패는 out/grid/<이름>.err
"""
import gc
import json
import os
import pickle
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments/candidates")); sys.path.insert(0, str(HERE))
sys.setrecursionlimit(100000)
import cands as K  # noqa: E402
import phase12 as P12  # noqa: E402
import phase18 as P18  # noqa: E402
import phase2 as P2  # noqa: E402
import phase8 as P8  # noqa: E402
import quick as Qk  # noqa: E402
import semtoc2 as S2  # noqa: E402
import toc_clean as TC  # noqa: E402

OUT = P2.OUT / "grid"
log = K.log
BUDGETS = [4096, 2048, 1024]
TAUS = ["leaf", "mean0.02", "mean0.03", "mean0.05", "mean0.07", "mean0.1"]
CENTER = {"size": 180, "kmax": 12, "mn": 50, "knn": 10, "refine": 1}


def name_of(c):
    return f"s{c['size']}_k{c['kmax']}_m{c['mn']}_n{c['knn']}_r{c['refine']}"


def stage1():
    out = [dict(CENTER)]
    for key, vals in (("size", [140, 160, 200, 220]), ("kmax", [4, 6, 8, 20]), ("mn", [0, 30, 80, 120]), ("knn", [5, 15, 20, 30]), ("refine", [0])):
        for v in vals:
            c = dict(CENTER); c[key] = v; out.append(c)
    return out


# ---------- 트리 ----------

def build(S, V, tk, theta, c):
    n = len(S); nodes = []; cs = np.concatenate([[0], np.cumsum(tk)])
    def rec(a, b):
        if cs[b] - cs[a] <= theta or b - a == 1:
            nodes.append({"lo": a, "hi": b - 1, "kids": []}); return len(nodes) - 1
        parts = TC.knee_split_min(P8.graph_fast(S[a:b, a:b], c["knn"]), tk[a:b], kmax=c["kmax"], mn=c["mn"])
        if parts is None or len(parts) < 2:
            h = (a + b) // 2; parts = [(0, h - a), (h - a, b - a)]
        if c["refine"]:
            parts = TC.refine_min(parts, V[a:b], tk[a:b], mn=c["mn"])
        parts = [(a + s, a + e) for s, e in parts if e > s]
        kids = [rec(s, e) for s, e in parts]
        nodes.append({"lo": a, "hi": b - 1, "kids": kids}); return len(nodes) - 1
    return nodes, rec(0, n)


def pick_theta(U, docs, c, S):
    sub = docs[::max(1, len(docs) // 15)]; lo, hi = 100.0, 900.0; th = 300.0
    for _ in range(10):
        th = (lo + hi) / 2; sz = []
        for d in sub:
            us, V, tk = U[d]; nodes, root = build(S[d], V, tk, th, c); cs = np.concatenate([[0], np.cumsum(tk)])
            sz += [cs[nd["hi"] + 1] - cs[nd["lo"]] for nd in nodes if not nd["kids"]]
        m = float(np.mean(sz))
        if abs(m - c["size"]) < 0.03 * c["size"]:
            break
        lo, hi = (th, hi) if m < c["size"] else (lo, th)
    return th


# ---------- 지표 ----------

def ctx_metrics(ds, q, ctx, BR, NA):
    fx = lambda s: NA(s.replace(". ", "."))  # noqa: E731
    evs = [e for e in q["evidences"] if e.strip()]
    cn = fx(ctx); got = [fx(e.lstrip("# ")) in cn for e in evs]
    er = BR.erec(ds, [q], [ctx.replace(". ", ".")])[0]
    found = sum(len(fx(e.lstrip("# "))) for e, g in zip(evs, got) if g)
    dens = found / max(len(cn), 1)
    return {"erec": er, "full": float(er >= 0.999), "hit": float(er > 0), "dens": dens, "f1": 2 * er * dens / max(er + dens, 1e-9)}


def rank_metrics(f, texts, q, order, NA):
    fx = lambda s: NA(s.replace(". ", "."))  # noqa: E731
    evs = [fx(e.lstrip("# ")) for e in q["evidences"] if e.strip()]
    ks = f.leaves_of[q["_id"]]; evl = {i for i in ks if any(e and e in fx(texts[i]) for e in evs)}
    if not evl:
        return {"mrr": 0.0, "r5": 0.0, "r10": 0.0}
    first = next((r for r, i in enumerate(order) if i in evl), None)
    return {"mrr": 1.0 / (first + 1) if first is not None else 0.0,
            "r5": len(evl & set(order[:5])) / len(evl), "r10": len(evl & set(order[:10])) / len(evl)}


def tree_metrics(forest, U, G, docs, rng):
    acc = np.zeros(4); lm = []
    for d in docs:
        ks = forest.leaves_of[d]; n = len(U[d][0])
        tn = [{"lo": 0, "hi": 0, "kids": []} for _ in range(0)]
        # 숲 → 단위 단위 트리(잎·위 칸)로: 잎 i는 단위 구간, 위 칸은 잎 구간 합
        st = {u["main"][0]: j for j, u in enumerate(U[d][0])}; en = {u["main"][1]: j for j, u in enumerate(U[d][0])}
        idx = {}
        for i in ks:
            idx[i] = len(tn); tn.append({"lo": st[forest.starts[i]], "hi": en[forest.ends[i]], "kids": []})
        inner = sorted({v for v in range(forest.n, len(forest.nodes)) if forest.nodes[v]["doc"] == d}, key=lambda v: forest.nodes[v]["hi"] - forest.nodes[v]["lo"])
        for v in inner:
            idx[v] = len(tn); nd = forest.nodes[v]
            tn.append({"lo": st[forest.starts[nd["lo"]]], "hi": en[forest.ends[nd["hi"]]], "kids": []})
        for v, j in idx.items():
            p = forest.nodes[v]["parent"]
            if p is not None and p in idx:
                tn[idx[p]]["kids"].append(j)
        for nd in tn:
            nd["kids"].sort(key=lambda k: tn[k]["lo"])
        roots = [idx[v] for v in idx if forest.nodes[v]["parent"] is None]
        if len(roots) > 1:
            tn.append({"lo": 0, "hi": n - 1, "kids": sorted(roots, key=lambda k: tn[k]["lo"])}); root = len(tn) - 1
        else:
            root = roots[0]
        bounds = sorted({nd["lo"] for nd in tn if nd["lo"] > 0})
        if G is not None:
            acc += S2.prf(bounds, G[d][0], 1)
            lm.append(P12.lmeasure(P12.tree_anc(tn, root, n), G[d][2], rng))
    f1 = 200 * (acc[0] / max(acc[1], 1)) * (acc[3] / max(acc[2], 1)) / max(acc[0] / max(acc[1], 1) + acc[3] / max(acc[2], 1), 1e-9)
    return {"bound_F1_pm1": f1, "Lmeasure": float(np.nanmean(lm)) if lm else float("nan")}


# ---------- 실행 ----------

def register(base):
    """data/bench에 파일만 있는 데이터셋(gutenqa25, 11-24 실제 문서 QA vectara·docx·allganize)을 평가 이름에 등록(근거 목록 = HiCBench 갈래)."""
    from bench import data as D
    if base not in D.NAMES and (D.DIR / f"{base}.jsonl").exists():
        D.NAMES = tuple(D.NAMES) + (base,); D.ERE_BRANCH[base] = "HiCBench"


def sent_units(text, count, splitter="nltk", lang="en"):
    """11-24 문장 단위: 줄마다 nltk sent_tokenize(HiChunk와 같은 도구). 줄 경계는 그대로 두고, 같은 줄 문장끼리 묶는 규칙은 없음.
    main = 문장 시작 ~ 다음 문장 시작(사이 공백·줄바꿈 포함) → 원문을 빈틈없이 덮음."""
    import re as _re
    from nltk.tokenize import sent_tokenize
    if splitter == "src":                                       # 11-24 P: 확정 분리기(영어 nltk + 학술 약어, src/preprocess/sentences.split). 공백이 정리돼 나오므로 단어 순서로 위치를 찾음
        from preprocess.sentences import split as _split
        tok = lambda line: _split(line, lang)  # noqa: E731
    else:
        tok = sent_tokenize
    starts, pos = [], 0
    for line in text.split("\n"):
        cur = 0
        for snt in (tok(line) if line.strip() else []):
            k = line.find(snt, cur)
            if k < 0:
                mt = _re.compile(r"\s+".join(_re.escape(w) for w in snt.split())).search(line, cur)
                k = mt.start() if mt else -1
            if k < 0: k = cur                                   # 분리기가 글을 바꾼 드문 경우: 현재 위치에서 시작
            starts.append(pos + k); cur = k + max(1, len(snt.split()[0]) if snt.split() else 1)
        pos += len(line) + 1
    starts = sorted(set(starts))
    if not starts: return []
    starts[0] = 0
    us = [{"main": (a, b), "copies": []} for a, b in zip(starts, starts[1:] + [len(text)]) if text[a:b].strip()]
    for u in us: u["text"] = text[u["main"][0]:u["main"][1]].strip()
    for u, t in zip(us, count([u["text"] for u in us])): u["tok"] = int(t)
    return us


def load_data(ds, count, memo):
    from bench import data as D
    register(ds[:-1] if ds[-1] in "SNP" else ds)
    if ds[-1] in "SNP":         # N(11-24): S와 같은 글, 단위만 '줄마다 nltk 문장'(sent_units)                                 # 11-23 공정성 수정: HiChunk 전처리와 같은 규칙으로 모든 줄 맨 앞 '#' 제거
        base = ds[:-1]; docs0, qas_all = D.load(base); cp = P2.CACHE / f"{ds}_units.pkl"
        if cp.exists():
            texts_all, U = pickle.loads(cp.read_bytes())
        else:
            import re
            strip = lambda line: re.sub(r'^( *#*)*', '', line, count=1) if re.match(r'^( *#*)*', line)[0].strip() != '' else line  # noqa: E731
            texts_all = {d: "\n".join(strip(l) for l in docs0[d].split("\n")) for d in docs0}; U = {}
            for d in sorted(texts_all):
                us = sent_units(texts_all[d], count, "src" if ds.endswith("P") else "nltk", "ko" if base == "allganize" else "en") if ds[-1] in "NP" else K.doc_units(texts_all[d], {"headings": [], "tables": []}, count)[0]
                if us: U[d] = (us, K.unit_vecs(us, memo).astype(np.float64), np.array([u["tok"] for u in us]))
            tmp = cp.with_suffix(".tmp"); tmp.write_bytes(pickle.dumps((texts_all, U))); os.replace(tmp, cp)
        use = sorted(U)
        if base == "hicbench":
            dev = set(sorted(docs0)[::6][:20]); use = [d for d in use if d not in dev]
        U = {d: U[d] for d in use}
        return texts_all, U, None, use, qas_all
    docs0, qas_all = D.load(ds)
    if ds == "hicbench":
        texts_all, gold, units = pickle.loads((P2.CACHE / "p2_hicbench_nohead.pkl").read_bytes())
        alld = sorted(d for d in units if units[d][0]); dev = set(sorted(units)[::6][:20]); use = [d for d in alld if d not in dev]
        U = {d: (units[d][0], units[d][1].astype(np.float64), np.array([u["tok"] for u in units[d][0]])) for d in use}
        G = {d: P12.gold_info(docs0[d], U[d][0]) for d in use}
    else:
        cp = P2.CACHE / "gutenqa25_units.pkl"
        if cp.exists():
            U = pickle.loads(cp.read_bytes())
        else:
            U = {}
            for d in sorted(docs0):
                us, _ = K.doc_units(docs0[d], {"headings": [], "tables": []}, count)
                U[d] = (us, K.unit_vecs(us, memo).astype(np.float64), np.array([u["tok"] for u in us]))
            tmp = cp.with_suffix(".tmp"); tmp.write_bytes(pickle.dumps(U)); os.replace(tmp, cp)
        texts_all = docs0; use = sorted(U); G = None
    return texts_all, U, G, use, qas_all


def run_config(c, ds, tag, texts_all, U, G, use, qas_all, memo, llama, count):
    from rag import climb
    from bench import retrieval as BR
    from bench.hichunk_official import normalize_answer as NA
    path = OUT / f"{tag}.json"
    if path.exists():
        log(f"{tag} 있음, 건너뜀"); return
    t0 = time.time()
    S = {d: Qk.sims(U[d][1], "raw") for d in use}
    th = pick_theta(U, use, c, S)
    per = {}
    for d in use:
        us, V, tk = U[d]; nodes, root = build(S[d], V, tk, th, c); lv, inner = K.cut(nodes, root, tk, 0); per[d] = (us, lv, inner)
    build_s = (time.time() - t0) / len(use)
    f, texts = K.make_forest({d: texts_all[d] for d in use}, per, memo, llama)
    assert K.check_forest(f) == 0, "트리 검사 실패"
    del S, per; gc.collect()
    ltok = np.array([f.nodes[i]["tok"] for i in range(f.n)], float)
    qi = [i for i, q in enumerate(qas_all) if q["_id"] in set(use)]; qas = [qas_all[i] for i in qi]
    Q = memo([q["input"].lower() for q in qas])
    res = {"config": c, "dataset": ds, "theta": th, "leaves": f.n, "inner": len(f.nodes) - f.n, "leaf_mean": float(ltok.mean()),
           "build_s_per_doc": build_s, "q_doc": [q["_id"] for q in qas], "q_T": ["T2" if "T2" in (q.get("all_classes") or []) else "T1" for q in qas]}
    res.update(tree_metrics(f, U, G, use, np.random.default_rng(0)))
    orders = []; rk = {"mrr": [], "r5": [], "r10": []}
    for k, q in enumerate(qas):
        qv = Q[k].astype(np.float32); o = climb.rank_in_doc(f, q["_id"], qv, 128); orders.append(o)
        m = rank_metrics(f, texts, q, o, NA)
        for x in rk:
            rk[x].append(m[x])
    res["rank"] = rk
    res["ctx"] = {}
    for rule in TAUS:
        for B in BUDGETS:
            vals = {x: [] for x in ("erec", "full", "hit", "dens", "f1")}
            for k, q in enumerate(qas):
                qv = Q[k].astype(np.float32); s_leaf = np.full(f.n, -9.0); ks = f.leaves_of[q["_id"]]; s_leaf[ks] = f.E[ks] @ qv
                items, over = P18.select_rule(f, orders[k], qv, B, rule, s_leaf, ltok)
                m = ctx_metrics(ds, q, climb.render(f, texts_all, items, over, llama, B, texts), BR, NA)
                for x in vals:
                    vals[x].append(m[x])
            res["ctx"][f"{rule}@{B}"] = vals
    res["total_s"] = time.time() - t0
    tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(res, ensure_ascii=False)); os.replace(tmp, path)
    e4 = 100 * np.mean(res["ctx"]["mean0.05@4096"]["erec"])
    log(f"{tag}: θ {th:.0f}, 잎 {f.n:,}(평균 {ltok.mean():.0f}), L {res['Lmeasure']:.1f}, 경계F1 {res['bound_F1_pm1']:.1f}, ERec@4k(τ0.05) {e4:.1f}, {res['total_s']:.0f}s")
    del f, texts, Q, orders; gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode, make_token_counter
    from rag import chunks as C
    stage, wid, nw = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    OUT.mkdir(parents=True, exist_ok=True)
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    enc = make_encode(load_embedder()); count = make_token_counter(); memo = C.memo_encode(enc)
    if stage == "smoke":
        texts_all, U, G, use, qas_all = load_data("hicbench", count, memo)
        use = use[:3]; U = {d: U[d] for d in use}
        for c in stage1()[:2]:
            run_config(c, "hicbench", "SMOKE_" + name_of(c), texts_all, U, G, use, qas_all, memo, llama, count)
        log("SMOKEDONE"); return
    if stage in ("1", "2"):
        texts_all, U, G, use, qas_all = load_data("hicbench", count, memo)
        cfgs = stage1() if stage == "1" else json.loads((OUT / "stage2_configs.json").read_text())
        mine = [c for i, c in enumerate(cfgs) if i % nw == wid]
        for c in mine:
            tag = "H_" + name_of(c)
            try:
                run_config(c, "hicbench", tag, texts_all, U, G, use, qas_all, memo, llama, count)
            except Exception:
                (OUT / f"{tag}.err").write_text(traceback.format_exc()); log(f"{tag} 실패(기록함), 다음으로")
                gc.collect(); torch.cuda.empty_cache()
    elif stage == "guten":
        texts_all, U, G, use, qas_all = load_data("gutenqa25", count, memo)
        cfgs = json.loads((OUT / "final_configs.json").read_text())
        for i, c in enumerate(cfgs):
            if i % nw != wid:
                continue
            tag = "G_" + name_of(c)
            try:
                run_config(c, "gutenqa25", tag, texts_all, U, G, use, qas_all, memo, llama, count)
            except Exception:
                (OUT / f"{tag}.err").write_text(traceback.format_exc()); log(f"{tag} 실패(기록함), 다음으로")
    log("ALLDONE")


if __name__ == "__main__":
    main()
