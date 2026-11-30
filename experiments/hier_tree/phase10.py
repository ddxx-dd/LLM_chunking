"""10단계(2026-11-19): 현재 최선 알고리즘 + 두 가지 일반 원칙 보완.
  (표) 파서가 남긴 표 표기(\\begin{tabular}…\\end{tabular}, <table>…</table>, '|' 줄 묶음) 안의 문단은 한 단위로 합침(400토큰 넘으면 행 경계에서 400 이하로 묶음)
  (작은 잎) 경계 다듬기 뒤, MIN 토큰 미만 잎은 앞·뒤 중 중심 벡터가 더 닮은 잎에 합침(반복)
알고리즘: 코사인 kNN(10) 그래프 → 순서 제약 구조 엔트로피 재귀 → 잎(평균 180 맞춤) → 경계 다듬기 → 작은 잎 합치기. 부모 = 같은 트리.
사용: python phase10.py eval <base|table|table+min>   (제목 지운 HiCBench 검색 평가)
      python phase10.py view                          (레퍼런스 문서 5편 + 소설 1권 잎 출력 → out/p10_view.md)
"""
import json
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments/candidates")); sys.path.insert(0, str(HERE))
sys.setrecursionlimit(50000)
import cands as K  # noqa: E402
import phase2 as P2  # noqa: E402
import phase8 as P8  # noqa: E402
import phase9 as P9  # noqa: E402
import quick as Qk  # noqa: E402

OUT, CACHE = P2.OUT, P2.CACHE
log = K.log
MIN, TARGET = 50, 180.0
TAB = [re.compile(r"\\begin\{tabular\}.*?\\end\{tabular\}", re.S), re.compile(r"<table.*?</table>", re.S | re.I), re.compile(r"(?:^\|.*\|[ \t]*\n?)+", re.M)]


def table_spans(t):
    sp = sorted((m.start(), m.end()) for r in TAB for m in r.finditer(t))
    out = []
    for a, b in sp:
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def merge_tables(text, us, V, count, memo, cap=400):
    """표 범위 안 단위들을 하나(또는 cap 이하 묶음)로 합침 → (새 단위, 새 벡터)."""
    spans = table_spans(text)
    if not spans:
        return us, V
    groups, cur, cur_t = [], [], None
    def tid(u):
        s, e = u["main"]
        for k, (a, b) in enumerate(spans):
            if s < b and e > a:
                return k
        return None
    for i, u in enumerate(us):
        k = tid(u)
        if k is not None and k == cur_t and sum(us[j]["tok"] for j in cur) + u["tok"] <= cap:
            cur.append(i); continue
        if cur:
            groups.append(cur)
        cur, cur_t = [i], k
    groups.append(cur)
    new_us, idx_new = [], []
    for g in groups:
        if len(g) == 1:
            new_us.append(us[g[0]]); continue
        s, e = us[g[0]]["main"][0], us[g[-1]]["main"][1]
        new_us.append({"main": (s, e), "copies": [], "text": text[s:e], "tok": int(count([text[s:e]])[0]), "table": True}); idx_new.append(len(new_us) - 1)
    keep = {id(u) for u in us}
    NV = np.zeros((len(new_us), V.shape[1]))
    old = {id(u): i for i, u in enumerate(us)}
    for i, u in enumerate(new_us):
        if id(u) in old:
            NV[i] = V[old[id(u)]]
    if idx_new:
        X = np.asarray(memo([new_us[i]["text"] for i in idx_new]), float); NV[idx_new] = X
    return new_us, NV


def merge_small(lv, V, tk, mn=MIN):
    lv = [list(x) for x in lv]; w = tk.astype(float)
    cen = lambda a, b: (V[a:b + 1] * w[a:b + 1, None]).sum(0)  # noqa: E731
    while len(lv) > 1:
        sizes = [w[a:b + 1].sum() for a, b in lv]
        j = int(np.argmin(sizes))
        if sizes[j] >= mn:
            break
        a, b = lv[j]; c = cen(a, b)
        cands = [k for k in (j - 1, j + 1) if 0 <= k < len(lv)]
        k = max(cands, key=lambda k: c @ cen(*lv[k]) / max(np.linalg.norm(cen(*lv[k])), 1e-12))
        lo, hi = min(lv[j][0], lv[k][0]), max(lv[j][1], lv[k][1])
        lv[min(j, k)] = [lo, hi]; del lv[max(j, k)]
    return [tuple(x) for x in lv]


def leaves_of(nodes, root, tk, th, V, steps):
    lv, _ = K.cut(nodes, root, tk, th)
    if "refine" in steps:
        lv = P9.refine(lv, V, tk, 2 * th)
    if "min" in steps:
        lv = merge_small(lv, V, tk)
    return lv


def parents_for(nodes, root, lv):
    """바뀐 잎 위로 트리 칸을 다시 매핑: 각 잎은 가운데 문단을 담은 트리 칸에 속함 → 칸마다 잎 구간(포개짐 유지).
    → K.make_forest 형식의 위 칸 목록(자식이 부모보다 먼저)."""
    mids = np.array([(a + b) / 2 for a, b in lv])
    iv = set()
    for nd in nodes:
        idx = np.where((mids >= nd["lo"]) & (mids <= nd["hi"]))[0]
        if len(idx) > 1:
            iv.add((int(idx[0]), int(idx[-1])))
    if len(lv) > 1:
        iv.add((0, len(lv) - 1))
    iv = sorted(iv, key=lambda x: (x[1] - x[0], x[0]))      # 작은 칸 먼저
    inner, done = [], []                                     # done: (i, j, ref)
    for i, j in iv:
        kids = [d for d in done if i <= d[0] and d[1] <= j]
        kids = [d for d in kids if not any(o is not d and o[0] <= d[0] and d[1] <= o[1] for o in kids)]
        covered = set()
        for d in kids:
            covered |= set(range(d[0], d[1] + 1))
        refs = sorted([(d[0], d[2]) for d in kids] + [(x, ("L", x)) for x in range(i, j + 1) if x not in covered])
        ch = [r for _, r in refs]
        if len(ch) == 1:
            continue
        inner.append(ch); ref = ("I", len(inner) - 1)
        done = [d for d in done if d not in kids] + [(i, j, ref)]
    return inner


def build(units_d, th, steps):
    us, V, tk = units_d
    S = Qk.sims(V, "raw"); nodes, root = P8.tree_scaled(S, "base")
    lv = leaves_of(nodes, root, tk, th, V, steps)
    inner = parents_for(nodes, root, lv)
    return lv, inner


def load_units(mode_table, count, memo):
    from bench import data as D
    import nohead as N
    docs0, qas = D.load("hicbench")
    texts_all, gold, units = pickle.loads((CACHE / "p2_hicbench_nohead.pkl").read_bytes())
    out = {}
    for d in sorted(units):
        us, V, _ = units[d]
        if not us:
            continue
        V = V.astype(np.float64)
        if mode_table:
            us, V = merge_tables(texts_all[d], us, V, count, memo)
        out[d] = (us, V, np.array([u["tok"] for u in us]))
    return texts_all, gold, out, qas


def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode, make_token_counter
    from rag import chunks as C
    from bench import retrieval as BR
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    enc = make_encode(load_embedder()); count = make_token_counter(); memo = C.memo_encode(enc)
    if sys.argv[1] == "eval":
        res = {}
        for var in sys.argv[2].split(","):
            t0 = time.time(); steps = {"refine"} | ({"min"} if "min" in var else set())
            texts_all, gold, U, qas = load_units("table" in var, count, memo)
            trees = {d: (u[0], *P8.tree_scaled(Qk.sims(u[1], "raw"), "base"), u[2]) for d, u in U.items()}
            th, _ = K.match_theta([(n, r, t) for _, n, r, t in trees.values()], TARGET)
            per = {}
            for d, (us, nodes, root, tk) in trees.items():
                lv = leaves_of(nodes, root, tk, th, U[d][1], steps); per[d] = (us, lv, parents_for(nodes, root, lv))
            f, texts = K.make_forest(texts_all, per, memo, llama)
            assert K.check_forest(f) == 0
            lt = np.array(count(texts)); Q = memo([q["input"].lower() for q in qas])
            r = {"leaves": f.n, "leaf_tok_mean": float(lt.mean()), "small_leaves_lt50": int((lt < 50).sum()), "inner": len(f.nodes) - f.n}
            T = {cl: np.array([cl in (q.get("all_classes") or []) for q in qas]) for cl in ("T1", "T2")}
            for B in P2.BUDGETS:
                er = np.array(BR.erec("hicbench", qas, BR.climb_contexts(f, texts, texts_all, qas, Q, P2.DELTA, None, llama, B)[0]))
                r[f"climb@{B}"] = 100 * float(er.mean()); np.save(OUT / f"erec10_{var}_{B}.npy", er)
                if B == 4096:
                    for cl, m in T.items():
                        r[f"climb@4096_{cl}"] = 100 * float(er[m].mean())
            res[var] = r; (OUT / f"p10_{var.replace('+', '')}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
            log(f"{var}: {r} ({time.time() - t0:.0f}s)")
        log("ALLDONE")
        return
    # view
    import nohead as N
    from bench import data as D
    docs0, _ = D.load("hicbench")
    texts_all, gold, U, _ = load_units(True, count, memo)
    trees = {d: (u[0], *P8.tree_scaled(Qk.sims(u[1], "raw"), "base"), u[2]) for d, u in U.items()}
    dev = sorted(U)[::6][:20]
    th, _ = K.match_theta([trees[d][1:] for d in dev], TARGET)
    refs = [d for d in dev if d.startswith(("278_law", "235_finance", "356_manual", "13_academic", "124_administration"))]
    L = [f"# 레퍼런스 문서 청킹 결과(제목 지운 입력, 잎 상한 {th}토큰)\n", "★n = 실제 제목 줄(수준 n, 지운 '#'), 잎마다: 문단 범위·토큰·첫 줄·안에 든 제목\n"]
    for d in refs:
        us, nodes, root, tk = trees[d]; V = U[d][1]
        lv = leaves_of(nodes, root, tk, th, V, {"refine", "min"})
        t = texts_all[d]; _, g = N.strip_heads(docs0[d]); gl = {a: l for a, _, l in g}; st = [u["main"][0] for u in us]
        L.append(f"\n## {d}  (문단 {len(us)}, 잎 {len(lv)}, 실제 제목 {len(gl)})\n")
        L.append("| 잎 | 문단 | 토큰 | 첫 줄 | 안에 든 제목 |\n|---|---|---|---|---|")
        for i, (a, b) in enumerate(lv):
            heads = [f"★{gl[st[j]]} {t[st[j]:us[j]['main'][1]].strip()[:30]}" for j in range(a, b + 1) if st[j] in gl]
            first = t[st[a]:us[a]["main"][1]].strip().replace("\n", " ").replace("|", "/")[:50]
            L.append(f"| {i} | {a}–{b} | {int(tk[a:b + 1].sum())} | {first} | {' / '.join(heads).replace('|', '/') or '–'} |")
    # 소설(구조 없음): GutenQA 첫 권 앞 6장
    g = json.loads((ROOT / "data/clean_text/gutenqa/guten00.json").read_text())
    text = g["text"]; cut = [m.start() for m in re.finditer(r"^CHAPTER [IVXLC]+\.", text, re.M)]
    text = text[:cut[6]] if len(cut) > 6 else text[:60000]
    us, _ = K.doc_units(text, {"headings": [], "tables": []}, count); V = K.unit_vecs(us, memo).astype(np.float64); tk = np.array([u["tok"] for u in us])
    nodes, root = P8.tree_scaled(Qk.sims(V, "raw"), "base"); lv = leaves_of(nodes, root, tk, th, V, {"refine", "min"})
    chap = {m.start() for m in re.finditer(r"^CHAPTER [IVXLC]+\.", text, re.M)}; st = [u["main"][0] for u in us]
    L.append(f"\n## 소설(구조 없음): {g['title']} 1~6장  (문단 {len(us)}, 잎 {len(lv)}, 장 표시 {len(chap)}개)\n")
    tops = [(nodes[k]["lo"], nodes[k]["hi"]) for k in nodes[root]["kids"]]
    L.append("뿌리 첫 분할(큰 덩어리): " + ", ".join(f"[{a}–{b}]" + ("(장 시작)" if st[a] in chap else "") for a, b in tops) + "\n")
    L.append("| 잎 | 문단 | 토큰 | 첫 줄 | 장 시작? |\n|---|---|---|---|---|")
    for i, (a, b) in enumerate(lv[:40]):
        first = text[st[a]:us[a]["main"][1]].strip().replace("\n", " ").replace("|", "/")[:50]
        L.append(f"| {i} | {a}–{b} | {int(tk[a:b + 1].sum())} | {first} | {'★' if any(st[j] in chap for j in range(a, b + 1)) else ''}{'(맨 앞)' if st[a] in chap else ''} |")
    (OUT / "p10_view.md").write_text("\n".join(L), encoding="utf-8")
    log("VIEWDONE")


if __name__ == "__main__":
    main()
