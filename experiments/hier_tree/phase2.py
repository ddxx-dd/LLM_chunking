"""후보 판별 2단계(2026-11-18): quick.py 알고리즘을 그대로 쓰고 조건만 넓힌다.

사용: python phase2.py <데이터셋 hicbench|qasper> <모드 nohead|headed> <알고리즘:유사도,...>
  유사도: raw / corr(quick.py와 같음) / lex(dense 코사인 z + bge-m3 sparse 어휘 코사인 z 평균) / corrlex(corr z + 어휘 z 평균)
  모드 headed: 원본 '#' 제목을 그대로 두고(파서 구조가 있는 경우), 제목 트리를 뼈대로 쓰고 제목 사이 본문만 후보 알고리즘으로 나눈다
               (지금 방식의 'struct 뼈대 + 절 안 Ward'에서 Ward 자리에 후보를 넣은 것). 크기 층 정리는 본문 안에서만 하지 않는다(제목 뼈대가 이미 여러 갈래).
  sparse 어휘 가중치: bge-m3 공식 정의(마지막 은닉 상태 → sparse_linear → ReLU, 같은 토큰은 최댓값, 특수 토큰 제외), 로컬 sparse_linear.pt.
공통 조건은 quick.py와 같음(잎 평균 220 맞춤, δ 0.01, 공식 ERec, 1k·2k·4k). 결과 out/p2_<데이터셋>_<모드>.json/.md, 질문별 ERec out/erec2_*.npy
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments/candidates")); sys.path.insert(0, str(HERE))
sys.setrecursionlimit(50000)
import cands as K  # noqa: E402
import nohead as N  # noqa: E402
import quick as Qk  # noqa: E402

OUT, CACHE = Qk.OUT, Qk.CACHE
TARGET, DELTA, BUDGETS = Qk.TARGET, Qk.DELTA, Qk.BUDGETS
SPARSE = ROOT / ".home/.cache/huggingface/hub/models--BAAI--bge-m3/snapshots/5617a9f61b028005a4858fdac845db406aefb181/sparse_linear.pt"
log = K.log


def make_lex(model):
    """→ texts → scipy csr(어휘 가중치), 행 단위 L2 정규화."""
    import torch
    from scipy import sparse
    tr = model[0]; am = tr.auto_model; tok = tr.tokenizer
    lin = torch.nn.Linear(1024, 1); lin.load_state_dict(torch.load(SPARSE, map_location="cpu"))
    lin = lin.to(am.device).to(next(am.parameters()).dtype)
    special = set(tok.all_special_ids)
    def lex(texts, bs=32):
        rows, cols, vals = [], [], []
        for i in range(0, len(texts), bs):
            b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=8192, return_tensors="pt").to(am.device)
            with torch.no_grad():
                h = am(**b).last_hidden_state
                w = torch.relu(lin(h)).squeeze(-1).float().cpu().numpy()
            ids = b["input_ids"].cpu().numpy(); msk = b["attention_mask"].cpu().numpy()
            for r in range(len(ids)):
                dct = {}
                for t, x, m in zip(ids[r], w[r], msk[r]):
                    if m and t not in special and x > 0:
                        dct[t] = max(dct.get(t, 0.0), float(x))
                for t, x in dct.items():
                    rows.append(i + r); cols.append(int(t)); vals.append(x)
        X = sparse.csr_matrix((vals, (rows, cols)), shape=(len(texts), tok.vocab_size + 10))
        nrm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()); nrm[nrm == 0] = 1
        return sparse.diags(1 / nrm) @ X
    return lex


def zoff(S):
    n = len(S)
    if n < 3:
        return S.copy()
    m = ~np.eye(n, dtype=bool); mu, sd = S[m].mean(), S[m].std() or 1.0
    Z = (S - mu) / sd; np.fill_diagonal(Z, Z[m].max()); return Z


def sims2(V, X, kind):
    if kind in ("raw", "corr"):
        return Qk.sims(V, kind)
    L = (X @ X.T).toarray()
    base = Qk.sims(V, "raw" if kind == "lex" else "corr")
    return (zoff(base) + zoff(L)) / 2


def body_tree(algo, S, tk, V, lam):
    if algo == "persist":
        return K.tree_divisive(K.strength_persist(V, np.zeros(len(S), int), True), len(S))
    if algo == "insul":
        return Qk.tree_insul(S)
    if algo == "sentropy":
        return Qk.tree_sentropy(S)
    return Qk.jointdp(S, tk, lam)


def headed_tree(algo, S, tk, V, hl, lam):
    """제목 뼈대 + 제목 사이 본문 = 후보 트리. hl[j] > 0 이면 단위 j가 제목(수준)으로 시작."""
    n = len(S); heads = [j for j in range(n) if hl[j] > 0]
    starts = sorted(set([0] + heads)); ends = starts[1:] + [n]
    nodes = []
    def graft(a, b):                                      # 본문 [a,b) 후보 트리를 전역 번호로 붙임
        sub, r = body_tree(algo, S[a:b, a:b], tk[a:b], V[a:b], lam)
        base = len(nodes)
        for nd in sub:
            nodes.append({"lo": nd["lo"] + a, "hi": nd["hi"] + a, "kids": [k + base for k in nd["kids"]]})
        return r + base
    body = {a: graft(a, b) for a, b in zip(starts, ends)}
    # 제목 계층: 제목 j는 다음 같은·높은 수준 제목 전까지
    def build(i_from, i_to, end):                         # heads[i_from:i_to] → 노드 목록(원문 순서), end = 부모 범위 끝(단위, 미포함)
        out, i = [], i_from
        while i < i_to:
            j = heads[i]; k = i + 1
            while k < i_to and hl[heads[k]] > hl[j]:
                k += 1
            hi_end = heads[k] if k < i_to else end
            kids = [body[j]] + build(i + 1, k, hi_end)
            if len(kids) == 1:
                out.append(kids[0])
            else:
                nodes.append({"lo": j, "hi": hi_end - 1, "kids": kids}); out.append(len(nodes) - 1)
            i = k
        return out
    top = ([body[0]] if 0 not in heads else []) + build(0, len(heads), n)
    if len(top) == 1:
        return nodes, top[0]
    nodes.append({"lo": 0, "hi": n - 1, "kids": top}); return nodes, len(nodes) - 1


def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode, make_token_counter
    from rag import chunks as C
    from bench import chunkers as BC, data as D, retrieval as BR
    ds, mode = sys.argv[1], sys.argv[2]
    configs = [tuple(x.split(":")) for x in sys.argv[3].split(",")]
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    model = load_embedder(); enc = make_encode(model); count = make_token_counter(); memo = C.memo_encode(enc)
    lexf = make_lex(model)
    OUT.mkdir(parents=True, exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True)
    docs0, qas = D.load(ds)
    cp = CACHE / f"p2_{ds}_{mode}.pkl"
    if cp.exists():
        texts_all, gold, units = pickle.loads(cp.read_bytes())
    else:
        texts_all, gold, units = {}, {}, {}
        for d, t in docs0.items():
            if mode == "nohead":
                texts_all[d], g = N.strip_heads(t); gold[d] = {a for a, _, _ in g}; sr = {"headings": [], "tables": []}
            else:
                texts_all[d] = t; sr = D.srec_of(t); gold[d] = {h["start"] for h in sr["headings"]}
            us, hl = K.doc_units(texts_all[d], sr, count)
            units[d] = (us, K.unit_vecs(us, memo) if us else np.zeros((0, 1024)), np.asarray(hl) if us else np.zeros(0, int))
        cp.write_bytes(pickle.dumps((texts_all, gold, units)))
    lp = CACHE / f"p2_{ds}_{mode}_lex.pkl"
    if lp.exists():
        lexs = pickle.loads(lp.read_bytes())
    else:
        lexs = {d: lexf([u["text"] for u in units[d][0]]) for d in sorted(units) if units[d][0]}
        lp.write_bytes(pickle.dumps(lexs))
    log(f"{ds} {mode}: 문서 {len(units)}, 단위 {sum(len(u[0]) for u in units.values()):,}")
    rp = OUT / f"p2_{ds}_{mode}.json"
    res = json.loads(rp.read_text()) if rp.exists() else {}
    Q = memo([q["input"].lower() for q in qas])
    for algo, sk in configs:
        name = f"{algo}:{sk}"
        if "climb@1024" in res.get(name, {}):
            log(f"{name} 있음, 건너뜀"); continue
        t0 = time.time()
        Ss = {d: sims2(units[d][1].astype(np.float64), lexs[d], sk) for d in sorted(units) if units[d][0]}
        def build(d, lam):
            us, V, hl = units[d]; tk = np.array([u["tok"] for u in us]); S = Ss[d]
            if mode == "headed":
                return headed_tree(algo, S, tk, V.astype(np.float64), hl, lam)
            return body_tree(algo, S, tk, V.astype(np.float64), lam)
        lam = None
        if algo == "jointdp":
            sub = sorted(Ss, key=lambda d: len(Ss[d]))[::9][:14]; lo, hi = 1e-3, 50.0
            for _ in range(12):
                lam = (lo * hi) ** 0.5; sz = []
                for d in sub:
                    nodes, root = build(d, lam); tk = np.array([u["tok"] for u in units[d][0]]); c = np.concatenate([[0], np.cumsum(tk)])
                    sz += [c[nd["hi"] + 1] - c[nd["lo"]] for nd in nodes if not nd["kids"]]
                m = float(np.mean(sz))
                if abs(m - TARGET) / TARGET < 0.03:
                    break
                lo, hi = (lam, hi) if m < TARGET else (lo, lam)
            log(f"{name}: λ {lam:.4g}(부분 문서 잎 평균 {m:.0f})")
        trees = {}
        for d in Ss:
            nodes, root = build(d, lam); trees[d] = (units[d][0], nodes, root, np.array([u["tok"] for u in units[d][0]]))
        per = {}
        if algo == "jointdp":
            th = 0
            for d, (us, nodes, root, tk) in trees.items():
                lv, inner = K.cut(nodes, root, tk, 0); per[d] = (us, lv, inner)
        else:
            th, _ = K.match_theta([(n_, r_, t_) for _, n_, r_, t_ in trees.values()], TARGET)
            for d, (us, nodes, root, tk) in list(trees.items()):
                if algo in ("persist", "insul") and mode == "nohead":
                    nodes, root = N.layer_tree(nodes, root, tk, th); trees[d] = (us, nodes, root, tk)
                lv, inner = K.cut(nodes, root, tk, th); per[d] = (us, lv, inner)
        auc = Qk.strength_auc(trees, gold)
        f, texts = K.make_forest(texts_all, per, memo, llama)
        bad = K.check_forest(f); assert bad == 0, f"{name}: 트리 문제 {bad}"
        lt = np.array(count(texts))
        r = {"cut": int(th), "leaves": f.n, "inner": len(f.nodes) - f.n, "leaf_tok_mean": float(lt.mean()), "leaf_tok_median": float(np.median(lt)),
             "boundary_auc": auc, "build_s": time.time() - t0}
        log(f"{ds} {mode} {name}: 잎 {f.n:,}(평균 {lt.mean():.0f}·중앙 {np.median(lt):.0f}), 위 칸 {r['inner']:,}, 경계 AUC {auc:.1f}, {r['build_s']:.0f}s")
        chunks = {}
        for i in range(f.n):
            chunks.setdefault(f.docs[i], []).append({"text": texts[i]})
        for B in BUDGETS:
            r[f"flat@{B}"] = 100 * float(np.mean(BR.erec(ds, qas, BR.flat_contexts(chunks, qas, Q, memo, llama, B))))
            er = np.array(BR.erec(ds, qas, BR.climb_contexts(f, texts, texts_all, qas, Q, DELTA, None, llama, B)[0]))
            r[f"climb@{B}"] = 100 * float(er.mean()); np.save(OUT / f"erec2_{ds}_{mode}_{algo}_{sk}_{B}.npy", er)
            if B == 4096 and ds == "hicbench":
                for cl in ("T1", "T2"):
                    r[f"climb@4096_{cl}"] = 100 * float(np.mean([e for e, q in zip(er, qas) if cl in (q.get("all_classes") or [])]))
        res[name] = r; rp.write_text(json.dumps(res, ensure_ascii=False, indent=1))
        log(f"{ds} {mode} {name}: " + ", ".join(f"{k} {v:.1f}" for k, v in r.items() if "@" in k and "_" not in k))
    L = [f"# 2단계: {ds} {mode} (ERec ×100)\n", "| 설정 | 잎 평균/중앙 | 위 칸 | 경계 AUC | 평면 4k/2k/1k | 올라가기 4k/2k/1k |", "|---|---|---|---|---|---|"]
    for k, r in res.items():
        if "climb@1024" in r:
            L.append(f"| {k} | {r['leaf_tok_mean']:.0f}/{r['leaf_tok_median']:.0f} | {r['inner']:,} | {r['boundary_auc']:.1f} | "
                     f"{r['flat@4096']:.1f}/{r['flat@2048']:.1f}/{r['flat@1024']:.1f} | **{r['climb@4096']:.1f}**/{r['climb@2048']:.1f}/{r['climb@1024']:.1f} |")
    (OUT / f"p2_{ds}_{mode}.md").write_text("\n".join(L), encoding="utf-8")
    log("ALLDONE")


if __name__ == "__main__":
    main()
