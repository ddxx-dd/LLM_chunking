"""목차 트리 개선 탐색(2026-11-20): 올라가기 기준 G1~G6 + 트리 경계 T1~T7.
문제(analyze_loss.py): ① 올라가기 판단이 근거와 무관(기준이 출발 잎 점수에 상대적) ② 제목 줄 71%가 잎 시작 아님, 실제 절과 일치하는 칸 48%.
단계
  gates  <트리 이름> <ds>      : 정해진 숲(cache/imp_forest_<ds>_<트리>.pkl)에서 올라가기 규칙 전부 × 예산 3 → out/improve/gates_<ds>_<트리>.json (질문별 ERec)
  proxy                        : 개발 20편에서 트리 변형마다 대리 지표(제목 줄=잎 시작 비율, 실제 절 IoU≥0.8, 계층 일치) → out/improve/proxy.json
  forest <트리 이름> <ds>      : 트리 변형으로 숲 만들기(θ는 기존과 같은 절차로 맞춤) → cache/imp_forest_<ds>_<트리>.pkl
  final                        : 최선(트리, 규칙)과 비교군을 B 절반·GutenQA에서 모든 지표로 → reports/목차 트리 개선 탐색.md
선택 규칙(미리 고정): HiCBench 평가 110편 A 절반(문서 홀짝)에서 세 예산 ERec 평균 최대. 보고는 B 절반 + GutenQA 25권.
"""
import gc
import json
import os
import pickle
import sys
import time
import traceback
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree", "experiments/hichunk/official"):
    sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import cands as K  # noqa: E402
import phase12 as P12  # noqa: E402
import phase2 as P2  # noqa: E402
import phase8 as P8  # noqa: E402
import quick as Qk  # noqa: E402
import toc_clean as TC  # noqa: E402

OUT = P2.OUT / "improve"; CACHE = P2.CACHE
BUD = [4096, 2048, 1024]
log = K.log
NPROC = int(os.environ.get("IMP_NPROC", "16"))

# ======================= 트리 변형 =======================
TREES = {
    "base": {},
    "T1_ctx20": {"ctx": 20}, "T1_ctx40": {"ctx": 40},
    "T2_rep01": {"rep": 0.01}, "T2_rep05": {"rep": 0.05}, "T2_rep20": {"rep": 0.2},
    "T3_refrep": {"refine": "rep"},
    "T4_head01": {"head": 0.01}, "T4_head05": {"head": 0.05}, "T4_head20": {"head": 0.2},
    "T5_abtt1": {"abtt": 1}, "T5_abtt2": {"abtt": 2},
    "T6_run90": {"run": 0.90}, "T6_run95": {"run": 0.95},
    "T7_cons": {"cons": 1},
    "th120": {"theta": 120}, "th80": {"theta": 80},
    "round200": {"round": 200}, "rnn200": {"round": 200, "mode": "rnn"}, "round200e8": {"round": 200, "emb": 8190}, "ravg200e8": {"round": 200, "emb": 8190, "mode": "ptr_avg"}, "gavg200e8": {"round": 200, "emb": 8190, "mode": "agg_avg"}, "bstr200e8": {"round": 200, "emb": 8190, "mode": "bstr"}, "bsl200e8": {"round": 200, "emb": 8190, "mode": "bstr_leaf"}, "lavg200e8": {"round": 200, "emb": 8190, "mode": "leaf_avg"}, "lavgB200e8": {"round": 200, "emb": 8190, "mode": "leaf_avg", "orphan": True}, "t3A200e8": {"round": 200, "emb": 8190, "mode": "leaf_t3", "kind": "avg3A"}, "t3B200e8": {"round": 200, "emb": 8190, "mode": "leaf_t3", "kind": "avg3B"}, "g1200e8": {"round": 200, "emb": 8190, "mode": "leaf_t3", "kind": "g1"}, "g2200e8": {"round": 200, "emb": 8190, "mode": "leaf_t3", "kind": "g2"}, "aflat200e8": {"round": 200, "emb": 8190, "mode": "agg_flat", "rule": "median"}, "g1agg200e8": {"round": 200, "emb": 8190, "mode": "leaf_t3", "kind": "g1agg_avg_median"}, "g1d200e8": {"round": 200, "emb": 8190, "mode": "leaf_t3", "kind": "g1d"}, "rcon200e8": {"round": 200, "emb": 8190, "mode": "rcon"}, "aR4200e8": {"round": 200, "emb": 8190, "mode": "agg_flat", "rule": "kids"},
    **{f"fill{q}200e8": {"round": 200, "emb": 8190, "mode": "leaf_fill", "q": q / 10} for q in range(6)}, **{f"round{c}e8": {"round": c, "emb": 8190} for c in (100, 150, 300, 400)}, "round300": {"round": 300}, "round400": {"round": 400}, "round500": {"round": 500}, "round200t50": {"round": 200, "tidy": 50}, "rse200": {"round": 200, "upper": "se"}, "rse300": {"round": 300, "upper": "se"}, "round200t80": {"round": 200, "tidy": 80},                         # 11-23: 라운드 방식 이웃 묶기(bu_lab.rounds), 잎 = 200토큰 이하 가장 큰 칸      # 11-23: θ 고정(트리를 더 깊이 나눔, 잎 평균 약 80·60)
}
_ex = HERE / "out/improve/extra_trees.json"
if _ex.exists():
    TREES.update(json.loads(_ex.read_text()))


def rep_z(V, w=3):
    """전방 대표성: 뒤 w단위 중심과의 코사인 − 앞 w단위 중심과의 코사인, 문서 안 z점수를 [0,3]으로."""
    n = len(V); r = np.zeros(n)
    for i in range(1, n - 1):
        a = V[max(0, i - w):i].mean(0); b = V[i + 1:i + 1 + w].mean(0)
        r[i] = V[i] @ b / max(np.linalg.norm(b), 1e-12) - V[i] @ a / max(np.linalg.norm(a), 1e-12)
    if n < 3:
        return np.zeros(n)
    z = (r - r[1:n - 1].mean()) / max(r[1:n - 1].std(), 1e-9); z[0] = 0; z[-1] = max(z[-1], 0)
    return np.clip(z, 0, 3)


def abtt(V, D):
    X = V - V.mean(0)
    if D > 0 and len(X) > D + 2:
        _, _, vt = np.linalg.svd(X, full_matrices=False); U = vt[:D]
        X = X - (X @ U.T) @ U
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def knee_split_opt(W, tk, Vs, kmax=12, mn=50, bon=None, lam=0.0, head=0.0, allow=None):
    """toc_clean.knee_split_min + (선택) 조각 시작 보너스 lam·bon[s], 머리 대표성 head·(cos(첫 단위, 조각 합) − 평균 구성원 코사인), 허용 경계 allow."""
    m = len(W); d = W.sum(1); vol = d.sum(); c = np.concatenate([[0], np.cumsum(tk)])
    if vol <= 0:
        return None
    P = Qk.pref2(W); D = np.concatenate([[0], np.cumsum(d)])
    dl = np.where(d > 0, d * np.log2(np.maximum(d, 1e-300)), 0.0); DL = np.concatenate([[0], np.cumsum(dl)])
    kmax = min(kmax, m)
    if head:
        CV = np.vstack([np.zeros((1, Vs.shape[1])), np.cumsum(Vs, 0)])
        G = Vs @ CV.T; selfc = np.einsum("ij,ij->i", Vs, CV[:-1])    # V[s]·(CV[e]−CV[s]) = G[s,e] − selfc[s]
        nn = np.einsum("ij,ij->i", CV, CV); GC = CV @ CV.T
    best = np.full((kmax + 1, m + 1), np.inf); best[0, 0] = 0.0; arg = np.zeros((kmax + 1, m + 1), np.int32)
    extra = {}
    for j in range(1, kmax + 1):
        for e in range(j, m + 1):
            s = np.arange(j - 1, e); s = s[c[e] - c[s] >= mn]
            if allow is not None:
                s = s[allow[s]]
            if len(s) == 0:
                continue
            V_ = D[e] - D[s]; inn = Qk.block(P, s, e, s, e); g = np.maximum(V_ - inn, 0.0); Vss = np.maximum(V_, 1e-300)
            cost = np.where(V_ > 0, -(g / vol) * np.log2(Vss / vol) - ((DL[e] - DL[s]) - V_ * np.log2(Vss)) / vol, 0.0)
            if lam and bon is not None:
                cost = cost - lam * np.where(s > 0, bon[s], 0.0)
            if head:
                key = e
                if key not in extra:
                    ss = np.arange(0, e); nrm = np.sqrt(np.maximum(nn[e] + nn[ss] - 2 * GC[ss, e], 1e-12))
                    hc = (G[ss, e] - selfc[ss]) / nrm; mc = nrm / (e - ss)
                    extra = {key: hc - mc}
                cost = cost - head * extra[key][s]
            vals = best[j - 1, s] + cost; t = int(np.argmin(vals)); best[j, e] = vals[t]; arg[j, e] = s[t]
    H = best[1:, m]; ok = np.where(np.isfinite(H))[0] + 1; ok = ok[ok >= 2]
    if len(ok) == 0:
        return None
    ks = np.concatenate([[1], ok]); Hs = np.concatenate([[H[0]], H[ok - 1]])
    if len(ks) <= 2:
        k = int(ks[-1])
    else:
        x = ks.astype(float); x0, y0, x1, y1 = x[0], Hs[0], x[-1], Hs[-1]
        dist = np.abs((y1 - y0) * x - (x1 - x0) * Hs + x1 * y0 - y1 * x0) / max(np.hypot(y1 - y0, x1 - x0), 1e-12)
        k = int(ks[1 + int(np.argmax(dist[1:]))])
    out, e = [], m
    for j in range(k, 0, -1):
        s0 = int(arg[j, e]); out.append((s0, e)); e = s0
    return out[::-1]


def refine_rep(parts, V, tk, mn=50):
    """경계마다 ±2단위 안에서 '뒤 칸 중심과 가깝고 앞 칸 중심과 먼' 단위 바로 앞으로(한 번 훑기)."""
    parts = [list(p) for p in parts]; w = tk.astype(float)
    cen = lambda a, b: (V[a:b] * w[a:b, None]).sum(0)  # noqa: E731
    for k in range(len(parts) - 1):
        A, B = parts[k], parts[k + 1]; best_t, best_v = A[1], -9.0
        for t in range(A[1] - 2, A[1] + 3):
            if t <= A[0] or t >= B[1] or w[A[0]:t].sum() < mn or w[t:B[1]].sum() < mn:
                continue
            ca, cb = cen(A[0], t), cen(t, B[1])
            v = V[t] @ cb / max(np.linalg.norm(cb), 1e-12) - V[t] @ ca / max(np.linalg.norm(ca), 1e-12)
            if v > best_v:
                best_t, best_v = t, v
        A[1] = best_t; B[0] = best_t
    return [tuple(p) for p in parts]


def build_v(S, V, tk, theta, opt, extra=None):
    """opt 키: rep(λ), head(λ), refine('min'|'rep'), allow(전역 허용 경계 bool n+1, 큰 칸에만: allow_tok 이상)."""
    n = len(S); nodes = []; cs = np.concatenate([[0], np.cumsum(tk)]); extra = extra or {}
    bon = extra.get("bon"); allow = extra.get("allow"); allow_tok = extra.get("allow_tok", 0)
    def rec(a, b):
        if cs[b] - cs[a] <= theta or b - a == 1:
            nodes.append({"lo": a, "hi": b - 1, "kids": []}); return len(nodes) - 1
        W = P8.graph_fast(S[a:b, a:b], 10)
        al = None
        if allow is not None and cs[b] - cs[a] > allow_tok:
            al = allow[a:b + 1].copy(); al[0] = True; al[-1] = True
        parts = knee_split_opt(W, tk[a:b], V[a:b], bon=None if bon is None else bon[a:b], lam=opt.get("rep", 0.0), head=opt.get("head", 0.0), allow=al)
        if parts is None and al is not None:
            parts = knee_split_opt(W, tk[a:b], V[a:b], bon=None if bon is None else bon[a:b], lam=opt.get("rep", 0.0), head=opt.get("head", 0.0))
        if parts is None or len(parts) < 2:
            h = (a + b) // 2; parts = [(0, h - a), (h - a, b - a)]
        parts = refine_rep(parts, V[a:b], tk[a:b]) if opt.get("refine") == "rep" else TC.refine_min(parts, V[a:b], tk[a:b])
        parts = [(a + s, a + e) for s, e in parts if e > s]
        kids = [rec(s, e) for s, e in parts]
        nodes.append({"lo": a, "hi": b - 1, "kids": kids}); return len(nodes) - 1
    return nodes, rec(0, n)


def prep_doc(us, V0, tk, opt, memo, theta=300):
    """트리 변형에 맞는 (그래프용 유사도 S, 경계 판단용 벡터 V, 추가 정보)."""
    V = V0
    if opt.get("ctx"):
        short = [j for j in range(len(us) - 1) if tk[j] < opt["ctx"]]
        if short:
            X = np.asarray(memo([us[j]["text"] + "\n" + us[j + 1]["text"] for j in short]), np.float64)
            V = V0.copy(); V[short] = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    if opt.get("abtt"):
        V = abtt(V, opt["abtt"])
    S = V @ V.T
    extra = {}
    if opt.get("rep"):
        extra["bon"] = rep_z(V)
    if opt.get("run"):
        adj = np.array([S[i - 1, i] for i in range(1, len(V))])
        al = np.ones(len(V) + 1, bool)
        if len(adj):
            q = np.quantile(adj, opt["run"]); al[1:len(V)] = adj < q
        extra["allow"] = al; extra["allow_tok"] = 0
    if opt.get("cons"):
        cnt = np.zeros(len(V) + 1)
        for knn in (5, 10, 20):
            for th in (238, 300, 375):
                nodes, root = TC_build_knn(S, V, tk, th, knn)
                for nd in nodes:
                    if nd["kids"]:
                        for k in nd["kids"]:
                            cnt[nodes[k]["lo"]] += 1
        al = cnt >= 5; al[0] = True; al[-1] = True
        extra["allow"] = al; extra["allow_tok"] = 4 * theta
    return S, V, extra


def TC_build_knn(S, V, tk, theta, knn):
    import grid as GR
    return GR.build(S, V, tk, theta, {"kmax": 12, "mn": 50, "knn": knn, "refine": 1})


def pick_theta_v(Ud, docs, opt, prep):
    sub = docs[::max(1, len(docs) // 15)]; lo, hi = 100.0, 900.0; th = 300.0
    for _ in range(10):
        th = (lo + hi) / 2; sz = []
        for d in sub:
            S, V, ex = prep[d]; tk = Ud[d][2]; nodes, root = build_v(S, V, tk, th, opt, ex); cs = np.concatenate([[0], np.cumsum(tk)])
            sz += [cs[nd["hi"] + 1] - cs[nd["lo"]] for nd in nodes if not nd["kids"]]
        m = float(np.mean(sz))
        if abs(m - 180) < 0.03 * 180:
            break
        lo, hi = (th, hi) if m < 180 else (lo, th)
    return th


# ======================= 대리 지표(개발 20편) =======================

def to_tree(lv, inner, n):
    """K.cut 결과 → 단위 트리(nodes with lo/hi/kids), root."""
    tn = [{"lo": a, "hi": b, "kids": []} for a, b in lv]; base = len(tn)
    for ch in inner:
        kids = [r[1] if r[0] == "L" else base + r[1] for r in ch]
        tn.append({"lo": min(tn[k]["lo"] for k in kids), "hi": max(tn[k]["hi"] for k in kids), "kids": kids})
    roots = set(range(len(tn))) - {k for nd in tn for k in nd["kids"]}
    if len(roots) == 1:
        return tn, roots.pop()
    tn.append({"lo": 0, "hi": n - 1, "kids": sorted(roots, key=lambda k: tn[k]["lo"])}); return tn, len(tn) - 1


def proxies(us, tk, lv, inner, gold, rng):
    heads, _, anc = gold; n = len(us); cs = np.concatenate([[0], np.cumsum(tk)])
    starts = {a for a, _ in lv}
    hs = [h for h in heads if h > 0]
    at_start = np.mean([h in starts for h in hs]) if hs else np.nan
    tn, root = to_tree(lv, inner, n); spans = [(nd["lo"], nd["hi"] + 1) for nd in tn]
    ious = []
    for h in heads:
        mem = [i for i in range(n) if h in anc[i]]
        if not mem:
            continue
        a, b = min(mem), max(mem) + 1; L = cs[b] - cs[a]
        if not (150 <= L <= 4000):
            continue
        best = max((max(0, cs[min(b, y)] - cs[max(a, x)]) / (cs[max(b, y)] - cs[min(a, x)]) for x, y in spans), default=0)
        ious.append(best)
    lm = P12.lmeasure(P12.tree_anc(tn, root, n), anc, rng)
    return at_start, ious, lm, [cs[b + 1] - cs[a] for a, b in lv]


def run_proxy(memo):
    from bench import data as D
    docs0, _ = D.load("hicbench")
    _, _, units = pickle.loads((CACHE / "p2_hicbench_nohead.pkl").read_bytes())
    dev = [d for d in sorted(units)[::6][:20] if units[d][0]]
    U = {d: (units[d][0], units[d][1].astype(np.float64), np.array([u["tok"] for u in units[d][0]])) for d in dev}
    gold = {d: P12.gold_info(docs0[d], U[d][0]) for d in dev}
    res = {}
    for name, opt in TREES.items():
        t0 = time.time(); rng = np.random.default_rng(0); hs, io, lm, sz = [], [], [], []
        try:
            for d in dev:
                us, V0, tk = U[d]; S, V, ex = prep_doc(us, V0, tk, opt, memo)
                nodes, root = build_v(S, V, tk, 300, opt, ex); lv, inner = K.cut(nodes, root, tk, 0)
                a, b, c, z = proxies(us, tk, lv, inner, gold[d], rng); hs.append(a); io += b; lm.append(c); sz += z
            res[name] = {"head_at_leaf_start": float(np.nanmean(hs)), "iou80": float(np.mean(np.array(io) >= 0.8)), "iou_med": float(np.median(io)),
                         "lmeasure": float(np.nanmean(lm)), "leaf_mean": float(np.mean(sz)), "leaf_min": float(np.min(sz)), "sec": len(io), "s": time.time() - t0}
            r = res[name]; log(f"대리 {name}: 제목=잎시작 {100*r['head_at_leaf_start']:.1f}%, 절 IoU≥0.8 {100*r['iou80']:.1f}%, 계층 일치 {r['lmeasure']:.1f}, 잎 평균 {r['leaf_mean']:.0f}, {r['s']:.0f}s")
        except Exception:
            res[name] = {"error": traceback.format_exc()}; log(f"대리 {name} 실패\n{res[name]['error'][-600:]}")
    (OUT / "proxy.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


# ======================= 숲 만들기 =======================

def load_units(ds, memo, count):
    import grid as GR
    texts_all, U, G, use, qas_all = GR.load_data(ds, count, memo)
    return texts_all, U, use, qas_all


def make_forest_v(name, ds, memo, llama, count):
    path = CACHE / f"imp_forest_{ds}_{name}.pkl"
    if path.exists():
        log(f"숲 {ds}/{name} 있음"); return
    texts_all, U, use, _ = load_units(ds, memo, count); opt = TREES[name]; t0 = time.time()
    if opt.get("round"):
        import bu_lab as BU
        per = {}
        for d in use:
            us, V, tk = U[d]
            if opt.get("upper") == "se":
                nodes, root = BU.rounds_then_se(V, tk.astype(float), opt["round"]); lv, inner = K.cut(nodes, root, tk, 0)
            else:
                if opt.get("mode") == "bstr_leaf":
                    lv, inner = BU.bstr_leaf(V, tk.astype(float), opt["round"]); per[d] = (us, lv, inner); continue
                if opt.get("mode") == "leaf_avg":                     # 11-24: 잎 = 강한 연결부터(평균 연결), 위 = 현재 라운드(평균 벡터 코사인)
                    lv, inner = BU.leaf_then_rounds(V, tk.astype(float), opt["round"], "avg", opt.get("orphan", False)); per[d] = (us, lv, inner); continue
                if opt.get("mode") == "agg_flat":                     # 11-25 agg 트리 펴기(버틴 정도)
                    lv, inner = BU.agg_flat(V, tk.astype(float), opt["round"], "avg", opt["rule"]); per[d] = (us, lv, inner); continue
                if opt.get("mode") == "leaf_t3":                      # 11-24 후보 3A·3B
                    lv, inner = BU.leaf_then_rounds(V, tk.astype(float), opt["round"], opt["kind"]); per[d] = (us, lv, inner); continue
                if opt.get("mode") == "leaf_fill":                    # 11-24 방법 1: 200 넘는 합침 건너뜀 + 문서 이웃 유사도 q 분위수보다 약한 연결은 경계로
                    lv, inner = BU.leaf_then_rounds(V, tk.astype(float), opt["round"], f"fill{opt['q']}"); per[d] = (us, lv, inner); continue
                nodes, root = BU.rounds(V, tk.astype(float), opt.get("mode", "ptr"))
                lv, inner = BU.tidy(nodes, root, tk.astype(float), V, opt["round"], opt["tidy"]) if opt.get("tidy") else K.cut(nodes, root, tk, opt["round"])
            per[d] = (us, lv, inner)
        bs = (time.time() - t0) / len(use); th = opt["round"]
        f, texts = K.make_forest({d: texts_all[d] for d in use}, per, memo, llama, *((opt["emb"], count) if opt.get("emb") else ()), pg_only=True)   # 11-24부터 새로 만드는 숲은 부모·조부모만 임베딩(최종 규칙 결과 동일; 칸 자체 유사도 어블레이션은 옛 숲에서만)
        assert K.check_forest(f) == 0
        lt = np.array([f.nodes[i]["tok"] for i in range(f.n)])
        tmp = path.with_suffix(".tmp"); tmp.write_bytes(pickle.dumps({"f": f, "texts": texts, "theta": th, "build_s": bs, "leaf_mean": float(lt.mean())})); os.replace(tmp, path)
        log(f"숲 {ds}/{name}: 라운드, 잎 {f.n:,}(평균 {lt.mean():.0f}), 문서당 {bs:.2f}s"); return
    prep = {d: prep_doc(U[d][0], U[d][1], U[d][2], opt, memo) for d in use}
    th = opt["theta"] if "theta" in opt else pick_theta_v(U, use, opt, prep)
    per = {}
    for d in use:
        S, V, ex = prep[d]; nodes, root = build_v(S, V, U[d][2], th, opt, ex); lv, inner = K.cut(nodes, root, U[d][2], 0); per[d] = (U[d][0], lv, inner)
    bs = (time.time() - t0) / len(use)
    del prep; gc.collect()
    f, texts = K.make_forest({d: texts_all[d] for d in use}, per, memo, llama)
    assert K.check_forest(f) == 0
    lt = np.array([f.nodes[i]["tok"] for i in range(f.n)])
    tmp = path.with_suffix(".tmp"); tmp.write_bytes(pickle.dumps({"f": f, "texts": texts, "theta": th, "build_s": bs, "leaf_mean": float(lt.mean())})); os.replace(tmp, path)
    log(f"숲 {ds}/{name}: θ {th:.0f}, 잎 {f.n:,}(평균 {lt.mean():.0f}), 문서당 {bs:.2f}s, 전체 {time.time() - t0:.0f}s")


# ======================= 올라가기 규칙 =======================
GATES = ["m05", "absC30", "absC50", "absQ80", "absQ90", "sibQ80", "sibC50", "lift05_2", "lift05_3", "lift10_2", "lift10_3",
         "trim_rel", "trim_Q80", "node_Q80", "node_Q90", "greedy05", "greedy10"]
# 11-23 경로 점수 찍기: p<잎><부모><조부모>_<올라가기>. 잎 순서를 (w0·잎 + w1·부모 칸 + w2·조부모 칸) 유사도로, 올라가기는 m05 또는 path05(부모 경로 점수 ≥ 찍은 잎 경로 점수 − 0.05)
PATH_GATES = ["p631_m05", "p532_m05", "p442_m05", "p433_m05", "p532_path05"]
W = {}   # 작업자 전역


def qstats(s_doc, tok_doc):
    smax, mu = float(s_doc.max()), float(s_doc.mean())
    return {"smax": smax, "mu": mu, "q80": float(np.quantile(s_doc, 0.8)), "q90": float(np.quantile(s_doc, 0.9)), "doctok": float(tok_doc.sum())}


_STRUCT = {}


def struct_info(f, ltok):
    """칸마다 '이웃한 자식끼리 코사인의 최솟값'(질문 무관), 문서별 분위수. 숲마다 한 번 계산."""
    key = id(f)
    if key in _STRUCT:
        return _STRUCT[key]
    nodes = f.nodes; kids = {}
    for v, nd in enumerate(nodes):
        if nd["parent"] is not None:
            kids.setdefault(nd["parent"], []).append(v)
    CS = np.vstack([np.zeros((1, f.E.shape[1])), np.cumsum(f.E[:f.n] * ltok[:, None], 0)])
    cen = lambda v: CS[nodes[v]["hi"] + 1] - CS[nodes[v]["lo"]]  # noqa: E731
    ms = {}
    for P, ch in kids.items():
        ch = sorted(ch, key=lambda v: nodes[v]["lo"]); C = [cen(v) for v in ch]
        ms[P] = min(float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)) for a, b in zip(C, C[1:])) if len(C) > 1 else 1.0
    q = {}
    for d in f.leaves_of:
        vals = [m for P, m in ms.items() if nodes[P]["doc"] == d]
        q[d] = {k: float(np.quantile(vals, k / 100)) for k in (25, 50, 75)} if vals else {25: 0, 50: 0, 75: 0}
    _STRUCT[key] = (ms, q); return _STRUCT[key]


def make_gate(name, f, s, ltok, st, qv, p):
    nodes = f.nodes
    def wmean(lo, hi, excl=None):
        idx = np.arange(lo, hi + 1)
        if excl is not None:
            idx = idx[(idx < excl[0]) | (idx > excl[1])]
        if len(idx) == 0:
            return -9.0
        w = ltok[idx]; return float((s[idx] * w).sum() / max(w.sum(), 1))
    def trim(lo, hi):
        idx = np.arange(lo, hi + 1); o = idx[np.argsort(-s[idx])][:max(1, (len(idx) + 1) // 2)]; w = ltok[o]
        return float((s[o] * w).sum() / max(w.sum(), 1))
    thC = lambda c: st["smax"] - c * (st["smax"] - st["mu"])  # noqa: E731
    def gate(P, cur, anchor):
        lo, hi = nodes[P]["lo"], nodes[P]["hi"]
        if name == "m05":
            return wmean(lo, hi) >= s[anchor] - 0.05
        if name in ("st25", "st50", "st75"):                       # 11-23 구조 기반: 자식끼리 닮아 합쳐진 칸이면 올라감(질문 무관)
            ms, qq = struct_info(f, ltok)
            return ms.get(P, 0.0) >= qq[nodes[P]["doc"]][int(name[2:])]
        if name.startswith("nch") or name.startswith("nanc"):       # 11-23 칸 임베딩 코사인: nch = 부모 ≥ 지금 칸 − τ, nanc = 부모 ≥ 찍은 잎 − τ
            if not f.ok[P]:
                return False
            cp = float(f.E[P] @ qv); tau = int(name[-2:]) / 100
            ref = (float(f.E[cur] @ qv) if f.ok[cur] else s[cur]) if name.startswith("nch") else s[anchor]
            return cp >= ref - tau
        if name in ("m03", "m07", "m10"):
            return wmean(lo, hi) >= s[anchor] - int(name[1:]) / 100
        if name.startswith("absC"):
            return wmean(lo, hi) >= thC(int(name[4:]) / 100)
        if name.startswith("absQ"):
            return wmean(lo, hi) >= st["q" + name[4:]]
        if name.startswith("sib"):
            th = st["q80"] if name == "sibQ80" else thC(0.5)
            return wmean(lo, hi, (nodes[cur]["lo"], nodes[cur]["hi"])) >= th
        if name.startswith("lift"):
            k = float(name.split("_")[1]); mass = p[lo:hi + 1].sum(); share = ltok[lo:hi + 1].sum() / st["doctok"]
            return mass / max(share, 1e-9) >= k
        if name == "trim_rel":
            return trim(lo, hi) >= s[anchor] - 0.05
        if name == "trim_Q80":
            return trim(lo, hi) >= st["q80"]
        if name.startswith("node_Q"):
            return bool(f.ok[P]) and float(f.E[P] @ qv) >= st["q" + name[6:]]
        return False
    return gate


def select_gen(f, order, budget, gate):
    nodes = f.nodes; items, used, covered, over = [], 0, set(), None
    for leaf in order:
        if used >= budget:
            break
        if leaf in covered:
            continue
        cur, is_over = leaf, False
        while nodes[cur]["parent"] is not None:
            P = nodes[cur]["parent"]; NP = nodes[P]
            if not gate(P, cur, leaf):
                break
            ins_p = [it for it in items if NP["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= NP["hi"]]
            if used + NP["tok"] - sum(nodes[it]["tok"] for it in ins_p) > budget:
                if not ins_p:
                    cur, is_over = P, True
                break
            cur = P
        if is_over:
            over = (cur, leaf); break
        N = nodes[cur]; ins = [it for it in items if N["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= N["hi"]]
        if ins:
            pos = min(items.index(it) for it in ins); items = [it for it in items if it not in ins]; items.insert(pos, cur)
            used += N["tok"] - sum(nodes[it]["tok"] for it in ins)
        else:
            items.append(cur); used += N["tok"]
        covered |= set(range(N["lo"], N["hi"] + 1))
    return items, over


def select_prune(f, order, budget, s, ltok, tau=0.05, gap=0):
    """올라가되 필요한 부분만(11-23): 찍은 잎에서 부모로 올라가며 칸 안의 관련 잎(유사도 ≥ 출발 잎 − tau)이 늘어나는 동안 계속,
    늘지 않으면 멈춤. 담는 것은 관련 잎만(gap=1이면 관련 잎 사이 1잎짜리 틈도). 예산이 모자라면 관련도 높은 잎부터."""
    nodes = f.nodes; chosen, used, covered = [], 0.0, set()
    for leaf in order:
        if used >= budget: break
        if leaf in covered: continue
        th = s[leaf] - tau
        rel = lambda v: [i for i in range(nodes[v]["lo"], nodes[v]["hi"] + 1) if s[i] >= th]  # noqa: E731
        cur, R = leaf, [leaf]
        while nodes[cur]["parent"] is not None:
            P = nodes[cur]["parent"]; RP = rel(P)
            if len(RP) <= len(R): break
            cur, R = P, RP
        if gap:
            R2 = set(R)
            for a, b in zip(sorted(R), sorted(R)[1:]):
                if b - a == 2: R2.add(a + 1)
            R = sorted(R2)
        new = [i for i in R if i not in covered]
        for i in sorted(new, key=lambda i: -s[i]):
            if used + ltok[i] > budget: continue
            chosen.append(i); used += ltok[i]; covered.add(i)
        covered.add(leaf)
    chosen.sort()
    return chosen, None


_HEIGHT = {}


def _heights(f):
    """칸의 단계(잎 0, 부모 = 자식 단계 최대 + 1). 자식 번호 < 부모 번호."""
    if id(f) not in _HEIGHT:
        h = np.zeros(len(f.nodes), int)
        for v, nd in enumerate(f.nodes):
            p = nd["parent"]
            if p is not None: h[p] = max(h[p], h[v] + 1)
        _HEIGHT[id(f)] = h
    return _HEIGHT[id(f)]


def select_bf_z(f, lv, ps, budget, ltok):
    """11-25 후보 1: 칸 점수 = 칸 안 잎 경로 점수 평균을 '같은 단계 칸들' 안에서 표준화한 값(잎은 잎끼리, 부모는 부모끼리). 나머지는 칸 평균 우선순위와 같음(뿌리 제외)."""
    import heapq
    nodes = f.nodes; H = _heights(f); lo0, hi0 = min(lv), max(lv); d0 = nodes[lv[0]]["doc"]
    cs = np.concatenate([[0.0], np.cumsum([ps[i] * ltok[i] for i in range(lo0, hi0 + 1)])]); ct = np.concatenate([[0.0], np.cumsum(ltok[lo0:hi0 + 1])])
    mean = lambda v: (cs[nodes[v]["hi"] - lo0 + 1] - cs[nodes[v]["lo"] - lo0]) / (ct[nodes[v]["hi"] - lo0 + 1] - ct[nodes[v]["lo"] - lo0])  # noqa: E731
    cand = list(lv) + [v for v in range(f.n, len(nodes)) if nodes[v]["doc"] == d0 and nodes[v]["parent"] is not None]
    M = {v: (ps[v] if v < f.n else mean(v)) for v in cand}; Z = {}
    for h in set(H[v] for v in cand):
        vs = [v for v in cand if H[v] == h]; x = np.array([M[v] for v in vs]); mu, sd = x.mean(), x.std() + 1e-9
        for v, xv in zip(vs, x): Z[v] = (xv - mu) / sd
    covered, items, used = set(), [], 0.0
    h = [(-Z[i], i) for i in lv]; heapq.heapify(h)
    while h and used < budget:
        sc, v = heapq.heappop(h); nd = nodes[v]; lo, hi = nd["lo"], nd["hi"]
        if all(i in covered for i in range(lo, hi + 1)): continue
        add = sum(ltok[i] for i in range(lo, hi + 1) if i not in covered)
        if used + add > budget: continue
        items = [it for it in items if not (lo <= nodes[it]["lo"] and nodes[it]["hi"] <= hi)] + [v]
        used += add; covered |= set(range(lo, hi + 1))
        P = nd["parent"]
        if P is not None and P in Z: heapq.heappush(h, (-Z[P], P))
    return items, None


def path_scores(f, lv, qv, ltok):
    """같은 비중 경로 점수(잎 + 부모 + 조부모, 문서 전체 칸 제외) — p333_bfnr와 같은 정의."""
    nodes = f.nodes; s = {i: float(f.E[i] @ qv) for i in lv}; cache = {}
    def nsc(v):
        if v in s: return s[v]
        if v not in cache:
            if f.ok[v]: cache[v] = float(f.E[v] @ qv)
            else:
                lo, hi = nodes[v]["lo"], nodes[v]["hi"]; w = ltok[lo:hi + 1]; cache[v] = float(np.dot([s[i] for i in range(lo, hi + 1)], w) / w.sum())
        return cache[v]
    out = {}
    for i in lv:
        p1 = nodes[i]["parent"]; p2 = nodes[p1]["parent"] if p1 is not None else None
        if p2 is not None and nodes[p2]["parent"] is None: p2 = None
        if p1 is not None and nodes[p1]["parent"] is None: p1 = None
        xs = [s[i]] + [nsc(u) for u in (p1, p2) if u is not None]; out[i] = sum(xs) / len(xs)
    return out


_CENT, _BM = {}, {}


def leaf_centrality(f, d):
    """문서 d의 잎마다 다른 잎들과의 평균 코사인(질문과 무관). 허브(무엇과도 비슷한 일반적인 잎)일수록 큼."""
    key = (id(f), d)
    if key not in _CENT:
        lv = f.leaves_of[d]; E = f.E[lv]; S = E @ E.T; n = len(lv)
        _CENT[key] = (S.sum(1) - np.diag(S)) / max(n - 1, 1)
    return _CENT[key]


def leaf_bm25(f, d, texts, query):
    """문서 d의 잎들을 문서 집합으로 본 BM25(k1 = 1.2, b = 0.75 표준값). 소문자 단어 단위."""
    import re
    from collections import Counter
    key = (id(f), d)
    if key not in _BM:
        lv = f.leaves_of[d]; toks = [re.findall(r"\w+", texts[i].lower()) for i in lv]
        df = Counter(w for t in toks for w in set(t)); N = len(lv); avg = np.mean([len(t) for t in toks]) or 1.0
        _BM[key] = ([Counter(t) for t in toks], [len(t) for t in toks], {w: np.log((N - c + 0.5) / (c + 0.5) + 1) for w, c in df.items()}, avg)
    tf, ln, idf, avg = _BM[key]; qt = set(re.findall(r"\w+", query.lower()))
    return np.array([sum(idf.get(w, 0) * c[w] * 2.2 / (c[w] + 1.2 * (0.25 + 0.75 * l / avg)) for w in qt if w in c) for c, l in zip(tf, ln)], float)


def select_maxseg(f, lv, ps, budget, ltok):
    """11-25 최대 초과 구간: 잎 점수(경로 점수)를 문서 순서의 신호로 보고, 초과분 = 점수 − 문서 잎 점수 중앙값.
    남은 예산 안에서 초과분 합이 가장 큰 연속 구간(이미 담은 잎은 넘지 않음)을 담고 반복. 숫자 없음.
    → 잎 번호 목록(구간마다 문서 순서). 구간 찾기 = 누적합 + 창 최소값(덱), 문서 길이에 선형."""
    from collections import deque
    L = sorted(lv); med = float(np.median([ps[i] for i in L])); x = np.array([ps[i] - med for i in L]); w = np.array([ltok[i] for i in L], float)
    taken = np.zeros(len(L), bool); items, used = [], 0.0
    while used < budget:
        cap = budget - used; best = None; a = 0
        while a < len(L):                                           # 아직 안 담은 연속 구간(틈)마다
            if taken[a]: a += 1; continue
            b = a
            while b < len(L) and not taken[b]: b += 1
            P = np.concatenate([[0.0], np.cumsum(x[a:b])]); Wc = np.concatenate([[0.0], np.cumsum(w[a:b])])
            dq = deque(); lo = 0
            for j in range(1, b - a + 1):                           # 끝 j(구간 = [i, j)), 시작 i는 Wc[j] − Wc[i] ≤ cap
                while dq and P[dq[-1]] >= P[j - 1]: dq.pop()
                dq.append(j - 1)
                while Wc[j] - Wc[lo] > cap: lo += 1
                while dq and dq[0] < lo: dq.popleft()
                if dq and dq[0] < j:
                    i = dq[0]; val = P[j] - P[i]
                    if best is None or val > best[0]: best = (val, a + i, a + j)
            a = b
        if best is None: break
        _, i, j = best; items += [L[k] for k in range(i, j)]; taken[i:j] = True; used += w[i:j].sum()
    return items, None


def select_majority(f, lv, ps, budget, ltok, with_bf):
    """11-25 후보 2: 담은 잎이 부모 토큰의 과반을 덮으면 부모로 합침(위로 반복, 뿌리 제외). HiChunk Auto-Merge와 같은 원리, 기준 = 과반.
    with_bf=True(2a): 칸 평균 우선순위에 덧붙임 / False(2b): 잎만 경로 점수 순으로 찍고 넓히기는 과반 규칙으로만."""
    import heapq
    nodes = f.nodes; covered, items, used = set(), [], 0.0
    def tok_in(v): return sum(ltok[i] for i in range(nodes[v]["lo"], nodes[v]["hi"] + 1))
    def take(v):
        nonlocal items, used, covered
        lo, hi = nodes[v]["lo"], nodes[v]["hi"]; add = sum(ltok[i] for i in range(lo, hi + 1) if i not in covered)
        if used + add > budget: return False
        items = [it for it in items if not (lo <= nodes[it]["lo"] and nodes[it]["hi"] <= hi)] + [v]; used += add; covered |= set(range(lo, hi + 1)); return True
    def climb(v):
        P = nodes[v]["parent"]
        while P is not None and nodes[P]["parent"] is not None:
            lo, hi = nodes[P]["lo"], nodes[P]["hi"]; c = sum(ltok[i] for i in range(lo, hi + 1) if i in covered)
            if c * 2 <= tok_in(P) or not take(P): break
            P = nodes[P]["parent"]
    mean = lambda v: float(np.dot([ps[i] for i in range(nodes[v]["lo"], nodes[v]["hi"] + 1)], ltok[nodes[v]["lo"]:nodes[v]["hi"] + 1]) / tok_in(v))  # noqa: E731
    h = [(-ps[i], i) for i in lv]; heapq.heapify(h)
    while h and used < budget:
        sc, v = heapq.heappop(h)
        if all(i in covered for i in range(nodes[v]["lo"], nodes[v]["hi"] + 1)): continue
        if not take(v): continue
        climb(v)
        P = nodes[v]["parent"]
        if with_bf and P is not None and nodes[P]["parent"] is not None: heapq.heappush(h, (-mean(P), P))
    return items, None


def select_bestfirst(f, lv, ps, budget, ltok, newonly=False, allnodes=False, noroot=False, nodescore=None, maxnew=False):
    """찍기와 넓히기를 한 줄로(11-23): 후보 줄 = 모든 잎(경로 점수). 최고 후보를 꺼내 예산에 들면 담고, 그 부모를 후보로 넣음
    (부모 점수 = 부모 칸 안 잎들의 경로 점수 평균; newonly면 아직 안 담은 부분만의 평균). 문턱 없음."""
    import heapq
    nodes = f.nodes; covered, items, used = set(), [], 0.0
    def pscore(v):
        if nodescore is not None and v >= f.n: return float(nodescore(v))   # 11-24: 칸 점수를 칸 자체(임베딩·경로)로
        if maxnew and v >= f.n:                                              # 11-25 후보 3: 부모 점수 = 아직 안 담은 잎 중 최고
            rest = [ps[i] for i in range(nodes[v]["lo"], nodes[v]["hi"] + 1) if i not in covered]; return max(rest) if rest else -9.0
        lo, hi = nodes[v]["lo"], nodes[v]["hi"]; idx = [i for i in range(lo, hi + 1) if not (newonly and i in covered)]
        if not idx: return -9.0
        w = ltok[idx]; return float(np.dot([ps[i] for i in idx], w) / w.sum())
    h = [(-ps[i], i) for i in lv]
    if allnodes:                                                 # 처음부터 모든 칸이 같은 점수(칸 안 잎 경로 점수 평균)로 경쟁
        d0 = nodes[lv[0]]["doc"]
        h += [(-pscore(v), v) for v in range(f.n, len(nodes)) if nodes[v]["doc"] == d0 and nodes[v]["tok"] <= budget]
    heapq.heapify(h)
    while h and used < budget:
        sc, v = heapq.heappop(h); nd = nodes[v]; lo, hi = nd["lo"], nd["hi"]
        if all(i in covered for i in range(lo, hi + 1)): continue
        if (newonly or maxnew) and v >= f.n:
            cur = pscore(v)
            if cur < -sc - 1e-9:                                 # 담은 부분이 바뀌어 점수가 낮아졌으면 다시 넣음
                heapq.heappush(h, (-cur, v)); continue
        add = sum(ltok[i] for i in range(lo, hi + 1) if i not in covered)
        if used + add > budget: continue
        items = [it for it in items if not (lo <= nodes[it]["lo"] and nodes[it]["hi"] <= hi)] + [v]
        used += add; covered |= set(range(lo, hi + 1))
        P = nd["parent"]
        if P is not None and not (noroot and nodes[P]["parent"] is None): heapq.heappush(h, (-pscore(P), P))   # noroot: 문서 전체 칸은 후보에서 뺌
    return items, None


def select_bestfirst_cov(f, lv, ps, budget, ltok):
    """11-28 추천 2(Lin & Bilmes 2011의 군집 √ 보상을 트리 절로): select_bestfirst(noroot)와 같되 우선순위 = √(m_C + r) − √(m_C).
    r = 후보 점수(잎 경로 점수 / 칸은 칸 안 잎 경로 점수 토큰 가중 평균, 0 아래는 0), C = 후보의 절(잎의 조부모, 뿌리면 부모, 없으면 자기;
    후보가 그 절보다 크면 자기 자신), m_C = 그 절에서 이미 담은 후보 점수 합. 늦은 재평가(꺼낸 값이 낮아졌으면 다시 넣음). 손잡이 없음."""
    import heapq
    nodes = f.nodes; covered, items, used, m = set(), [], 0.0, {}
    def sec(i):
        p1 = nodes[i]["parent"]; p2 = nodes[p1]["parent"] if p1 is not None else None
        for u in (p2, p1):
            if u is not None and nodes[u]["parent"] is not None: return u
        return i
    def cl(v):
        c = sec(nodes[v]["lo"]) if v >= f.n else sec(v)
        return c if nodes[c]["lo"] <= nodes[v]["lo"] and nodes[v]["hi"] <= nodes[c]["hi"] else v
    def rel(v):
        if v < f.n: return max(ps[v], 0.0)
        lo, hi = nodes[v]["lo"], nodes[v]["hi"]; w = ltok[lo:hi + 1]; return max(float(np.dot([ps[i] for i in range(lo, hi + 1)], w) / w.sum()), 0.0)
    taken = {}                                                       # 담긴 후보 → 그 점수(부모가 자식을 대체하면 자식 몫을 뺌)
    def inside(v): return [it for it in items if nodes[v]["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= nodes[v]["hi"] and it != v]
    def gain(v):                                                     # 대체될 자기 안 후보들의 몫은 빼고 잼(부모로 넓히기가 막히지 않게)
        a = max(m.get(cl(v), 0.0) - sum(taken[it] for it in inside(v) if cl(it) == cl(v)), 0.0); return np.sqrt(a + rel(v)) - np.sqrt(a)
    h = [(-gain(i), i) for i in lv]; heapq.heapify(h)
    while h and used < budget:
        g, v = heapq.heappop(h); nd = nodes[v]; lo, hi = nd["lo"], nd["hi"]
        if all(i in covered for i in range(lo, hi + 1)): continue
        cur = gain(v)
        if cur < -g - 1e-12: heapq.heappush(h, (-cur, v)); continue
        add = sum(ltok[i] for i in range(lo, hi + 1) if i not in covered)
        if used + add > budget: continue
        for it in inside(v):
            m[cl(it)] = m.get(cl(it), 0.0) - taken.pop(it)
        items = [it for it in items if not (lo <= nodes[it]["lo"] and nodes[it]["hi"] <= hi)] + [v]
        used += add; covered |= set(range(lo, hi + 1)); c = cl(v); taken[v] = rel(v); m[c] = m.get(c, 0.0) + taken[v]
        P = nd["parent"]
        if P is not None and nodes[P]["parent"] is not None: heapq.heappush(h, (-gain(P), P))
    return items, None


def select_window(f, lv, order, budget, ltok, k=None, bound=None):
    """위치 기반 범위(11-23, INEX·SCAR): 찍은 잎에서 가까운 잎부터 이어 붙임(질문 유사도 안 씀).
    k: 앞뒤 최대 k개(트리 무시) / bound: 'P'(부모 칸 경계) 'G'(조부모 칸 경계) 안에서만 / 'Pwhole': 부모 칸 통째(예산에 들면)."""
    nodes = f.nodes; pos = {l: i for i, l in enumerate(lv)}; chosen, used, covered = [], 0.0, set()
    for leaf in order:
        if used >= budget: break
        if leaf in covered: continue
        lo, hi = 0, len(lv) - 1
        if bound in ("P", "G", "Pwhole"):
            u = nodes[leaf]["parent"]
            if bound == "G" and u is not None and nodes[u]["parent"] is not None: u = nodes[u]["parent"]
            if u is not None: lo, hi = pos[nodes[u]["lo"]], pos[nodes[u]["hi"]]
            else: lo = hi = pos[leaf]
        p0 = pos[leaf]; seq = [p0]
        for d in range(1, len(lv)):
            if k is not None and d > k: break
            if p0 - d < lo and p0 + d > hi: break
            if p0 - d >= lo: seq.append(p0 - d)
            if p0 + d <= hi: seq.append(p0 + d)
        cand = [lv[i] for i in seq if lv[i] not in covered]
        if bound == "Pwhole":
            if used + sum(ltok[c] for c in cand) > budget: cand = [leaf] if leaf not in covered else []
        for c in cand:
            if used + ltok[c] > budget: break
            chosen.append(c); used += ltok[c]; covered.add(c)
        covered.add(leaf)
    chosen.sort()
    return chosen, None


def select_high(f, order, budget, s, ltok, tau=0.05):
    """올라가기 일반화(11-23): 첫 실패에서 멈추지 않고, 예산 안 조상들 중 '잎 평균 ≥ 찍은 잎 − tau'를 만족하는 가장 높은 칸을 고름."""
    nodes = f.nodes; items, used, covered = [], 0, set()
    for leaf in order:
        if used >= budget: break
        if leaf in covered: continue
        best, P = leaf, nodes[leaf]["parent"]
        while P is not None:
            lo, hi = nodes[P]["lo"], nodes[P]["hi"]; w = ltok[lo:hi + 1]
            ins = [it for it in items if lo <= nodes[it]["lo"] and nodes[it]["hi"] <= hi]
            if used + nodes[P]["tok"] - sum(nodes[it]["tok"] for it in ins) > budget: break
            if float((s[lo:hi + 1] * w).sum() / max(w.sum(), 1)) >= s[leaf] - tau: best = P
            P = nodes[P]["parent"]
        Nn = nodes[best]; ins = [it for it in items if Nn["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= Nn["hi"]]
        if ins:
            pos = min(items.index(it) for it in ins); items = [it for it in items if it not in ins]; items.insert(pos, best)
        else:
            items.append(best)
        used += Nn["tok"] - sum(nodes[it]["tok"] for it in ins); covered |= set(range(Nn["lo"], Nn["hi"] + 1))
    return items, None


def select_greedy(f, order, budget, p, ltok, nanch=20):
    nodes = f.nodes; cand = set()
    for leaf in order[:nanch]:
        v = leaf
        while v is not None and nodes[v]["tok"] <= budget:
            cand.add(v); v = nodes[v]["parent"]
    chosen, used = [], 0.0
    def inside(a, b):
        return nodes[b]["lo"] <= nodes[a]["lo"] and nodes[a]["hi"] <= nodes[b]["hi"]
    while True:
        best, bv = None, -1.0
        for c in cand:
            if any(inside(c, x) for x in chosen):
                continue
            ins = [x for x in chosen if inside(x, c)]
            cost = nodes[c]["tok"] - sum(nodes[x]["tok"] for x in ins)
            if cost <= 0 or used + cost > budget:
                continue
            gain = p[nodes[c]["lo"]:nodes[c]["hi"] + 1].sum() - sum(p[nodes[x]["lo"]:nodes[x]["hi"] + 1].sum() for x in ins)
            if gain / cost > bv:
                best, bv = c, gain / cost
        if best is None:
            break
        ins = [x for x in chosen if inside(x, best)]; chosen = [x for x in chosen if x not in ins] + [best]
        used += nodes[best]["tok"] - sum(nodes[x]["tok"] for x in ins)
    covered = set()
    for x in chosen:
        covered |= set(range(nodes[x]["lo"], nodes[x]["hi"] + 1))
    for leaf in order:
        if leaf not in covered and used + nodes[leaf]["tok"] <= budget:
            chosen.append(leaf); used += nodes[leaf]["tok"]; covered.add(leaf)
    chosen.sort(key=lambda x: order.index(x) if x in order else min(order.index(i) for i in range(nodes[x]["lo"], nodes[x]["hi"] + 1) if i in order))
    return chosen, None


def _work(args):
    from rag import climb
    from bench import retrieval as BR
    gname, ks = args; f, texts, texts_all, qas, Q, ds, llama, ltok = (W[k] for k in ("f", "texts", "texts_all", "qas", "Q", "ds", "llama", "ltok"))
    out = {B: [] for B in BUD}
    for k in ks:
        q = qas[k]; qv = Q[k]; d = q["_id"]; lv = f.leaves_of[d]
        if "~qp" in gname:                                       # 11-28 추천 1: 질문에서 문서 주제 방향 빼기 q' = q − (q·μ̂)μ̂, μ̂ = 문서 잎 임베딩 평균 방향(손잡이 없음)
            mu = W.setdefault("MU", {})
            if d not in mu:
                m_ = f.E[sorted(lv)].mean(0); mu[d] = (m_ / np.linalg.norm(m_)).astype(np.float32)
            qv = qv - float(qv @ mu[d]) * mu[d]; qv = (qv / np.linalg.norm(qv)).astype(np.float32)
        if "~prf" in gname:                                      # 11-25 트리 기반 질문 넓히기: 같은 비중 경로 점수 1등 잎의 (부모) 칸 임베딩을 질문에 같은 비중으로 더함
            ps0 = path_scores(f, lv, qv, ltok); top = max(lv, key=lambda i: ps0[i])
            src = top if "~prfL" in gname else (f.nodes[top]["parent"] if f.nodes[top]["parent"] is not None and f.ok[f.nodes[top]["parent"]] else top)
            qv = qv + f.E[src]; qv = (qv / np.linalg.norm(qv)).astype(np.float32)
        s = np.full(f.n, -9.0); s[lv] = f.E[lv] @ qv
        if "~hub" in gname:                                       # 11-25 일반적인 잎 깎기: 잎 점수 − (그 잎의 문서 안 평균 유사도 − 문서 평균)(질문과 무관한 고정 보정)
            Cc = leaf_centrality(f, d); s[lv] = s[lv] - (Cc - Cc.mean())
        if "~bm" in gname:                                       # 11-25 하이브리드: 문서 안에서 코사인·BM25를 각각 표준화해 같은 비중으로 평균 → 코사인 척도로 되돌림
            bmv = leaf_bm25(f, d, texts, q["input"]); cs_ = s[lv]; zc = (cs_ - cs_.mean()) / (cs_.std() + 1e-9); zb = (bmv - bmv.mean()) / (bmv.std() + 1e-9)
            s[lv] = cs_.mean() + cs_.std() * (zc + zb) / 2
        order = [lv[int(x)] for x in np.argsort(-s[lv], kind="stable")[:128]]
        st = qstats(s[lv], ltok[lv])
        if (gname[0] in "ps" and gname[1:4].isdigit()) or (gname[0] == "g" and (gname[1].isdigit() or gname[1] == "e")):
            w0, w1, w2 = (int(c) / 10 for c in gname[1:4]) if gname[0] != "g" else (1, 0, 0); nodes = f.nodes; cache = {}
            lam = (1.0 if gname[1] == "e" else int(gname[1]) / 10) if gname[0] == "g" else None
            def nsc(v):
                if v not in cache:
                    if v < f.n:
                        cache[v] = s[v]
                    elif f.ok[v]:
                        cache[v] = float(f.E[v] @ qv)
                    else:
                        lo, hi = nodes[v]["lo"], nodes[v]["hi"]; ww = ltok[lo:hi + 1]; cache[v] = float((s[lo:hi + 1] * ww).sum() / max(ww.sum(), 1))
                return cache[v]
            def anc_tok(v, t):
                u = nodes[v]["parent"]
                while u is not None and nodes[u]["tok"] < t:
                    u = nodes[u]["parent"]
                return u
            def pathsc(v):
                if lam is not None:                                   # 뿌리까지 모든 조상, 한 단계 멀어질 때마다 λ배
                    ws, val, wk, u = 0.0, 0.0, 1.0, v
                    while u is not None:
                        ws += wk; val += wk * nsc(u); wk *= lam; u = nodes[u]["parent"]
                    return val / ws
                if "ca" in gname.split("_", 1)[1]:                  # 11-24 방법 2-A: 부모 = 잎 상한(200)을 넘는 첫 조상, 조부모 = 그 부모
                    p1 = anc_tok(v, 201); p2 = nodes[p1]["parent"] if p1 is not None else None
                elif gname[0] == "s":                                  # 크기 기준 조상(300토큰 이상, 1,200토큰 이상)
                    p1 = anc_tok(v, 300); p2 = anc_tok(v, 1200)
                    if p2 == p1: p2 = nodes[p1]["parent"] if p1 is not None else None
                else:
                    p1 = nodes[v]["parent"]; p2 = nodes[p1]["parent"] if p1 is not None else None
                if "nr" in gname:                                    # 11-24: 문서 전체(뿌리) 칸은 조상 점수에서 뺌
                    if p2 is not None and nodes[p2]["parent"] is None: p2 = None
                    if p1 is not None and nodes[p1]["parent"] is None: p1 = None
                anc = [nsc(u) for u in (p1, p2) if u is not None]
                if "~h" in gname and anc:                             # 11-28 동질성 가중(Bendersky–Kurland h[interPsg]를 트리 경로로): 조상 a의 비중 = 동질성
                    hs_ = [W["H"].get(u, 1.0) for u in (p1, p2) if u is not None]
                    if "~hw" in gname:                                 # 가중 평균: 잎 1, 조상 h(raw 평균 쌍별 코사인)
                        return (nsc(v) + sum(h * a for h, a in zip(hs_, anc))) / (1 + sum(hs_))
                    if "~hb" in gname:                                 # 아래→위 보간: s ← r·조상 + (1−r)·s, r = 같은 문서·비슷한 크기 칸 중 동질성 백분위
                        rs_ = [W["HR"].get(u, 1.0) for u in (p1, p2) if u is not None]; x = nsc(v)
                        for r_, a in zip(rs_, anc): x = r_ * a + (1 - r_) * x
                        return x
                if "~amax" in gname: return max([nsc(v)] + anc)                     # 11-25 가장 잘 맞는 조상(2105.09297 발상): max(잎, 부모, 조부모)
                if "~lmax" in gname: return (nsc(v) + max(anc)) / 2 if anc else nsc(v)   # 11-25 잎 + 가장 잘 맞는 조상
                ws, val = w0, w0 * nsc(v)
                if p1 is not None:
                    ws += w1; val += w1 * nsc(p1)
                if p2 is not None:
                    ws += w2; val += w2 * nsc(p2)
                return val / ws
            ps = {i: pathsc(i) for i in lv}
            if "~n" in gname:                                    # 11-23 이웃 문맥 섞기: 0.5·경로 점수 + 0.5·앞뒤 w잎 경로 점수 평균
                wn = int(gname.split("~n")[1][0]); slv = sorted(lv); ps0 = dict(ps)
                for j, i in enumerate(slv):
                    nb = [ps0[slv[t]] for t in range(max(0, j - wn), min(len(slv), j + wn + 1)) if t != j]
                    ps[i] = 0.5 * ps0[i] + 0.5 * (np.mean(nb) if nb else ps0[i])
            order = sorted(lv, key=lambda i: -ps[i])[:128]
            inner = gname.split("_", 1)[1].split("~")[0]
            for B in BUD:
                if inner in ("bf", "bfnew", "bfall", "bfnr", "bfnrca"):
                    items, over = select_bestfirst(f, lv, ps, B, ltok, inner == "bfnew", inner == "bfall", inner.startswith("bfnr"))
                elif inner == "bfnrcov":                          # 11-28 추천 2: 절 단위 줄어드는 보상
                    items, over = select_bestfirst_cov(f, lv, ps, B, ltok)
                elif inner == "nrseg":                            # 11-25 최대 초과 구간
                    items, over = select_maxseg(f, lv, ps, B, ltok)
                elif inner in ("bfnrmaj", "nrmaj"):                # 11-25 후보 2a(칸 평균 + 과반 합침) / 2b(잎만 찍고 과반 합침)
                    items, over = select_majority(f, lv, ps, B, ltok, inner == "bfnrmaj")
                elif inner == "bfnrz":                           # 11-25 후보 1: 같은 단계끼리 표준화한 칸 점수
                    items, over = select_bf_z(f, lv, ps, B, ltok)
                elif inner == "bfnrmx":                          # 11-25 후보 3: 부모 = 안 담은 잎 중 최고
                    items, over = select_bestfirst(f, lv, ps, B, ltok, noroot=True, maxnew=True)
                elif inner == "bfnodenr":                        # A: 잎 = 잎 자체 유사도, 칸 = 칸 글 임베딩 유사도(문서 전체 제외)
                    items, over = select_bestfirst(f, lv, {i: s[i] for i in lv}, B, ltok, noroot=True, nodescore=nsc)
                elif inner == "bfnpnr":                          # B: 모든 칸이 자기 경로 점수(칸 + 부모 + 조부모)
                    items, over = select_bestfirst(f, lv, ps, B, ltok, noroot=True, nodescore=pathsc)
                elif inner.startswith("win") or inner in ("par", "cwP", "cwG"):
                    kk = int(inner[3:]) if inner.startswith("win") else None
                    bd = {"par": "Pwhole", "cwP": "P", "cwG": "G"}.get(inner)
                    items, over = select_window(f, sorted(lv), order, B, ltok, kk, bd)
                elif inner == "mx05":
                    items, over = select_high(f, order, B, s, ltok, 0.05)
                elif inner == "path05":
                    items, over = select_gen(f, order, B, lambda P, cur, anchor: pathsc(P) >= ps[anchor] - 0.05)
                elif inner.startswith("prune"):
                    items, over = select_prune(f, order, B, s, ltok, 0.05, 1 if inner == "prunegap" else 0)
                elif inner.startswith("pm") or inner == "pprune":     # 11-23 경로 점수로 범위 판단(찍기와 같은 원리)
                    psa = np.full(f.n, -9.0); psa[lv] = [ps[i] for i in lv]
                    if inner == "pprune":
                        items, over = select_prune(f, order, B, psa, ltok, 0.05, 0)
                    else:
                        tau = int(inner[2:]) / 100
                        def gpm(P, cur, anchor):
                            lo, hi = nodes[P]["lo"], nodes[P]["hi"]; ww = ltok[lo:hi + 1]
                            return float((psa[lo:hi + 1] * ww).sum() / max(ww.sum(), 1)) >= psa[anchor] - tau
                        items, over = select_gen(f, order, B, gpm)
                else:
                    items, over = select_gen(f, order, B, make_gate(inner, f, s, ltok, st, qv, None))
                ctx = climb.render(f, texts_all, items, over, llama, B, texts)
                if W.get("full"):
                    import grid as GR
                    from bench.hichunk_official import normalize_answer as NA
                    out[B].append(dict(GR.ctx_metrics(ds, q, ctx, BR, NA), **({'ctx': ctx} if os.environ.get('IMP_DUMPCTX') else {})))  # 11-25 생성 평가용 문맥 저장
                else:
                    out[B].append(BR.erec(ds, [q], [ctx.replace(". ", ".")])[0])
            continue
        T = 0.1 if gname.endswith("10") or "lift10" in gname else 0.05
        p = np.zeros(f.n); z = np.exp((s[lv] - s[lv].max()) / T); p[lv] = z / z.sum()
        for B in BUD:
            if gname.startswith("greedy"):
                items, over = select_greedy(f, order, B, p, ltok)
            else:
                items, over = select_gen(f, order, B, make_gate(gname, f, s, ltok, st, qv, p))
            ctx = climb.render(f, texts_all, items, over, llama, B, texts)
            if W.get("full"):
                import grid as GR
                from bench.hichunk_official import normalize_answer as NA
                out[B].append(dict(GR.ctx_metrics(ds, q, ctx, BR, NA), **({'ctx': ctx} if os.environ.get('IMP_DUMPCTX') else {})))  # 11-25 생성 평가용 문맥 저장
            else:
                out[B].append(BR.erec(ds, [q], [ctx.replace(". ", ".")])[0])
    return gname, ks, out


def run_gates(tree, ds, gates, memo, llama, count, nproc=NPROC, full=False):
    path = OUT / (f"full_{ds}_{tree}.json" if full else f"gates_{ds}_{tree}.json")
    done = json.loads(path.read_text()) if path.exists() else {}
    todo = [g for g in gates if g not in done]
    if os.environ.get("IMP_DUMPCTX"):                                   # 11-25 생성 평가: 문맥을 별도 파일에(본 결과 파일은 건드리지 않음)
        (OUT / "ctx").mkdir(exist_ok=True); path = OUT / "ctx" / f"ctx_{ds}_{tree}.json"; done = {}; todo = list(gates)
    if not todo:
        log(f"규칙 {ds}/{tree} 모두 있음"); return
    from bench import data as D
    import grid as GR
    if ds == "gutenqa25":
        if "gutenqa25" not in D.NAMES:
            D.NAMES = tuple(D.NAMES) + ("gutenqa25",)
        D.ERE_BRANCH["gutenqa25"] = "HiCBench"
        texts_all = D.load(ds)[0]
    elif ds[-1] in "SNP":
        GR.register(ds[:-1])
        texts_all = pickle.loads((CACHE / f"{ds}_units.pkl").read_bytes())[0]
    else:
        texts_all = pickle.loads((CACHE / "p2_hicbench_nohead.pkl").read_bytes())[0]
    _, qas_all = D.load(ds[:-1] if ds[-1] in "SNP" else ds)
    o = pickle.loads((CACHE / f"imp_forest_{ds}_{tree}.pkl").read_bytes()); f = o["f"]
    docs = set(f.leaves_of); qas = [q for q in qas_all if q["_id"] in docs]
    if os.environ.get("IMP_LIMIT"):
        qas = qas[:int(os.environ["IMP_LIMIT"])]; path = OUT / f"SMOKE_gates_{ds}_{tree}.json"; done = {}
    Q = np.asarray(memo([q["input"].lower() for q in qas]), np.float32)
    if any("~h" in g for g in todo):                                    # 11-28 동질성(질문 무관): 칸 안 잎 임베딩 평균 쌍별 코사인 + 같은 문서·비슷한 크기(0.5~2배) 칸 중 백분위
        Hc, HR, nd_ = {}, {}, f.nodes; bydoc = {}
        for v in range(len(nd_)):
            lo, hi = nd_[v]["lo"], nd_[v]["hi"]
            if hi > lo and nd_[v]["parent"] is not None:
                X = f.E[lo:hi + 1]; m = hi - lo + 1; Hc[v] = float((X @ X.T).sum() - m) / (m * (m - 1)); bydoc.setdefault(nd_[v]["doc"], []).append(v)
        for d_, vs in bydoc.items():
            tk_ = np.array([nd_[v]["tok"] for v in vs]); hv = np.array([Hc[v] for v in vs])
            for j, v in enumerate(vs):
                m_ = (tk_ >= 0.5 * tk_[j]) & (tk_ <= 2 * tk_[j]); HR[v] = float(np.mean(hv[m_] <= hv[j]))
        W.update(H=Hc, HR=HR)
    W.update(full=full, f=f, texts=o["texts"], texts_all=texts_all, qas=qas, Q=Q, ds=ds[:-1] if ds[-1] in "SNP" else ds, llama=llama, ltok=np.array([f.nodes[i]["tok"] for i in range(f.n)], float))
    chunks = [list(range(i, len(qas), nproc * 2)) for i in range(nproc * 2)]
    t0 = time.time()
    with get_context("fork").Pool(nproc, maxtasksperchild=20) as pool:
        res = {g: {B: [None] * len(qas) for B in BUD} for g in todo}
        for g, ks, out in pool.imap_unordered(_work, [(g, c) for g in todo for c in chunks]):
            for B in BUD:
                for k, v in zip(ks, out[B]):
                    res[g][B][k] = v
    for g in todo:
        done[g] = {str(B): res[g][B] for B in BUD}
    done["_q_doc"] = [q["_id"] for q in qas]; done["_q_T"] = ["T2" if "T2" in (q.get("all_classes") or []) else "T1" for q in qas]
    tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(done)); os.replace(tmp, path)
    A = fold_a(done["_q_doc"]) if ds.startswith("hicbench") else np.ones(len(qas), bool)
    for g in todo:
        val = lambda x: x["erec"] if isinstance(x, dict) else x  # noqa: E731
        sc = [100 * np.mean(np.array([val(x) for x in done[g][str(B)]])[A]) for B in BUD]
        log(f"규칙 {ds}/{tree}/{g}: A {sc[0]:.1f}/{sc[1]:.1f}/{sc[2]:.1f} 평균 {np.mean(sc):.1f}")
    log(f"규칙 {ds}/{tree} {len(todo)}개 {time.time() - t0:.0f}s")
    W.clear(); gc.collect()


def fold_a(q_doc):
    docs = sorted(set(q_doc)); par = {d: i % 2 for i, d in enumerate(docs)}
    return np.array([par[d] == 0 for d in q_doc])


def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode, make_token_counter
    from rag import chunks as C
    mode = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    memo = C.memo_encode(make_encode(load_embedder())); count = make_token_counter()
    if mode == "proxy":
        run_proxy(memo)
    elif mode == "forest":
        make_forest_v(sys.argv[2], sys.argv[3], memo, llama, count)
    elif mode in ("gates", "full"):
        gates = sys.argv[4].split(",") if len(sys.argv) > 4 else GATES
        run_gates(sys.argv[2], sys.argv[3], gates, memo, llama, count, full=(mode == "full"))
    log("ALLDONE")


if __name__ == "__main__":
    main()
