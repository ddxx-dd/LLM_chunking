"""트리 구조 평가(2026-11-25, 검색 없이 정답 목차 기준). 단위 = 문장(P 캐시), 잎 상한 200.
 ① 경계: 정답 제목이 잎 시작인 비율, 제목이 잎 가운데 섞인 비율
 ② 부모 = 절: 정답 절(단계별)이 트리 칸(잎 포함) 하나와 토큰 겹침 ≥ 0.9인 비율
 ③ 부모 깨끗함: 잎의 부모 칸 중 잎과 같은 (가장 깊은) 정답 절에 속한 토큰 비율, 부모 크기
 ④ 깊이: 잎 깊이, 자식 수
데이터: HiCBench 평가 110편·Qasper('#' 단계), GutenQA(CHAPTER, 1단계). 사용: python tree_eval.py 방식1,방식2,...
"""
import pickle, re, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree"): sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)
STRIP = lambda l: re.sub(r'^( *#*)*', '', l, count=1) if re.match(r'^( *#*)*', l)[0].strip() != '' else l  # noqa: E731


def gold(orig, text, kind):
    """→ [(시작 글자, 단계)] 제거된 글 기준. kind '#' = 줄 앞 '#' 개수, 'ch' = CHAPTER 줄(1단계)."""
    heads, pos, out = [], 0, []
    for l in orig.split("\n"):
        s = STRIP(l) if kind == "#" else l
        if kind == "#":
            m = re.match(r"^ *(#+)\s", l)
            if m and s.strip(): heads.append((pos + len(s) - len(s.lstrip()), len(m.group(1))))
        elif re.match(r"^\s*(CHAPTER|Chapter|BOOK|PART)\b", l): heads.append((pos + len(l) - len(l.lstrip()), 1))
        out.append(s); pos += len(s) + 1
    if kind == "#": assert "\n".join(out) == text, "제거 규칙 불일치"
    return heads


def profile(V):
    """11-25 2차 유사도: 문장 = 문서 안 모든 문장과의 코사인 행(행 평균을 빼고 길이 1로)."""
    S = V @ V.T; S = S - S.mean(1, keepdims=True); return S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-12)


def build(V, tk, how):
    import bu_lab as BU, cands as K
    if how.endswith("@p"): V = profile(np.asarray(V, np.float64)); how = how[:-2]
    if how == "round":
        nodes, root = BU.rounds(V, tk, "ptr"); lv, inner = K.cut(nodes, root, tk.astype(int), 200)
    elif how == "rcon":
        nodes, root = BU.rounds(V, tk, "rcon"); lv, inner = K.cut(nodes, root, tk.astype(int), 200)
    elif how == "seq":
        nodes, root = BU.seq_tree(V, tk); lv, inner = K.cut(nodes, root, tk.astype(int), 200)
    elif how == "agg":
        nodes, root = BU.rounds(V, tk, "agg_avg"); lv, inner = K.cut(nodes, root, tk.astype(int), 200)
    elif how.startswith("aggflat"):                                       # aggflat / aggflat_cos(평균 벡터 코사인) / aggall(펴기 없음 = agg와 같아야 함)
        lv, inner = BU.agg_flat(V, tk, 200, "cos" if how.endswith("_cos") else "avg", "median")
    elif how in ("aggR2", "aggR4"):
        lv, inner = BU.agg_flat(V, tk, 200, "avg", {"aggR2": "parent", "aggR4": "kids"}[how])
    elif how == "aggall":
        lv, inner = BU.agg_flat(V, tk, 200, "avg", "all")
    else: lv, inner = BU.leaf_then_rounds(V, tk, 200, how)
    N = [{"lo": a, "hi": b, "kids": []} for a, b in lv]
    for ch in inner:
        ks = [x[1] if x[0] == "L" else len(lv) + x[1] for x in ch]; N.append({"lo": N[ks[0]]["lo"], "hi": N[ks[-1]]["hi"], "kids": ks})
    par = {k: v for v, nd in enumerate(N) for k in nd["kids"]}
    return N, len(lv), par


def evaluate(ds, kind, hows, ndoc=None):
    from bench import data as D
    import grid as GR
    base = ds[:-1]; GR.register(base); docs0, _ = D.load(base)
    texts, U = pickle.loads((HERE / f"cache/{ds}_units.pkl").read_bytes())
    use = sorted(U)
    if base == "hicbench": dev = set(sorted(docs0)[::6][:20]); use = [d for d in use if d not in dev]
    use = use[:ndoc] if ndoc else use
    R = {h: {"start": [], "mix": [], "sec": {}, "pp": [], "psz": [], "gp": [], "gsz": [], "dep": [], "kids": [], "leaf": []} for h in hows}
    for d in use:
        us, V, tk = U[d]; tk = tk.astype(float); hs = gold(docs0[d], texts[d], kind)
        if len(hs) < 2: continue
        st = np.array([u["main"][0] for u in us]); n = len(us)
        hu = [(int(np.searchsorted(st, a, side="right") - 1), lvl) for a, lvl in hs]
        hu = sorted({(u, l) for u, l in hu if u >= 0})
        secs = []                                                        # (시작 단위, 끝 단위, 단계)
        for i, (u, l) in enumerate(hu):
            e = next((hu[j][0] - 1 for j in range(i + 1, len(hu)) if hu[j][1] <= l), n - 1)
            if e >= u: secs.append((u, e, l))
        deep = np.full(n, -1)                                            # 단위마다 가장 깊은 정답 절 번호
        for k, (a, b, l) in sorted(enumerate(secs), key=lambda z: z[1][2]):
            deep[a:b + 1] = k
        cs = np.concatenate([[0], np.cumsum(tk)]); T = lambda a, b: cs[b + 1] - cs[a]  # noqa: E731
        for h in hows:
            N, nl, par = build(V, tk, h); r = R[h]
            ls = {N[i]["lo"] for i in range(nl)}
            r["start"] += [u in ls for u, _ in hu if u > 0]; r["mix"] += [any(N[i]["lo"] < u <= N[i]["hi"] for i in range(nl)) for u, _ in hu if u > 0]
            for a, b, l in secs:
                if T(a, b) < 200:                                           # 작은 절: 잎 하나 안에 온전히 들어 있나(쪼개지지 않음)
                    r.setdefault("small", []).append(any(N[i]["lo"] <= a and b <= N[i]["hi"] for i in range(nl)))
                    continue
                best = max((T(max(a, nd["lo"]), min(b, nd["hi"])) if min(b, nd["hi"]) >= max(a, nd["lo"]) else 0) / (T(min(a, nd["lo"]), max(b, nd["hi"]))) for nd in N)
                r["sec"].setdefault(min(l, 3), []).append(best >= 0.9); r.setdefault("big", []).append(best)
            for i in range(nl):
                r["leaf"].append(T(N[i]["lo"], N[i]["hi"])); dep, v = 0, i
                while v in par: v = par[v]; dep += 1
                r["dep"].append(dep)
                for key, anc in (("pp", par.get(i)), ("gp", par.get(par.get(i)) if par.get(i) is not None else None)):
                    if anc is None or anc == len(N) - 1: continue
                    a, b = N[anc]["lo"], N[anc]["hi"]; sid = deep[N[i]["lo"]]
                    same = sum(tk[x] for x in range(a, b + 1) if deep[x] == sid) if sid >= 0 else 0
                    r[key].append(same / T(a, b)); r["psz" if key == "pp" else "gsz"].append(T(a, b))
            r["kids"] += [len(nd["kids"]) for nd in N[nl:]]
    print(f"\n### {ds} ({len(use)}편)")
    print("| 방식 | 제목=잎 시작 | 작은 절(<200)이 잎 하나에 온전 | 큰 절(≥200)=칸 1 / 2 / 3단계+ | 큰 절 겹침 평균 | 부모 같은 절 비율·크기 | 조부모 같은 절 비율·크기 | 잎 평균 | 잎 깊이 | 자식 수 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for h in hows:
        r = R[h]; sec = " / ".join(f"{100*np.mean(r['sec'][k]):.0f}%" if k in r["sec"] else "–" for k in (1, 2, 3))
        print(f"| {h} | {100*np.mean(r['start']):.0f}% | {100*np.mean(r.get('small', [np.nan])):.0f}% | {sec} | {np.mean(r.get('big', [np.nan])):.2f} | {100*np.mean(r['pp']):.0f}%·{np.median(r['psz']):.0f} | {100*np.mean(r['gp']):.0f}%·{np.median(r['gsz']):.0f} | {np.mean(r['leaf']):.0f} | {np.median(r['dep']):.0f} | {np.mean(r['kids']):.1f} |")


if __name__ == "__main__":
    hows = sys.argv[1].split(",")
    evaluate("hicbenchP", "#", hows); evaluate("qasperP", "#", hows, 300); evaluate("gutenqa25P", "ch", hows)
