"""우리 트리 vs HiChunk 경계 비교(2026-11-20): 잎 크기, 실제 절 경계를 품은 잎 비율, 제목 줄=잎 시작 비율, 실제 절과 칸 IoU.
사용: python compare_boundaries.py [트리 이름, 기본 base]  (cache/imp_forest_hicbench_<트리>.pkl 필요 = improve.py forest로 만든 숲)
"""
import sys as _s
TREE = _s.argv[1] if len(_s.argv) > 1 else "base"
import sys, json, pickle, numpy as np, bisect
for p in ("src","experiments/candidates","experiments/hier_tree","experiments/hichunk/official"): sys.path.insert(0,p)
sys.setrecursionlimit(100000)
import cands as K, nohead as N, phase2 as P2, splitter as SP
from bench import data as D
from transformers import AutoTokenizer
llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct"); bge = AutoTokenizer.from_pretrained("BAAI/bge-m3")
f = pickle.load(open(f"experiments/hier_tree/cache/imp_forest_hicbench_{TREE}.pkl","rb"))["f"]
texts_all,_,_ = pickle.loads((P2.CACHE/"p2_hicbench_nohead.pkl").read_bytes()); docs0,_ = D.load("hicbench")
recs = {json.loads(l)["doc"]: json.loads(l) for l in open("experiments/hichunk/out/splits_hicbench.jsonl")}
use = sorted(f.leaves_of); SKIP = []
import re
def spans_of(t, pieces):
    idx = [m.start() for m in re.finditer(r"\S", t)]; nt = "".join(t[i] for i in idx)
    out, pos = [], 0
    for c in pieces:
        k = re.sub(r"\s", "", c)[:50]
        j = nt.find(k, pos) if k else -1
        if j < 0: return None
        out.append(idx[j]); pos = j + 1
    return out
stat = {k: {"n":0,"tok":[],"mix":[],"mixw":0,"tw":0,"start_head":0,"heads_total":0} for k in ("우리 잎","HiChunk LLM 조각","HiChunk 200 잎")}
for d in use:
    t = texts_all[d]; _, g = N.strip_heads(docs0[d]); hs = sorted(a for a,_,_ in g)
    s = [[c,int(l)] for c,l in recs[d]["splits"] if c.strip()]
    s2 = SP.merge_over_chunk(s, bge, 200); P = SP.build_hi_tree(s2, {"_id": d}, [], 0, len(s2), 1, 200, "hicbench")[1]
    sets = {"우리 잎": [f.starts[i] for i in f.leaves_of[d]], "HiChunk LLM 조각": spans_of(t, [c for c,_ in s]), "HiChunk 200 잎": spans_of(t, [p["text"] for p in P])}
    if any(v is None for v in sets.values()): SKIP.append(d); continue
    for k, st in sets.items():
        st = sorted(set(st)); ends = st[1:] + [len(t)]
        for a, b in zip(st, ends):
            inside = sum(1 for h in hs if a + 3 < h < b and t[a:h].strip() != "")
            tk = len(llama.encode(t[a:b], add_special_tokens=False))
            S = stat[k]; S["n"] += 1; S["tok"].append(tk); S["mix"].append(inside); S["mixw"] += tk * (inside > 0); S["tw"] += tk
        S = stat[k]; S["start_head"] += sum(1 for h in hs if any(abs(h - a) <= 3 or t[a:h].strip() == "" for a in st[max(0,bisect.bisect_right(st,h)-1):bisect.bisect_right(st,h)])); S["heads_total"] += len(hs)
print("건너뛴 문서", len(SKIP), "/", len(use)); print("| 청커 | 조각 수 | 크기 평균 / 중앙 (Llama 토큰) | 실제 절 경계를 안에 품은 조각 | 그런 조각의 토큰 비중 | 조각당 안쪽 경계 수(평균) | 실제 제목 줄이 조각 시작인 비율 |")
for k, S in stat.items():
    m = np.array(S["mix"]); tk = np.array(S["tok"])
    print(f"| {k} | {S['n']:,} | {tk.mean():.0f} / {np.median(tk):.0f} | {100*np.mean(m>0):.0f}% | {100*S['mixw']/S['tw']:.0f}% | {m.mean():.2f} | {100*S['start_head']/S['heads_total']:.0f}% |")
# 크기를 맞춘 비교: 우리 잎 중 HiChunk 200 잎 중앙 크기 이하만
print()
res = {"우리 트리": [], "HiChunk 트리": []}; par = {"우리 트리": [], "HiChunk 트리": []}
for d in use:
    t = texts_all[d]; L = len(t); _, g = N.strip_heads(docs0[d]); g = sorted(g)
    gold = []
    for i, (a, _, l) in enumerate(g):
        e = next((g[j][0] for j in range(i + 1, len(g)) if g[j][2] <= l), L)
        if 150 <= len(llama.encode(t[a:e], add_special_tokens=False)) <= 4000: gold.append((a, e))
    # 우리: 모든 칸(잎+위 칸)
    ours = [(f.starts[f.nodes[v]["lo"]], f.ends[f.nodes[v]["hi"]]) for v in range(len(f.nodes)) if f.nodes[v]["doc"] == d]
    for i in f.leaves_of[d]:
        p = f.nodes[i]["parent"]
        if p is not None: par["우리 트리"].append(f.nodes[p]["tok"])
    # HiChunk: 단계 l 조각의 절 = 다음 같은·상위 단계 조각 전까지
    if d in SKIP: continue
    s = [[c, int(l)] for c, l in recs[d]["splits"] if c.strip()]; st = spans_of(t, [c for c, _ in s])
    hc = []
    for i, (c, l) in enumerate(s):
        e = next((st[j] for j in range(i + 1, len(s)) if s[j][1] <= l), L); hc.append((st[i], e))
        nxt = st[i + 1] if i + 1 < len(s) else L
        if i + 1 < len(s) and s[i+1][1] > l: pass
    for i, (c, l) in enumerate(s):
        if l > 1:
            pi = next((j for j in range(i - 1, -1, -1) if s[j][1] < l), None)
            if pi is not None: par["HiChunk 트리"].append(len(llama.encode(t[hc[pi][0]:hc[pi][1]], add_special_tokens=False)))
    for k, nodes in (("우리 트리", ours), ("HiChunk 트리", hc)):
        for a, e in gold:
            res[k].append(max((max(0, min(e, y) - max(a, x)) / (max(e, y) - min(a, x)) for x, y in nodes), default=0))
print("| 트리 | 실제 절(150~4000토큰)과 IoU≥0.8 칸이 있는 비율 | ≥0.6 | IoU 중앙 | 잎/조각 바로 위 칸 크기 중앙 |")
for k in res:
    v = np.array(res[k]); print(f"| {k} | {100*np.mean(v>=0.8):.0f}% | {100*np.mean(v>=0.6):.0f}% | {np.median(v):.2f} | {np.median(par[k]):.0f} |")
