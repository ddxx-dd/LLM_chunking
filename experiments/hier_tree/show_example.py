"""질문 하나를 골라 실제 목차·우리 트리(근거 가지)·올라가기 과정·HiChunk 조각을 나란히 출력(2026-11-20).
사용: python show_example.py <질문 번호...>  (번호는 out/analyze_loss.json 순서, 기본 트리 기준. analyze_loss.py를 먼저 돌려야 함)
"""
import sys, json, pickle, numpy as np
for p in ("src", "experiments/candidates", "experiments/hier_tree", "experiments/hichunk/official"): sys.path.insert(0, p)
sys.setrecursionlimit(100000)
import cands as K, nohead as N, phase2 as P2
from bench import data as D
from bench.hichunk_official import normalize_answer as NA
from common.models import load_embedder, make_encode
from rag import chunks as C
memo = C.memo_encode(make_encode(load_embedder()))
fx = lambda s: NA(s.replace(". ", "."))
o = pickle.load(open("experiments/hier_tree/cache/analyze_loss_forest.pkl", "rb")); f, texts = o["f"], o["texts"]
texts_all, _, _ = pickle.loads((P2.CACHE / "p2_hicbench_nohead.pkl").read_bytes())
docs0, qas_all = D.load("hicbench")
R = json.load(open("experiments/hier_tree/out/analyze_loss.json"))
use = sorted({r["doc"] for r in R}); qas = [q for q in qas_all if q["_id"] in set(use)]
recs = {json.loads(l)["doc"]: json.loads(l) for l in open("experiments/hichunk/out/splits_hicbench.jsonl")}
kids = {}
for v, nd in enumerate(f.nodes):
    if nd["parent"] is not None: kids.setdefault(nd["parent"], []).append(v)
def show(k):
    r = R[k]; q = qas[k]; d = r["doc"]; t = texts_all[d]; evl = set(r["evl"])
    qv = memo([q["input"].lower()])[0].astype(np.float32); ks = f.leaves_of[d]
    s_leaf = {i: float(f.E[i] @ qv) for i in ks}; tok = lambda v: f.nodes[v]["tok"]
    _, g = N.strip_heads(docs0[d]); g = sorted(g)
    hd = lambda a, b: [(l, t[s:t.find("\n", s)][:38]) for s, _, l in g if a <= s < b]
    def desc(v):
        nd = f.nodes[v]; lo, hi = nd["lo"], nd["hi"]; a, b = f.starts[lo], f.ends[hi]
        w = np.array([tok(i) for i in range(lo, hi + 1)], float); s = np.array([s_leaf[i] for i in range(lo, hi + 1)])
        ne = sum(1 for i in range(lo, hi + 1) if i in evl); h = hd(a, b)
        hs = (f"제목 {len(h)}개: " + " / ".join(f"L{l} {x}" for l, x in h[:3]) + (" …" if len(h) > 3 else "")) if h else "제목 없음"
        first = t[a:b].strip().replace("\n", " ")[:42]
        return f"{'잎' if v < f.n else '칸'}#{v} [{tok(v):5d}토큰, 평균 {float((s*w).sum()/w.sum()):.3f}, 최고 {s.max():.3f}, 근거잎 {ne}] 「{first}」 | {hs}"
    print(f"\n{'#'*110}\n[질문 {k}] {d}\n  {q['input']}\n  우리 {100*r['ours']:.0f}점 / HiChunk {100*r['hc']:.0f}점 | 근거 {r['n_ev']}문장, 근거 잎 {sorted(evl)}, 근거 폭 {r['ev_tok']}토큰, 근거를 덮는 가장 작은 실제 절 {r['gold_tok']}토큰, 우리 칸 {r['lca_tok']}토큰")
    # 실제 목차(근거 주변)
    a = min(f.starts[i] for i in evl); b = max(f.ends[i] for i in evl)
    print("  ── 실제 목차(지운 제목, 근거 주변) ──")
    L = len(t); secs = []
    for i, (s0, _, l) in enumerate(g):
        e = next((g[j][0] for j in range(i + 1, len(g)) if g[j][2] <= l), L); secs.append((s0, e, l))
    near = [x for x in secs if x[1] > a - 3000 and x[0] < b + 1500]
    for s0, e, l in near[:14]:
        mark = " ◀ 근거" if s0 < b and e > a and (e - s0) < 3 * (b - a) + 2000 and any(f.starts[i] >= s0 and f.ends[i] <= e + 50 for i in evl) else ""
        print(f"    {'  '*(l-1)}L{l} {t[s0:t.find(chr(10), s0)][:50]}  (~{len(t[s0:e])//4}토큰){mark}")
    # 우리 트리: 뿌리→근거 경로, 근거 든 칸만 펼침
    print("  ── 우리 목차 트리(근거가 든 가지만 펼침) ──")
    roots = sorted([v for v in set(f.nodes[i]['parent'] for i in ks) | set(ks) if False], key=lambda v: 0)
    top = [v for v in range(len(f.nodes)) if f.nodes[v]["parent"] is None and f.nodes[v].get("doc", d) == d and (v >= f.n and f.nodes[v]["doc"] == d or v in ks)]
    def rec(v, dep):
        nd = f.nodes[v]; has = any(nd["lo"] <= i <= nd["hi"] for i in evl)
        print(f"    {'    '*dep}{'▶' if has else '·'} {desc(v)}")
        if has and v >= f.n:
            for c in sorted(kids.get(v, []), key=lambda x: f.nodes[x]["lo"]): rec(c, dep + 1)
    for v in sorted(top, key=lambda x: f.nodes[x]["lo"]): rec(v, 0)
    print("  ── 올라가기 과정(앞 10번) ──")
    for x in r["log"][:10]:
        st = " → ".join(f"칸#{P}({pt}) 평균 {m:.3f} vs 기준 {th:.3f} {res}" for P, pt, m, th, res in x["steps"]) or "부모 없음"
        print(f"    {x['rank']+1:2d}위 잎#{x['leaf']}{'★근거' if x['leaf'] in evl else ''} 유사도 {x['s']:.3f}: {st} ⇒ 담은 것 {'잎' if x['node']<f.n else '칸'}#{x['node']}({tok(x['node'])}){' 넘침' if x['over'] else ''}")
    # HiChunk
    s = [[c, int(l)] for c, l in recs[d]["splits"] if c.strip()]; evs = [fx(e.lstrip('# ')) for e in q["evidences"] if e.strip()]
    print("  ── HiChunk 조각(근거가 든 것) ──")
    for c, l in s:
        n = sum(1 for e in evs if e and e in fx(c))
        if n: print(f"    L{l} [{len(c)//4}토큰 남짓, 근거 {n}문장] 「{c.strip().split(chr(10))[0][:50]}」")
if __name__ == "__main__":
    for k in map(int, sys.argv[1:]): show(k)
