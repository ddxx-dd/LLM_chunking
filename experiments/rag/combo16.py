"""16개 조합 간이 확인(tests 전용, 2026-11-15): 원하는 알고리즘대로 흐르는지 + 개선 가능성만 본다(Qasper, 정답 논문 안 검색).

축 L 잎: L1 우리 잎(tree_ward, λ*), L2 struct 잎(우리 잎 평균 크기에 맞춤, climb_exp match_small)
축 S 범위: S1 절 안(마지막 제목이 같은 잎끼리, 맨 위 = 그 절), S2 통합(S1 위에 제목 계층: 제목 칸 = 본문 덩어리 + 하위 제목 칸, 여러 갈래)
축 M 묶기(절 안): M1 위치(토큰 질량 가운데에서 둘로 나누기), M2 Ward(ΔSSE, 잎 벡터), M3 검색 일관(합친 글을 실제 임베딩 →
      대표성 = 토큰 가중 평균 cos(부모, 자식)이 가장 높은 이웃 쌍부터; 합친 칸이 4,096토큰을 넘으면 그 쌍은 ΔSSE로 비교)
축 R 올라가기: R1 = 조건 ①·③만(HIRO식), R2 = ①·②·③(우리)
조합: L1 × S{1,2} × M{1,2,3} × R{1,2} = 12, L2 × S{1,2} × M{2,3} × R2 = 4 → 16
튜닝: 개발 질문, δ ∈ {.01,.02,.03}(R2는 ε ∈ {.01,.02}도), 점수 = 평균(근거 MRR@10, @1k, @2k, @4k). 보고: 평가 질문.
메모리: 카드당 22GB 상한, 임베딩은 index.embed(OOM이면 배치 쪼갬), M3 후보는 모든 절을 라운드마다 한꺼번에 임베딩. 칸 임베딩은 메모로 한 번만.

  source env.sh && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore experiments/rag/combo16.py
결과 experiments/rag/out/combo16/summary.json, 표 출력
"""
import bisect
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(HERE))
import climb_exp as CE  # noqa: E402
from chunking import section_struct as SS  # noqa: E402
from rag import chunks as C, index as I  # noqa: E402
from rag.datasets import load  # noqa: E402

OUT = HERE / "out" / "combo16"
DS = "qasper"
NODE_MAX = 4096
DELTAS, EPSS = [0.01, 0.02, 0.03], [0.01, 0.02]
log = CE.log


# ---------- 제목 구조 ----------

def heading_info(ds):
    """문서마다 (제목 시작 목록, 부모 제목 번호 목록)."""
    out = {}
    for p in glob.glob(str(ROOT / f"data/structure/{ds.name}/*.json")):
        if p.endswith("_summary.json"):
            continue
        r = json.load(open(p, encoding="utf-8")); d = r["doc_id"]
        if d not in ds.docs:
            continue
        heads = sorted(r["headings"], key=lambda h: h["start"])
        lv = SS.levels_of(ds.docs[d], heads)
        par, stack = [], []
        for i, l in enumerate(lv):
            while stack and stack[-1][0] >= l:
                stack.pop()
            par.append(stack[-1][1] if stack else -1)
            stack.append((l, i))
        out[d] = ([h["start"] for h in heads], par)
    return out


def leaf_keys(rows, hi):
    return [(r["doc_id"], bisect.bisect_right(hi.get(r["doc_id"], ([], []))[0], r["start"]) - 1) for r in rows]


# ---------- 트리 ----------

class Builder:
    def __init__(self, rows, V, ds, embed_memo):
        self.rows, self.V, self.ds, self.memo = rows, V, ds, embed_memo
        self.n = len(rows)

    def text(self, lo, hi):
        r0, r1 = self.rows[lo], self.rows[hi]
        return self.ds.docs[r0["doc_id"]][r0["start"]:r1["end"]]

    def vec(self, nd):
        if nd["hi"] == nd["lo"]:
            return self.V[nd["lo"]]
        return self.memo.get((nd["lo"], nd["hi"]))

    def ensure(self, spans):
        """(lo, hi) 칸들의 임베딩을 메모에 채움(4,096토큰 이하만)."""
        need = [s for s in dict.fromkeys(spans) if s not in self.memo and s[0] != s[1]]
        if need:
            E, _ = I.embed([self.text(a, b) for a, b in need], self.enc, log=None)
            E = np.asarray(E, dtype=np.float32); E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
            for s, e in zip(need, E):
                self.memo[s] = e

    def leaves(self):
        return [{"lo": i, "hi": i, "parent": None, "tok": r["n_tokens"], "kind": "잎"} for i, r in enumerate(self.rows)]

    @staticmethod
    def join(nodes, kids, kind):
        nodes.append({"lo": nodes[kids[0]]["lo"], "hi": nodes[kids[-1]]["hi"], "parent": None, "tok": sum(nodes[k]["tok"] for k in kids), "kind": kind})
        for k in kids:
            nodes[k]["parent"] = len(nodes) - 1
        return len(nodes) - 1

    def section_trees(self, secs, how):
        """S1: 절마다 트리 → (nodes, {절 키: 뿌리})."""
        nodes = self.leaves()
        roots = {}
        if how == "M1":
            def split(ids):
                if len(ids) == 1:
                    return ids[0]
                tot = sum(nodes[i]["tok"] for i in ids); acc, k = 0, len(ids) - 1
                for j, i in enumerate(ids[:-1]):
                    acc += nodes[i]["tok"]
                    if acc >= tot / 2:
                        k = j + 1; break
                return self.join(nodes, [split(ids[:k]), split(ids[k:])], "덩어리")
            for key, s in secs.items():
                roots[key] = split(list(s))
        else:
            M = {i: float(max(nodes[i]["tok"], 1)) for i in range(self.n)}
            S = {i: M[i] * self.V[i].astype(np.float64) for i in range(self.n)}
            sse = lambda m, s: m - float(s @ s) / m  # noqa: E731
            tops = {key: list(s) for key, s in secs.items()}
            while True:
                active = [k for k, t in tops.items() if len(t) > 1]
                if not active:
                    break
                if how == "M3":                       # 이번 라운드 후보 쌍의 실제 임베딩을 한꺼번에
                    pairs = []
                    for k in active:
                        t = tops[k]
                        for a, b in zip(t, t[1:]):
                            if nodes[a]["tok"] + nodes[b]["tok"] <= NODE_MAX:
                                pairs.append((nodes[a]["lo"], nodes[b]["hi"]))
                    self.ensure(pairs)
                for k in active:
                    t = tops[k]; best, bk = None, 0
                    for j in range(len(t) - 1):
                        a, b = t[j], t[j + 1]
                        if how == "M3" and nodes[a]["tok"] + nodes[b]["tok"] <= NODE_MAX:
                            e = self.memo[(nodes[a]["lo"], nodes[b]["hi"])]
                            ma, mb = nodes[a]["tok"], nodes[b]["tok"]
                            rep = (ma * float(e @ self.vec(nodes[a])) + mb * float(e @ self.vec(nodes[b]))) / (ma + mb)
                            score = (0, -rep)                 # 임베딩 가능한 쌍이 먼저, 대표성 높은 순
                        else:
                            d = sse(M[a] + M[b], S[a] + S[b]) - sse(M[a], S[a]) - sse(M[b], S[b])
                            score = (1 if how == "M3" else 0, d)
                        if best is None or score < best:
                            best, bk = score, j
                    a, b = t[bk], t[bk + 1]
                    v = self.join(nodes, [a, b], "덩어리")
                    M[v] = M[a] + M[b]; S[v] = S[a] + S[b]
                    t[bk:bk + 2] = [v]
                if how == "M3":                        # 새 칸의 벡터가 메모에 없으면(4,096 넘음) 그대로 둠
                    pass
            roots = {k: t[0] for k, t in tops.items()}
        for k, r in roots.items():
            if r >= self.n:
                nodes[r]["kind"] = "절"
        return nodes, roots

    def add_headings(self, nodes, roots, hinfo):
        """S2: 제목 계층을 위에 쌓음. 제목 칸 = (그 제목 본문 뿌리) + (하위 제목 칸들), 자식이 하나면 새 칸을 만들지 않음."""
        by_doc = {}
        for (d, h), r in roots.items():
            by_doc.setdefault(d, {})[h] = r
        for d, regs in by_doc.items():
            _, par = hinfo.get(d, ([], []))
            kids_of = {}
            for h in range(len(par)):
                kids_of.setdefault(par[h], []).append(h)
            memo = {}

            def build(h):
                if h in memo:
                    return memo[h]
                ch = []
                if h in regs:
                    ch.append(regs[h])
                for c in kids_of.get(h, []):
                    v = build(c)
                    if v is not None:
                        ch.append(v)
                ch.sort(key=lambda v: nodes[v]["lo"])
                if not ch:
                    memo[h] = None
                elif len(ch) == 1:
                    memo[h] = ch[0]
                else:
                    ok = all(nodes[x]["hi"] + 1 == nodes[y]["lo"] for x, y in zip(ch, ch[1:]))
                    if ok:
                        memo[h] = self.join(nodes, ch, "제목")
                    else:                               # 연속이 아니면 제목 칸을 만들지 않음(센 뒤 보고)
                        self.noncontig = getattr(self, "noncontig", 0) + 1; memo[h] = None
                return memo[h]
            for h in kids_of.get(-1, []):
                build(h)
        return nodes


def finalize(b, name, nodes):
    inner = [v for v in range(b.n, len(nodes)) if nodes[v]["tok"] <= NODE_MAX]
    b.ensure([(nodes[v]["lo"], nodes[v]["hi"]) for v in inner])
    E = np.stack([b.memo[(nodes[v]["lo"], nodes[v]["hi"])] for v in inner]) if inner else np.zeros((0, b.V.shape[1]), np.float32)
    return {"name": name, "nodes": nodes, "inner": inner, "E_inner": E}


def check(nodes, n, keys):
    bad = 0
    for v in range(n, len(nodes)):
        nd = nodes[v]
        if nd["kind"] != "제목" and len({keys[i] for i in range(nd["lo"], nd["hi"] + 1)}) != 1:
            bad += 1
    return bad


def main():
    from common.models import load_embedder, make_encode
    import torch
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    OUT.mkdir(parents=True, exist_ok=True)
    ds = load(DS)
    qs, qpos, QV, starts = CE.setup(ds)
    dev = [q for q in qs if q.split == "tune"]
    hinfo = heading_info(ds)
    enc = make_encode(load_embedder())
    leafsets = {"L1": (CE.our_name(ds), C.CHUNKS_DIR, I.INDEX_DIR),
                "L2": (json.loads((CE.OUT / f"match_small_{DS}.json").read_text())["name"], CE.CH_ROOT, CE.IX_ROOT)}
    combos = [("L1", s, m, r) for s in ("S1", "S2") for m in ("M1", "M2", "M3") for r in ("R1", "R2")] + \
             [("L2", s, m, "R2") for s in ("S1", "S2") for m in ("M2", "M3")]
    res = {}
    for lf, (name, cr, ir) in leafsets.items():
        rows, V = I.load_vectors(ds, name, cr, ir)
        V = np.ascontiguousarray(V, dtype=np.float32)
        keys = leaf_keys(rows, hinfo)
        secs = {}
        for i, k in enumerate(keys):
            secs.setdefault(k, []).append(i)
        b = Builder(rows, V, ds, {}); b.enc = enc
        trees = {}
        for m in sorted({c[2] for c in combos if c[0] == lf}):
            t0 = time.time()
            nodes, roots = b.section_trees(secs, m)
            n1 = [dict(x) for x in nodes]
            trees[("S1", m)] = finalize(b, name, n1)
            n2 = b.add_headings([dict(x) for x in nodes], roots, hinfo)
            trees[("S2", m)] = finalize(b, name, n2)
            log(f"{lf}-{m}: 잎 {b.n:,}, S1 위 칸 {len(n1) - b.n:,}, S2 위 칸 {len(n2) - b.n:,}(제목 칸 {sum(x['kind'] == '제목' for x in n2):,}), "
                f"절 섞임 {check(n1, b.n, keys)}, 제목 칸 못 만듦(불연속) {getattr(b, 'noncontig', 0)}, 메모 임베딩 {len(b.memo):,}, {time.time() - t0:.0f}s")
        m0 = CE.Method(ds, name, cr, ir, trees[("S1", "M2")] if ("S1", "M2") in trees else next(iter(trees.values())))
        orders = m0.orders(ds, qs, qpos, QV)
        st = CE.score_method(m0, qs, orders, QV, qpos, starts, None, None)
        res[f"{lf} 정적"] = {"dev": CE.tune_score(CE.mean_by(st, "tune")), "eval": CE.mean_by(st, "eval")}
        for (l, s, mm, r) in [c for c in combos if c[0] == lf]:
            m = CE.Method(ds, name, cr, ir, trees[(s, mm)])
            grid = []
            for dl in DELTAS:
                for ep in (EPSS if r == "R2" else [-9.0]):
                    sc = CE.score_method(m, dev, orders, QV, qpos, starts, dl, ep)
                    grid.append((CE.tune_score(CE.mean_by(sc, None)), dl, ep))
            best = max(grid)
            sc = CE.score_method(m, qs, orders, QV, qpos, starts, best[1], best[2])
            e = CE.mean_by(sc, "eval")
            lab = f"{l}-{s}-{mm}-{r}"
            res[lab] = {"dev": best[0], "delta": best[1], "eps": best[2], "eval": e}
            log(f"{lab}: 개발 {100 * best[0]:.2f} (δ={best[1]}, ε={best[2]}) | 평가 근거MRR {100 * e['ev_mrr10']:.1f} @2k {100 * e['evrec_2048']:.1f} "
                f"F1 {100 * e['ev_f1_5']:.1f} 칸평균 {e['ret_mean']:.0f} 올라감 {e['climbed']:.2f}")
        del b, trees
        torch.cuda.empty_cache()
    (OUT / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("\n| 조합 | 개발 점수 | 근거MRR | @2k | F1@5 | 칸평균 |\n|---|---|---|---|---|---|")
    for k, v in sorted(res.items(), key=lambda kv: -kv[1]["dev"]):
        e = v["eval"]
        print(f"| {k} | {100 * v['dev']:.2f} | {100 * e['ev_mrr10']:.1f} | {100 * e['evrec_2048']:.1f} | {100 * e['ev_f1_5']:.1f} | {e['ret_mean']:.0f} |")


if __name__ == "__main__":
    main()
