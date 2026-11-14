"""질문 시점 구조-코사인 청커 시연(tests 전용, 2026-11-13): 문서 한두 개에서 트리·청크 선택이 의도대로 되는지 눈으로 확인.

색인 시점: 제목 트리(section_struct.build_tree) + 각 절 안(하위 절 앞 머리 구간, 하위 절 없는 절)을 Ward로 이웃 문단끼리 합친 이진 트리.
  노드 = 문단 구간 [a, b), M = 토큰 수, S = Σ t_u v_u (문단 bge-m3 단위 벡터), μ = S/‖S‖.
질문 시점: p_u = softmax(cos(q, v_u)/τ) (문서 안 문단),  값(v) = Σ_{u∈v} p_u − ρ·(M_v/B)·(1 − q·μ_v)
  서로 조상-자손이 아닌 노드 집합을 Σ M ≤ B 안에서 값 합 최대로(트리 배낭 동적 계획법, 토큰 16 단위).

  source env.sh && PYTHONPATH=src .venv311/bin/python -W ignore tests/rag/tree_knapsack_demo.py
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chunking import section_struct as SS  # noqa: E402
from rag import index as I, metrics as M  # noqa: E402
from rag.datasets import load  # noqa: E402

G = 16
TAU, RHO = 0.05, 1.0


def ward_tree(a, b, tok, V, nodes):
    """[a, b) 단위를 이웃끼리 Ward로 합친 이진 트리 → 루트 노드 번호."""
    cur = []
    for i in range(a, b):
        nodes.append({"a": i, "b": i + 1, "kids": [], "kind": "문단", "M": tok[i], "S": tok[i] * V[i]})
        cur.append(len(nodes) - 1)
    sse = lambda n: n["M"] - float(n["S"] @ n["S"]) / n["M"]  # noqa: E731
    while len(cur) > 1:
        best, bk = None, 0
        for k in range(len(cur) - 1):
            x, y = nodes[cur[k]], nodes[cur[k + 1]]
            m = {"M": x["M"] + y["M"], "S": x["S"] + y["S"]}
            d = sse(m) - sse(x) - sse(y)
            if best is None or d < best:
                best, bk = d, k
        x, y = cur[bk], cur[bk + 1]
        nodes.append({"a": nodes[x]["a"], "b": nodes[y]["b"], "kids": [x, y], "kind": "덩어리",
                      "M": nodes[x]["M"] + nodes[y]["M"], "S": nodes[x]["S"] + nodes[y]["S"]})
        cur[bk:bk + 2] = [len(nodes) - 1]
    return cur[0]


def build(text, srec, units, V):
    tok = [u["tok"] for u in units]
    nodes = []

    def rec(sec):
        kids = []
        first = sec["kids"][0]["a"] if sec["kids"] else sec["b"]
        if first > sec["a"]:
            kids.append(ward_tree(sec["a"], first, tok, V, nodes))
        for k in sec["kids"]:
            kids.append(rec(k))
        n = {"a": sec["a"], "b": sec["b"], "kids": kids, "kind": "절", "title": sec["title"],
             "M": sum(nodes[k]["M"] for k in kids), "S": sum(nodes[k]["S"] for k in kids)}
        nodes.append(n)
        return len(nodes) - 1
    root = rec(SS.build_tree(text, srec, units))
    return nodes, root


def select(nodes, root, q, V, tok, B):
    cs = V @ q
    p = np.exp((cs - cs.max()) / TAU); p /= p.sum()
    nb = B // G
    val = {}
    for i, n in enumerate(nodes):
        mu = n["S"] / (np.linalg.norm(n["S"]) + 1e-12)
        val[i] = float(p[n["a"]:n["b"]].sum()) - RHO * (n["M"] / B) * (1 - float(q @ mu))

    def dp(v):
        n = nodes[v]
        best = np.zeros(nb + 1); pick = [[] for _ in range(nb + 1)]
        for k in n["kids"]:
            cb, cp = dp(k)
            nbst = best.copy(); npk = [x[:] for x in pick]
            for b0 in range(nb + 1):
                for b1 in range(nb + 1 - b0):
                    if cb[b1] > 0 and best[b0] + cb[b1] > nbst[b0 + b1]:
                        nbst[b0 + b1] = best[b0] + cb[b1]; npk[b0 + b1] = pick[b0] + cp[b1]
            best, pick = nbst, npk
        c = -(-n["M"] // G)
        for b in range(c, nb + 1):
            if val[v] > best[b]:
                best[b] = val[v]; pick[b] = [v]
        for b in range(1, nb + 1):                     # 예산 b 이하 최선
            if best[b - 1] > best[b]:
                best[b] = best[b - 1]; pick[b] = pick[b - 1]
        return best, pick
    best, pick = dp(root)
    return sorted(pick[nb], key=lambda v: -val[v] / nodes[v]["M"]), val, cs


def main():
    out = []
    for dn, want in (("qasper", 4), ("docx_corpus", 3)):
        ds = load(dn); docs = sorted(ds.docs)
        cache = pickle.loads((ROOT / "tests/chunking/out/wfk/cache" / f"{dn}_t400.pkl").read_bytes())
        off, k = {}, 0
        for d in docs:
            off[d] = k; k += len(cache["units"][d])
        Vall = cache["V"].astype(np.float64); Vall /= np.linalg.norm(Vall, axis=1, keepdims=True)
        qpos, QV = I.question_vectors(ds, None)
        byd = {}
        for q in ds.questions("eval"):
            byd.setdefault(q.doc_id, []).append(q)
        # 질문이 많고 근거 길이가 다양한 문서 하나
        d = max(byd, key=lambda x: (len(byd[x]) >= want, len({round(sum(e - s for s, e in q.evidence), -2) for q in byd[x]})))
        text, units, srec = ds.docs[d], cache["units"][d], cache["srecs"][d]
        V = Vall[off[d]: off[d] + len(units)]; tok = [u["tok"] for u in units]
        nodes, root = build(text, srec, units, V)
        out.append(f"\n==================== {dn} / {d}  (문단 {len(units)}, 노드 {len(nodes)}, 절 {sum(n['kind'] == '절' for n in nodes)})")
        for q in sorted(byd[d], key=lambda q: sum(e - s for s, e in q.evidence))[:want]:
            qv = QV[qpos[q.qid]].astype(np.float64); qv /= np.linalg.norm(qv)
            ev = M.merge(q.evidence)
            evlen = sum(len(text[s:e]) for s, e in ev)
            out.append(f"\n▶ 질문: {q.question}\n  근거 {len(ev)}곳, {evlen}자: {text[ev[0][0]:ev[0][1]][:90]!r}")
            for B in (512, 1024):
                pick, val, cs = select(nodes, root, qv, V, tok, B)
                got = 0
                lines = []
                for v in pick:
                    n = nodes[v]; s, e = units[n["a"]]["main"][0], units[n["b"] - 1]["main"][1]
                    hit = sum(max(0, min(e, y) - max(s, x)) for x, y in ev)
                    got += hit
                    head = n.get("title") or text[s:e][:60].replace("\n", " ")
                    lines.append(f"     - [{n['kind']}] {n['M']:>4}토큰, 문단 {n['b'] - n['a']}개, 값 {val[v]:+.3f}, 근거 {hit}자 | {head[:60]!r}")
                used = sum(nodes[v]["M"] for v in pick)
                out.append(f"  [예산 {B}] 청크 {len(pick)}개, {used}토큰, 근거 {got}/{evlen}자")
                out += lines
    print("\n".join(out))


if __name__ == "__main__":
    main()
