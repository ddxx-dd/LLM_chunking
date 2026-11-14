"""1안(아래에서 위로 올라가기) 시연(tests 전용, 2026-11-13): 문서 한두 개에서 의도대로 동작하는지 눈으로 확인.

색인 시점: 잎 = 우리 청크(tree_ward, 본 실험 λ). 같은 절(마지막 제목이 같은) 안의 연속 청크를 Ward로 둘씩 합친 이진 트리
  (문단 단위 통계 M, S로 ΔSSE 최소 쌍부터) + 맨 위 = 그 절 전체. 덩어리·절 칸 글을 bge-m3로 임베딩(잎은 기존 청크 벡터).
질문 시점: 잎을 코사인 순으로 보며 예산 B까지. 잎 c에서 부모 P로: cos(q,P) ≥ cos(q,지금) − δ 이고 예산 안이면 올라감, 아니면 확정.
  이미 담은 칸 안쪽 잎은 건너뜀. 새로 확정한 칸이 이미 담은 칸을 감싸면 그것들을 빼고 그 자리에.

  source env.sh && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore tests/rag/climb_demo.py
"""
import bisect
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(HERE))
import ctx_header as CH  # noqa: E402
from rag import chunks as C, index as I, metrics as M  # noqa: E402
from rag.datasets import load  # noqa: E402

DELTA = 0.03
B = 1024


def build(rows, ids, units_doc, Vu, key):
    """한 문서의 잎(청크 번호 ids) → 노드 목록 [{lo, hi(잎 위치 구간, 포함), kids, kind, parent, tok}]."""
    by = [(rows[i]["start"], i) for i in ids]
    cM = {i: 0.0 for i in ids}; cS = {i: np.zeros(Vu.shape[1]) for i in ids}
    st_ = [s for s, _ in by]
    for j, u in enumerate(units_doc):
        i = by[bisect.bisect_right(st_, u["main"][0]) - 1][1]
        cM[i] += u["tok"]; cS[i] += u["tok"] * Vu[j]
    nodes = [{"lo": p, "hi": p, "kids": [], "kind": "청크", "parent": None, "tok": rows[i]["n_tokens"], "M": max(cM[i], 1e-9), "S": cS[i]}
             for p, i in enumerate(ids)]
    sse = lambda n: n["M"] - float(n["S"] @ n["S"]) / n["M"]  # noqa: E731
    secs, cur = [], []
    for p, i in enumerate(ids):
        if cur and key[i] != key[ids[cur[-1]]]:
            secs.append(cur); cur = []
        cur.append(p)
    secs.append(cur)
    for s in secs:
        if len(s) == 1:
            continue
        top = list(s)
        while len(top) > 1:
            best, bk = None, 0
            for k in range(len(top) - 1):
                x, y = nodes[top[k]], nodes[top[k + 1]]
                d = sse({"M": x["M"] + y["M"], "S": x["S"] + y["S"]}) - sse(x) - sse(y)
                if best is None or d < best:
                    best, bk = d, k
            x, y = top[bk], top[bk + 1]
            kind = "절" if len(top) == 2 else "덩어리"
            nodes.append({"lo": nodes[x]["lo"], "hi": nodes[y]["hi"], "kids": [x, y], "kind": kind, "parent": None,
                          "tok": nodes[x]["tok"] + nodes[y]["tok"], "M": nodes[x]["M"] + nodes[y]["M"], "S": nodes[x]["S"] + nodes[y]["S"]})
            nodes[x]["parent"] = nodes[y]["parent"] = len(nodes) - 1
            top[bk:bk + 2] = [len(nodes) - 1]
    return nodes


def climb(order, nodes, cos, delta, Bud, trace=None, fixed=False, eps=None):
    """fixed: 비교 기준을 처음 잎으로(문제 ①). eps: 부모가 '부모 밖 다음 순위 잎'보다 eps 이상 나을 때만(문제 ②)."""
    items, used, covered = [], 0, set()
    for li, leaf in enumerate(order):
        if used >= Bud or leaf in covered:
            continue
        cur = leaf; path = [(leaf, cos[leaf])]
        while nodes[cur]["parent"] is not None:
            P = nodes[cur]["parent"]
            inside = sum(nodes[it]["tok"] for it in items if nodes[P]["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= nodes[P]["hi"])
            ref = cos[leaf] if fixed else cos[cur]
            ok = cos[P] >= ref - delta and used + nodes[P]["tok"] - inside <= Bud
            if ok and eps is not None:
                nxt = next((x for x in order[li + 1:] if x not in covered and not (nodes[P]["lo"] <= x <= nodes[P]["hi"])), None)
                ok = nxt is None or cos[P] >= cos[nxt] + eps
            path.append((P, cos[P], ok))
            if not ok:
                break
            cur = P
        if trace is not None:
            trace.append(path)
        N = nodes[cur]
        ins = [it for it in items if N["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= N["hi"]]
        if ins:
            pos = min(items.index(it) for it in ins); items = [it for it in items if it not in ins]; items.insert(pos, cur)
            used += N["tok"] - sum(nodes[it]["tok"] for it in ins)
        else:
            items.append(cur); used += N["tok"]
        covered |= set(range(N["lo"], N["hi"] + 1))
    return items, used


def main():
    from common.models import load_embedder, make_encode
    enc = make_encode(load_embedder())
    out = []
    for dn, d in (("qasper", "1605.05156"), ("docx_corpus", "document.php_fbe62a19")):
        ds = load(dn); docs = sorted(ds.docs)
        tw = ("tw_l" + json.loads((ROOT / "tests/rag/out/qasper_indoc.json").read_text())["_tune"]["best"]) if dn == "qasper" else \
            next(r["name"] for r in json.loads((ROOT / "results/main/summary_budget.json").read_text()) if r["dataset"] == dn and r["name"].startswith("tw_"))
        rows, V = I.load_vectors(ds, tw)
        ids = [i for i, r in enumerate(rows) if r["doc_id"] == d]
        cache = pickle.loads((ROOT / "tests/chunking/out/wfk/cache" / f"{dn}_t400.pkl").read_bytes())
        k0 = sum(len(cache["units"][x]) for x in docs if x < d)
        units_doc = cache["units"][d]
        Vu = cache["V"][k0:k0 + len(units_doc)].astype(np.float64); Vu /= np.linalg.norm(Vu, axis=1, keepdims=True)
        hs = CH.heading_paths(ds).get(d, ([], []))[0]
        key = {i: bisect.bisect_right(hs, rows[i]["start"]) - 1 for i in ids}
        nodes = build(rows, ids, units_doc, Vu, key)
        text = ds.docs[d]
        span = lambda n: (rows[ids[n["lo"]]]["start"], rows[ids[n["hi"]]]["end"])  # noqa: E731
        E = np.zeros((len(nodes), V.shape[1]), dtype=np.float32)
        for p, i in enumerate(ids):
            E[p] = V[i]
        inner = [v for v in range(len(ids), len(nodes))]
        if inner:
            got, _ = I.embed([text[span(nodes[v])[0]:span(nodes[v])[1]] for v in inner], enc, log=None)
            got = np.asarray(got, dtype=np.float32); got /= np.linalg.norm(got, axis=1, keepdims=True); E[inner] = got
        qpos, QV = I.question_vectors(ds, None)
        qs = [q for q in ds.questions(None) if q.doc_id == d]
        out.append(f"\n==================== {dn} / {d}: 청크(잎) {len(ids)}, 덩어리 {sum(n['kind'] == '덩어리' for n in nodes)}, 절 {sum(n['kind'] == '절' for n in nodes)}")
        for q in sorted(qs, key=lambda q: sum(e - s for s, e in q.evidence))[:4]:
            cos = E @ QV[qpos[q.qid]].astype(np.float32)
            order = sorted(range(len(ids)), key=lambda p: -cos[p])
            ev = M.merge(q.evidence); evlen = sum(e - s for s, e in ev)
            hit = lambda n: sum(max(0, min(span(n)[1], y) - max(span(n)[0], x)) for x, y in ev)  # noqa: E731
            out.append(f"\n▶ {q.question}\n  근거 {len(ev)}곳 {evlen}자")
            for name, delta, fx, ep in (("정적(올라가기 없음)", -1e9, False, None), (f"이전 올라가기 δ={DELTA}", DELTA, False, None),
                                        ("개선(①처음 잎 기준 δ=0.01 + ②다음 후보보다 ε=0.02 나을 때만)", 0.01, True, 0.02)):
                tr = []
                items, used = climb(order, nodes, cos, delta, B, tr, fixed=fx, eps=ep)
                got = sum(hit(nodes[v]) for v in items)
                out.append(f"  [{name}] 청크 {len(items)}개 {used}토큰, 근거 {got}/{evlen}자")
                for v in items[:4]:
                    n = nodes[v]; s, e = span(n)
                    out.append(f"     - [{n['kind']}] {n['tok']}토큰, 청크 {n['hi'] - n['lo'] + 1}개, 코사인 {cos[v]:.3f}, 근거 {hit(n)}자 | {text[s:e][:55]!r}")
                if delta > 0:
                    for path in tr[:2]:
                        steps = [f"청크 {path[0][1]:.3f}"] + [f"{nodes[p]['kind']} {c:.3f}{'↑' if ok else '✗'}" for p, c, ok in path[1:]]
                        out.append("     올라가기 기록: " + " → ".join(steps))
    print("\n".join(out))


if __name__ == "__main__":
    main()
