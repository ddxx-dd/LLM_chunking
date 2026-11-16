"""최종안(A3-B3 + 올라가기)이 의도대로 도는지 실제 데이터로 검증(tests 전용, 2026-11-15).

1) 트리 불변식(전체 데이터): 위 칸마다 잎 구간이 연속이고, 같은 문서·같은 절 안이며, 토큰 = 자식 합, 절마다 뿌리 하나가 그 절의 잎을 모두 덮음.
2) 질문 시점 흐름(질문 몇 개): 단계별 기록(잎 순위·코사인, 부모마다 조건 ①·②·③ 값과 판단, 다음 후보 잎이 누구인지)을 출력하고,
   기록용으로 다시 짠 판단이 climb_exp.climb 결과와 같은지, 담은 칸끼리 겹치지 않는지, 건너뛴 잎이 정말 담은 칸 안인지 확인.

  source env.sh && PYTHONPATH=src .venv311/bin/python -W ignore experiments/rag/climb_verify.py
"""
import bisect
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src")); sys.path.insert(0, str(HERE))
import climb_exp as CE  # noqa: E402
import ctx_header as CH  # noqa: E402
from rag import chunks as C, index as I  # noqa: E402
from rag.datasets import load  # noqa: E402

B = 2048


def check_tree(ds, m):
    hp = CH.heading_paths(ds)
    key = []
    for r in m.rows:
        hs = hp.get(r["doc_id"], ([], []))[0]
        key.append((r["doc_id"], bisect.bisect_right(hs, r["start"]) - 1))
    nodes, n = m.nodes, m.n
    kids = {}
    for v, nd in enumerate(nodes):
        if nd["parent"] is not None:
            kids.setdefault(nd["parent"], []).append(v)
    bad = {"섞인 절": 0, "구간 불연속": 0, "토큰 불일치": 0, "자식 수≠2": 0}
    for v in range(n, len(nodes)):
        nd = nodes[v]; ks = sorted(kids.get(v, []), key=lambda k: nodes[k]["lo"])
        if len({key[i] for i in range(nd["lo"], nd["hi"] + 1)}) != 1:
            bad["섞인 절"] += 1
        if len(ks) != 2:
            bad["자식 수≠2"] += 1
        elif not (nodes[ks[0]]["lo"] == nd["lo"] and nodes[ks[0]]["hi"] + 1 == nodes[ks[1]]["lo"] and nodes[ks[1]]["hi"] == nd["hi"]):
            bad["구간 불연속"] += 1
        if sum(nodes[k]["tok"] for k in ks) != nd["tok"]:
            bad["토큰 불일치"] += 1
    # 절마다 뿌리 하나
    roots = {}
    for v, nd in enumerate(nodes):
        if nd["parent"] is None:
            roots.setdefault(key[nd["lo"]], []).append(v)
    multi = sum(len(v) != 1 for v in roots.values())
    secs = len(set(key))
    emb = int(m.ok[n:].sum()) if hasattr(m, "ok") else 0
    print(f"  트리 점검: 잎 {n:,}, 위 칸 {len(nodes) - n:,}(임베딩 {emb:,}), 절 {secs:,}, 뿌리 둘 이상인 절 {multi}, 문제 {bad}")


def trace(m, order, qv, delta, eps, Bud, rows_text):
    """climb_exp.climb과 같은 판단 + 기록."""
    nodes = m.nodes; cos = {}
    c = lambda v: cos.setdefault(v, float(m.E[v] @ qv) if (v < m.n or m.ok[v]) else -9.0)  # noqa: E731
    items, used, covered, log = [], 0, set(), []
    for li, leaf in enumerate(order):
        if used >= Bud:
            break
        if leaf in covered:
            log.append(f"    {li + 1}위 잎 #{leaf}: 이미 담은 칸 안 → 건너뜀"); continue
        cur, steps = leaf, []
        while nodes[cur]["parent"] is not None:
            P = nodes[cur]["parent"]; NP = nodes[P]
            inside = sum(nodes[it]["tok"] for it in items if NP["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= NP["hi"])
            c1 = c(P) >= c(leaf) - delta
            c3 = used + NP["tok"] - inside <= Bud
            nxt = next((x for x in order[li + 1:] if x not in covered and not (NP["lo"] <= x <= NP["hi"])), None)
            c2 = nxt is None or c(P) >= c(nxt) + eps
            kind = NP.get("kind", "칸")
            steps.append(f"부모 {kind} #{P}({NP['tok']}토큰, 잎 {NP['hi'] - NP['lo'] + 1}개) cos {c(P):.3f} | "
                         f"①{c(P):.3f}≥{c(leaf) - delta:.3f} {'O' if c1 else 'X'} "
                         f"②{c(P):.3f}≥{(c(nxt) + eps) if nxt is not None else float('nan'):.3f}(다음 후보 #{nxt}, 순위 {order.index(nxt) + 1 if nxt is not None else '-'}) {'O' if c2 else 'X'} "
                         f"③{used}+{NP['tok']}-{inside}≤{Bud} {'O' if c3 else 'X'}")
            if not (c1 and c3 and c2):
                break
            cur = P
        N = nodes[cur]
        ins = [it for it in items if N["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= N["hi"]]
        if ins:
            pos = min(items.index(it) for it in ins); items = [it for it in items if it not in ins]; items.insert(pos, cur)
            used += N["tok"] - sum(nodes[it]["tok"] for it in ins)
        else:
            items.append(cur); used += N["tok"]
        covered |= set(range(N["lo"], N["hi"] + 1))
        what = "잎 그대로" if cur == leaf else f"{N.get('kind', '칸')} #{cur}로 올라감"
        log.append(f"    {li + 1}위 잎 #{leaf}(cos {c(leaf):.3f}, {nodes[leaf]['tok']}토큰) {rows_text(leaf)!r} → {what}, 누적 {used}토큰"
                   + (f", 감싼 칸 {ins} 교체" if ins else ""))
        log += ["        " + s for s in steps]
    return items, covered, log


def main():
    for dn, n_show in (("docx_corpus", 2), ("vectara", 2), ("qasper", 2)):
        ds = load(dn)
        qs, qpos, QV, starts = CE.setup(ds)
        t5 = json.loads((CE.OUT / f"tune_{dn}_ours.json").read_text())
        tr = pickle.loads((CE.OUT / "trees" / f"{dn}_ours.pkl").read_bytes())
        m = CE.Method(ds, t5["leaf_name"], C.CHUNKS_DIR, I.INDEX_DIR, tr)
        d, e = t5["best"]["delta"], t5["best"]["eps"]
        print(f"\n==================== {dn} (δ={d}, ε={e}, 예산 {B})")
        check_tree(ds, m)
        ev = sorted([q for q in qs if q.split == "eval"], key=lambda q: q.qid)
        orders = m.orders(ds, ev, qpos, QV)
        # 전체 평가 질문에서 기록판 = climb_exp.climb, 겹침 없음, 예산 확인
        same = overlap = over = 0
        for q in ev:
            qv = QV[qpos[q.qid]].astype(np.float32)
            a, _ = CE.climb(m, orders[q.qid], qv, d, e, B)
            b, cov, _ = trace(m, orders[q.qid], qv, d, e, B, lambda v: "")
            same += a == b
            spans = sorted((m.nodes[v]["lo"], m.nodes[v]["hi"]) for v in a)
            overlap += any(x[1] >= y[0] for x, y in zip(spans, spans[1:]))
            over += sum(m.nodes[v]["tok"] for v in a) - (m.nodes[a[-1]]["tok"] if a else 0) >= B
        print(f"  전체 평가 질문 {len(ev):,}개: 기록판 = 실제 함수 {same:,}개 일치, 담은 칸 겹침 {overlap}개, 마지막 칸 전에 예산 초과 {over}개")
        # 올라간 질문 예시
        shown = 0
        for q in ev:
            qv = QV[qpos[q.qid]].astype(np.float32)
            items, cov, lg = trace(m, orders[q.qid], qv, d, e, B, lambda v: " ".join(ds.docs[m.rows[v]["doc_id"]][m.rows[v]["start"]:m.rows[v]["end"]].split())[:50])
            if not any(v >= m.n for v in items[:3]):
                continue
            shown += 1
            print(f"\n  ▶ 질문: {q.question}")
            print("\n".join(lg[:14]))
            print(f"    → 최종 칸(앞 5개): " + ", ".join(f"{m.nodes[v].get('kind', '잎')}#{v}({m.nodes[v]['tok']})" for v in items[:5]))
            if shown >= n_show:
                break


if __name__ == "__main__":
    main()
