"""src 이식 검증(2026-11-16): 옛 실험 코드(official_chunkers, combo16, climb_exp, climb_over) 대 새 src(bench, chunking.hierarchy, rag.climb). 결과: 차이 0(로그는 out/verify_src.log)."""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "experiments/official", "experiments/rag"):
    sys.path.insert(0, str(ROOT / p))
import climb_exp as CE  # noqa: E402
import climb_over as A  # noqa: E402
import official_chunkers as O  # noqa: E402
from bench import chunkers as BC, data as BD, retrieval as BR  # noqa: E402
from chunking import hierarchy  # noqa: E402
from rag import climb  # noqa: E402

KIND = {"잎": "leaf", "덩어리": "chunk", "절": "section", "제목": "heading"}
log = lambda *a: print(time.strftime("[%H:%M:%S]"), *a, flush=True)  # noqa: E731


def sig(nodes, n):
    """칸 → (lo, hi, 종류, 부모 구간) 집합(번호 매김 순서와 무관)."""
    out = set()
    for v, nd in enumerate(nodes):
        k = KIND.get(nd["kind"], nd["kind"])
        p = nd["parent"]
        out.add((nd["lo"], nd["hi"], k, None if p is None else (nodes[p]["lo"], nodes[p]["hi"])))
    return out


class OldView:
    """새 숲을 옛 render가 기대하는 모양(m.nodes, m.rows)으로."""
    def __init__(self, f, leaf_texts):
        self.nodes = f.nodes
        self.rows = [{"start": f.starts[i], "end": f.ends[i], "text": leaf_texts[i], "doc_id": f.docs[i]} for i in range(f.n)]


def main():
    import torch
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    cx = O.Ctx()
    sizes = json.loads((O.OUT / "sizes.json").read_text())
    bad = 0
    for name, old_name in (("hicbench", "HiCBench"), ("qasper", "qasper_all")):
        docs, qas = BD.load(name)
        srecs = BC.srecs_of(docs)
        assert srecs == {d: O.srec_of(t) for d, t in docs.items()}
        Q = cx.lmemo([q["input"].lower() for q in qas])
        # ① 평면 청커(표본 30편: semantic은 느려서)
        sample = dict(list(sorted(docs.items()))[:30])
        for ch, p in (("C200", None), ("fixed", 250), ("recursive", 300), ("semantic", 88.0), ("struct", 373), ("ours", None)):
            old = O.chunk_docs(cx, ch, p, sample, srecs)
            new = BC.chunk_docs(ch, p if ch != "ours" else {"lam": O.LAM, "theta": O.THETA}, sample, srecs, cx.count, cx.memo)
            same = all([c["text"] for c in old[d]] == [c["text"] for c in new[d]] and
                       [(c.get("start"), c.get("end")) for c in old[d]] == [(c.get("start"), c.get("end")) for c in new[d]] for d in sample)
            bad += not same; log(f"{name} ① 청커 {ch}: {'같음' if same else '다름'}")
        # ② 트리(전체 문서)
        leaves_old = O.chunk_docs(cx, "ours", None, docs, srecs)
        leaves_new = BC.chunk_docs("ours", {"lam": O.LAM, "theta": O.THETA}, docs, srecs, cx.count, cx.memo)
        assert leaves_old == leaves_new
        sz = sizes[old_name]["struct"][0]
        st_old = O.chunk_docs(cx, "struct", sz, docs, srecs)
        for lv_name, lv, scope in (("ours-S2", leaves_old, "S2"), ("struct-S1", st_old, "S1")):
            m_old, info = O.build_tree(cx, lv, docs, srecs, scope)
            f_new, ltx = BR.build_structclimb(docs, srecs, lv, cx.lmemo, cx.tok, scope={"S2": "unified", "S1": "section"}[scope])
            s_same = sig(m_old.nodes, m_old.n) == sig(f_new.nodes, f_new.n)
            inv = hierarchy.check(f_new, docs, srecs)
            bad += (not s_same) + sum(inv.values()); log(f"{name} ② 트리 {lv_name}: 구조 {'같음' if s_same else '다름'}, 칸 {len(f_new.nodes) - f_new.n:,}, 불변식 {inv}, 끊긴 제목 {f_new.noncontig} (옛 {info})")
            # ③ 같은 숲 위에서 옛 선택·문맥 함수 대 새 함수
            ov = OldView(f_new, ltx)
            n_cmp = n_diff = 0
            for B in (4096, 2048, 1024):
                for (dl, ep, over) in ((None, None, False), (0.02, None, False), (0.01, 0.02, False), (0.01, 0.02, True), (0.08, 0.0, True)):
                    for qi, q in enumerate(qas):
                        qv = Q[qi].astype(np.float32)
                        order = climb.rank_in_doc(f_new, q["_id"], qv, 128)
                        ks = f_new.leaves_of[q["_id"]]
                        order_old = [ks[int(x)] for x in np.argsort(-(f_new.E[ks] @ qv), kind="stable")[:128]]
                        assert order == order_old
                        a_new, o_new = climb.select(f_new, order, qv, dl, ep, B, over)
                        if over:
                            a_old, o_old = A.climb_over(f_new, order, qv, dl, ep, B)
                            c_old = A.render(cx, ov, docs, q["_id"], a_old, o_old, B)
                        else:
                            a_old, _ = CE.climb(f_new, order, qv, dl, -9.0 if ep is None else ep, B); o_old = None
                            parts = [ltx[v] if v < f_new.n else docs[q["_id"]][f_new.starts[f_new.nodes[v]["lo"]]:f_new.ends[f_new.nodes[v]["hi"]]] for v in a_old]
                            c_old = cx.tok.decode(cx.tok.encode("\n\n".join(parts))[:B], skip_special_tokens=True)
                        c_new = climb.render(f_new, docs, a_new, o_new, cx.tok, B, ltx)
                        n_cmp += 1; n_diff += (a_new != a_old) or (o_new != o_old) or (c_new != c_old)
            bad += n_diff; log(f"{name} ③ 선택·문맥 {lv_name}: {n_cmp:,}건 중 다름 {n_diff}")
        # ④ 끝까지: 새 파이프라인 최종안(A안, Qasper 튜닝 값) 대 저장된 결과
        tune = json.loads((O.OUT / "over.json").read_text())["tune"]
        f_new, ltx = BR.build_structclimb(docs, srecs, leaves_new, cx.lmemo, cx.tok)
        for B in (4096, 2048, 1024):
            t = tune[str(B)]
            ctx, fo, _ = BR.climb_contexts(f_new, ltx, docs, qas, Q, t["delta"], t["eps"], cx.tok, B)
            er = np.array(BR.erec(name, qas, ctx))
            saved = [json.loads(l) for l in open(O.OUT / f"ctx_final_over_{old_name}_{B}.jsonl")]
            same_ctx = sum(c == s["context"] for c, s in zip(ctx, saved))
            se = np.array([s["erec"] for s in saved])
            log(f"{name} ④ 최종안 @{B}: ERec 새 {100 * er.mean():.2f} / 저장 {100 * se.mean():.2f}, 문맥 같음 {same_ctx}/{len(qas)}, 넘침 {100 * fo:.0f}%")
    log(f"검증 끝: 문제 {bad}")


if __name__ == "__main__":
    main()
