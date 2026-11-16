"""공식 틀(HiChunk) 안에서 청커별 ERec 비교(tests 전용, 2026-11-15).

입력: 공식 형식 문서 글 그대로(official_eval.build_data). 구조 청커의 제목 = 줄 맨 앞 '#'+공백 줄(150자 이하, 우리 Docling 규칙과 같은 상한), 수준 = '#' 개수.
청커(크기는 bge-m3 토큰, 데이터셋마다 우리 정적 청커의 평균 크기에 맞춤 — 정답을 보지 않는 보정):
  C200      공식 고정 200단어(official_eval과 같음)
  fixed / recursive / semantic / struct   크기 맞춤 기준선(평면)
  ours      우리 정적 청커(tree_ward λ 42.1697, θ 400, 평면)
  hiro      struct 잎 + 절 안 위치 트리 대신 Ward 트리(S1) + 조건 ①③(HIRO식, ② 끔)  = A 실험의 L2-S1-R1
  final     우리 최종안: Ward 잎 + 통합 계층(S2, 절 안 Ward) + 조건 ①②③           = A 실험의 L1-S2-R2
검색: bge-m3 dense, 청크·질문·칸 소문자화, 문서별, 상위 128. 평면 청커 문맥 = 공식 tree_chunk_retrieval.
올라가기 청커 문맥 = climb_exp.climb이 고른 칸(원문 연속 구간)을 순서대로 '\\n\\n' 연결 후 Llama 토큰 4,096에서 자름(공식 Auto-Merge와 같은 마무리).
  예산·칸 크기는 Llama-3.1-8B 토큰(공식 문맥 단위). δ·ε은 Qasper 검증 분할(공식 규칙으로 만든 판)에서 ERec 최고로 고르고 시험·HiCBench에 그대로.
지표: ERec(공식). 질문 단위 짝지은 부트스트랩(10,000회) 95% 구간: final − 각 청커.

  source env.sh && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore experiments/official/official_chunkers.py
결과 experiments/official/out/chunkers/{sizes.json, tune.json, erec.json, report.md, ctx_<청커>_<ds>.jsonl}
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments/rag"))
import hichunk_official as H  # noqa: E402
import official_eval as OE  # noqa: E402

OUT = OE.OUT / "chunkers"
LAM, THETA, HEAD_MAX = 42.1697, 400, 150
TOPK = OE.TOPK
BUDGETS = [4096, 2048, 1024]           # 4,096 = 공식(주), 2,048·1,024 = 보조(논문 한 편이 4k 안에 대부분 들어가 차이가 줄어드는 문제)
DELTAS, EPSS = [0.01, 0.02, 0.03], [0.01, 0.02]
FLAT = ["C200", "fixed", "recursive", "semantic", "struct", "ours"]
CLIMB = ["hiro", "final"]
HEAD_RE = re.compile(r"^(#{1,6})[ \t]+\S.*$", re.M)
log = lambda *a: print(time.strftime("[%H:%M:%S]"), *a, flush=True)  # noqa: E731


# ---------- 데이터 ----------

def build_qasper_dev():
    """Qasper 검증 분할을 시험 분할과 같은 규칙으로(튜닝 전용)."""
    import pandas as pd
    p = OE.OUT / "data" / "qasper_dev.jsonl"
    if not p.exists():
        df = pd.read_parquet(ROOT / "data/raw_bench/qasper/qasper/validation/0000.parquet")
        docs, qas = {}, []
        for _, r in df.iterrows():
            t = (r["title"] or "") + "\n" + (r["abstract"] or "")
            ft = r["full_text"]
            for name, paras in zip(ft["section_name"], ft["paragraphs"]):
                paras = list(paras)
                if name:
                    titles = [x.strip() for x in name.split(":::")]
                    t += "\n" + "#" * len(titles) + " " + titles[-1] + "\n" + "\n".join(paras)
                else:
                    t += "\n" + "\n".join(paras)
            docs[r["id"]] = t
            for q, ans in zip(r["qas"]["question"], r["qas"]["answers"]):
                ok = [a for a in ans["answer"] if not a["unanswerable"]]
                if ok:
                    qas.append({"input": q, "answers": [x for x in dict.fromkeys(OE.qasper_answer(a) for a in ok) if x],
                                "evidences": list(dict.fromkeys(e for a in ok for e in a["evidence"])),
                                "evidences_first": list(ok[0]["evidence"]), "all_classes": None, "_id": r["id"]})
        json.dump(docs, open(OE.OUT / "data" / "qasper_dev_docs.json", "w"))
        with open(p, "w") as f:
            for i, q in enumerate(qas):
                f.write(json.dumps({**q, "index": i}, ensure_ascii=False) + "\n")
    docs = json.load(open(OE.OUT / "data" / "qasper_dev_docs.json"))
    return docs, [json.loads(l) for l in open(p)]


def srec_of(text):
    hs = [{"start": m.start(), "end": m.end(), "level": len(m.group(1)), "own_line": True}
          for m in HEAD_RE.finditer(text) if len(m.group(0)) <= HEAD_MAX]
    return {"headings": hs, "tables": []}


def hinfo_of(text, srec):
    from chunking import section_struct as SS
    heads = srec["headings"]
    lv = SS.levels_of(text, heads)
    par, stack = [], []
    for i, l in enumerate(lv):
        while stack and stack[-1][0] >= l:
            stack.pop()
        par.append(stack[-1][1] if stack else -1)
        stack.append((l, i))
    return ([h["start"] for h in heads], par)


# ---------- 청킹 ----------

class Ctx:
    def __init__(self):
        from transformers import AutoTokenizer
        from common.models import load_embedder, make_encode, make_token_counter
        from rag import chunks as C
        self.tok = AutoTokenizer.from_pretrained(OE.GEN_TOK)
        self.count = make_token_counter()
        self.enc = make_encode(load_embedder())
        self.memo = C.memo_encode(self.enc)                  # 청커 안 임베딩(원문 대소문자 그대로, 청커 자체 동작)
        self.lmemo = C.memo_encode(self.enc)                 # 검색용(소문자)

    def llama_count(self, texts):
        return [len(x) for x in self.tok(list(texts), add_special_tokens=False)["input_ids"]] if texts else []


def chunk_docs(cx, name, params, docs, srecs):
    """→ {doc: [{"start","end","text"} 또는 {"text"}]}(평면 청크; 위치가 있는 청커는 위치도)."""
    from chunking import fixed, recursive, semantic, section_struct as SS, tree_ward as TW
    out = {}
    for d in sorted(docs):
        t = docs[d]
        if name == "C200":
            out[d] = [{"text": s.strip()} for s in H.split_long_sentence(t, 200, "x")]
        elif name == "fixed":
            out[d] = [{"text": s} for s in fixed.chunk(t, params, 0, "", "token")]
        elif name == "recursive":
            out[d] = [{"text": s} for s in recursive.chunk(t, params, 0, "token")]
        elif name == "semantic":
            out[d] = [{"text": s} for s in semantic.chunk(t, cx.memo, "en", breakpoint_threshold_amount=params)]
        elif name in ("struct", "ours"):
            chs = (SS.chunk_spans(t, cx.count, params, srec=srecs[d]) if name == "struct"
                   else TW.chunk_spans(t, cx.memo, cx.count, LAM, THETA, srec=srecs[d]))
            out[d] = [{"start": c["main"][0], "end": c["main"][1], "text": SS.chunk_text(t, c)} for c in chs]
        out[d] = [c for c in out[d] if c["text"].strip()]
    return out


def mean_tok(cx, chunks):
    return float(np.mean(cx.count([c["text"] for cs in chunks.values() for c in cs])))


def calibrate(cx, name, docs, srecs, target, lo, hi, integer=True):
    """평균 bge 토큰이 target에 가장 가까운 설정값(이분 탐색, 크기는 설정값에 단조)."""
    best = None
    for _ in range(14):
        mid = (lo + hi) // 2 if integer else (lo + hi) / 2
        m = mean_tok(cx, chunk_docs(cx, name, mid, docs, srecs))
        if best is None or abs(m - target) < abs(best[1] - target):
            best = (mid, m)
        if abs(m - target) / target < 0.01 or (integer and hi - lo <= 1):
            break
        if m < target:
            lo = mid
        else:
            hi = mid
    return best


# ---------- 검색·문맥 ----------

def flat_contexts(cx, chunks, qas, Q, B):
    flat = [(d, i) for d in sorted(chunks) for i in range(len(chunks[d]))]
    V = cx.lmemo([chunks[d][i]["text"].lower() for d, i in flat])
    pos = {}
    for k, (d, i) in enumerate(flat):
        pos.setdefault(d, []).append(k)
    out = []
    for qi, q in enumerate(qas):
        ks = pos.get(q["_id"], [])
        s = V[ks] @ Q[qi] if ks else np.zeros(0)
        order = [int(x) for x in np.argsort(-s, kind="stable")[:TOPK]]
        ctx, _ = H.tree_chunk_retrieval([c["text"] for c in chunks[q["_id"]]], order, cx.tok, B)
        out.append(ctx)
    return out


class LowerBuilder:
    """combo16.Builder를 쓰되 칸 글은 소문자로 임베딩(검색과 같은 규칙)."""
    def __new__(cls, rows, V, docs, enc):
        import combo16 as CB

        class _B(CB.Builder):
            def text(self, lo, hi):
                r0, r1 = self.rows[lo], self.rows[hi]
                return docs[r0["doc_id"]][r0["start"]:r1["end"]].lower()
        b = _B(rows, V, None, {}); b.enc = enc
        return b


def build_tree(cx, chunks, docs, srecs, scope):
    """평면 청크(위치 있음) → 잎 rows + 트리(S1: 절 안 Ward / S2: + 제목 계층) → lightweight Method."""
    import combo16 as CB
    import abc_qasper as ABC
    rows = []
    for d in sorted(chunks):
        for i, c in enumerate(chunks[d]):
            rows.append({"doc_id": d, "i": i, "start": c["start"], "end": c["end"], "text": c["text"]})
    for r, n in zip(rows, cx.llama_count([r["text"] for r in rows])):
        r["n_tokens"] = int(n)                                   # 예산 단위 = Llama 토큰
    V = cx.lmemo([r["text"].lower() for r in rows])
    hinfo = {d: hinfo_of(docs[d], srecs[d]) for d in docs}
    keys = CB.leaf_keys(rows, hinfo)
    secs = {}
    for i, k in enumerate(keys):
        secs.setdefault(k, []).append(i)
    b = LowerBuilder(rows, np.ascontiguousarray(V, dtype=np.float32), docs, cx.enc)
    nodes, roots = b.section_trees(secs, "M2")
    nodes = [dict(x) for x in nodes]
    if scope == "S2":
        nodes = b.add_headings(nodes, roots, hinfo)
    tr = CB.finalize(b, scope, nodes)
    m = ABC.lightweight_method(rows, V, tr)
    m.docpos = {}
    for k, r in enumerate(rows):
        m.docpos.setdefault(r["doc_id"], []).append(k)
    bad = CB.check(nodes, len(rows), keys)
    return m, {"leaves": len(rows), "inner": len(nodes) - len(rows), "mixed": bad, "noncontig": getattr(b, "noncontig", 0)}


def climb_contexts(cx, m, docs, qas, Q, delta, eps, B):
    import climb_exp as CE
    out, ntoks = [], []
    for qi, q in enumerate(qas):
        ks = m.docpos.get(q["_id"], [])
        s = m.V[ks] @ Q[qi]
        order = [ks[int(x)] for x in np.argsort(-s, kind="stable")[:TOPK]]
        items, _ = CE.climb(m, order, Q[qi].astype(np.float32), delta, eps, B)
        parts = []
        for v in items:
            nd = m.nodes[v]; r0, r1 = m.rows[nd["lo"]], m.rows[nd["hi"]]
            parts.append(r0["text"] if nd["lo"] == nd["hi"] else docs[q["_id"]][r0["start"]:r1["end"]])
        ctx = cx.tok.decode(cx.tok.encode("\n\n".join(parts))[:B], skip_special_tokens=True)
        out.append(ctx); ntoks.append(len(items))
    return out, float(np.mean(ntoks))


def erec_list(ds, qas, ctxs, key="evidences"):
    return [H.evidence_recall("qasper_all" if ds.startswith("qasper") else "HiCBench", q[key], c) for q, c in zip(qas, ctxs)]


# ---------- 실행 ----------

def main():
    import torch
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    OUT.mkdir(parents=True, exist_ok=True)
    data = OE.build_data()
    data = {"qasper_dev": build_qasper_dev(), **data}
    cx = Ctx()
    srecs = {ds: {d: srec_of(t) for d, t in docs.items()} for ds, (docs, _) in data.items()}
    for ds in data:
        log(f"{ds}: 문서 {len(data[ds][0])}, 질문 {len(data[ds][1])}, 제목 {sum(len(s['headings']) for s in srecs[ds].values()):,}")
    Qs = {ds: cx.lmemo([q["input"].lower() for q in qas]) for ds, (_, qas) in data.items()}

    # 1) 크기: 우리 정적 청커 평균에 기준선 맞춤(데이터셋마다)
    sp = OUT / "sizes.json"
    sizes = json.loads(sp.read_text()) if sp.exists() else {}
    chunks = {}
    for ds, (docs, _) in data.items():
        chunks[ds] = {"ours": chunk_docs(cx, "ours", None, docs, srecs[ds]), "C200": chunk_docs(cx, "C200", None, docs, srecs[ds])}
        target = mean_tok(cx, chunks[ds]["ours"])
        if ds not in sizes:
            sizes[ds] = {"target": target, "C200": mean_tok(cx, chunks[ds]["C200"])}
            for name, lo, hi, integer in (("fixed", 50, 800, True), ("recursive", 50, 1200, True), ("struct", 100, 1500, True),
                                          ("semantic", 50.0, 99.9, False)):
                sizes[ds][name] = calibrate(cx, name, docs, srecs[ds], target, lo, hi, integer)
                log(f"{ds} 크기 {name}: 설정 {sizes[ds][name][0]} → 평균 {sizes[ds][name][1]:.1f} (목표 {target:.1f})")
            sp.write_text(json.dumps(sizes, ensure_ascii=False, indent=1))
        for name in ("fixed", "recursive", "semantic", "struct"):
            chunks[ds][name] = chunk_docs(cx, name, sizes[ds][name][0], docs, srecs[ds])
        log(f"{ds} 청킹 끝: " + ", ".join(f"{n} {sum(len(v) for v in c.values()):,}개/{mean_tok(cx, c):.0f}토큰" for n, c in chunks[ds].items()))

    # 2) 올라가기 트리
    trees = {}
    for ds, (docs, _) in data.items():
        for meth, leaf, scope in (("hiro", "struct", "S1"), ("final", "ours", "S2")):
            trees[(ds, meth)], info = build_tree(cx, chunks[ds][leaf], docs, srecs[ds], scope)
            log(f"{ds} 트리 {meth}: {info}")

    # 3) 튜닝(Qasper 검증 분할, 예산마다)
    tp = OUT / "tune.json"
    tune = json.loads(tp.read_text()) if tp.exists() else {}
    docs, qas = data["qasper_dev"]
    for B in BUDGETS:
        for meth in CLIMB:
            key = f"{meth}@{B}"
            if key in tune:
                continue
            grid = []
            for dl in DELTAS:
                for ep in (EPSS if meth == "final" else [-9.0]):
                    ctxs, _ = climb_contexts(cx, trees[("qasper_dev", meth)], docs, qas, Qs["qasper_dev"], dl, ep, B)
                    sc = 100 * float(np.mean(erec_list("qasper_dev", qas, ctxs, "evidences_first")))
                    grid.append({"delta": dl, "eps": ep, "erec": sc}); log(f"튜닝 {key} δ {dl} ε {ep}: ERec {sc:.2f}")
            tune[key] = {"grid": grid, "best": max(grid, key=lambda g: g["erec"])}
            tp.write_text(json.dumps(tune, ensure_ascii=False, indent=1))

    # 4) 평가
    res, per = {}, {}
    for ds in ("qasper_dev", "qasper_all", "HiCBench"):
        docs, qas = data[ds]
        res[ds], per[ds] = {}, {}
        for B in BUDGETS:
            res[ds][B], per[ds][B] = {}, {}
            for name in FLAT + CLIMB:
                t0 = time.time()
                if name in FLAT:
                    ctxs, k = flat_contexts(cx, chunks[ds][name], qas, Qs[ds], B), None
                else:
                    b = tune[f"{name}@{B}"]["best"]
                    ctxs, k = climb_contexts(cx, trees[(ds, name)], docs, qas, Qs[ds], b["delta"], b["eps"], B)
                key = "evidences_first" if ds.startswith("qasper") else "evidences"
                er = erec_list(ds, qas, ctxs, key)
                r = {"erec": 100 * float(np.mean(er)), "ctx_tok": float(np.mean(cx.llama_count(ctxs)))}
                if ds.startswith("qasper"):
                    r["erec_all"] = 100 * float(np.mean(erec_list(ds, qas, ctxs, "evidences")))
                else:
                    for cl in ("T1", "T2"):
                        r[f"erec_{cl}"] = 100 * float(np.mean([e for e, q in zip(er, qas) if cl in (q.get("all_classes") or [])]))
                if k is not None:
                    r["items"] = k
                res[ds][B][name], per[ds][B][name] = r, er
                if ds != "qasper_dev":
                    with open(OUT / f"ctx_{name}_{ds}_{B}.jsonl", "w") as f:
                        for q, c, e in zip(qas, ctxs, er):
                            f.write(json.dumps({"index": q["index"], "_id": q["_id"], "context": c, "erec": e}, ensure_ascii=False) + "\n")
                log(f"평가 {ds} @{B} {name}: {r} ({time.time() - t0:.0f}s)")
    # 부트스트랩
    eff = {}
    for ds in ("qasper_all", "HiCBench"):
        qas = data[ds][1]
        groups = {"전체": list(range(len(qas)))}
        if ds == "HiCBench":
            groups.update({cl: [i for i, q in enumerate(qas) if cl in (q.get("all_classes") or [])] for cl in ("T1", "T2")})
        eff[ds] = {}
        for B in BUDGETS:
            for g, ids in groups.items():
                rng = np.random.default_rng(0); idx = rng.integers(0, len(ids), size=(10000, len(ids)))
                f = np.array([per[ds][B]["final"][i] for i in ids])
                for name in FLAT + ["hiro"]:
                    d = f - np.array([per[ds][B][name][i] for i in ids]); bs = d[idx].mean(1)
                    eff[ds][f"@{B} {g}: final − {name}"] = [100 * float(d.mean()), 100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))]
    (OUT / "erec.json").write_text(json.dumps({"sizes": sizes, "tune": tune, "results": res, "effects": eff}, ensure_ascii=False, indent=1))
    report(sizes, tune, res, eff)
    log("ALLDONE")


def report(sizes, tune, res, eff):
    L = ["# 공식 틀 ERec 청커 비교(×100). 4,096 = 공식 예산(주), 2,048·1,024 = 보조\n"]
    for B in BUDGETS:
        L += [f"\n## 예산 {B}(튜닝: hiro {tune[f'hiro@{B}']['best']}, final {tune[f'final@{B}']['best']})\n",
              "| 청커 | Qasper 검증 | Qasper 시험 | (합집합 근거) | HiCBench | T1 | T2 | 문맥 토큰(Qasper/HiC) |", "|---|---|---|---|---|---|---|---|"]
        for n in FLAT + CLIMB:
            a, b, c = res["qasper_dev"][B][n], res["qasper_all"][B][n], res["HiCBench"][B][n]
            L.append(f"| {n} | {a['erec']:.1f} | {b['erec']:.1f} | {b['erec_all']:.1f} | {c['erec']:.1f} | {c['erec_T1']:.1f} | {c['erec_T2']:.1f} | {b['ctx_tok']:.0f}/{c['ctx_tok']:.0f} |")
    L += ["\n## 크기(bge 토큰 평균, 목표 = 우리 정적 청커)\n", "```", json.dumps(sizes, ensure_ascii=False, indent=1), "```",
          "\n## final − 각 청커(차이 [95% 구간])\n", "| 비교 | 차이 |", "|---|---|"]
    for ds, e in eff.items():
        for k, (d, lo, hi) in e.items():
            L.append(f"| {ds} {k} | {d:+.1f} [{lo:+.1f}, {hi:+.1f}] |")
    (OUT / "report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
