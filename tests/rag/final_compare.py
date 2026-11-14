"""각자 최적 설정 비교표(모든 지표) → results/tree_ward/compare.md (2026-11-11).

  PYTHONPATH=src .venv311/bin/python tests/rag/final_compare.py
고르기: 개발 질문 [evrec_top5, evrec_2048, evrec_4096] 평균 최고(사용자 결정). 보고: 평가 질문.
행: 제목 트리 Ward(경계 비용판 최고 / 경계 비용 없음 최고 / 팔꿈치 λ), Docling, 구조 Ward(α 0.75), 정확한 Ward, recursive, fixed,
semantic, paragraph. PDF·docx에서 LumberChunker 제외(사용자 결정).
지표: 예산(근거 재현율·근거 포함·문서 @1,024/2,048/4,096, 상위 5개), 순위(근거 MRR@10, 문서 MRR@10, 문서 Hit@5, 근거 F1@5),
청크(평균·10/50/90%·표준편차·개수), 구조(절을 넘은 청크 비율, 근거가 여러 절 청크에 든 비율).
부트스트랩: 제목 트리 Ward(고른 판) − Docling / 구조 Ward, 문서 단위 2,000번, 세 지표 평균(질문별).
"""
import bisect
import glob
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tests/rag"))
import budget_eval as B  # noqa: E402
from rag import metrics as M  # noqa: E402
from rag.datasets import load  # noqa: E402

TW, WS = ROOT / "tests/chunking/out/tw", ROOT / "tests/chunking/out/ws"
OUT = ROOT / "results/tree_ward"
sc3 = lambda x: (x["evrec_top5"] + x["evrec_2048"] + x["evrec_4096"]) / 3  # noqa: E731
NAME = {"fixed": "fixed", "recursive": "recursive", "semantic": "semantic", "paragraph": "paragraph", "docling": "Docling 구조",
        "semantic_ward": "정확한 Ward", "struct_ward": "구조 Ward(α 0.75)"}


def candidates(ds_name):
    """(행 이름, 설정 이름, 청크 경로, 검색 결과 경로(확장자 없이), 개발 점수, 평가 점수 dict, 순위 지표 dict)"""
    base = json.loads((B.OUT / "baselines.json").read_text())
    sizes = {(r["chunker"], r["target"]): r["name"] for r in json.loads((ROOT / "configs/sizes.json").read_text()) if r["dataset"] == ds_name}
    ev = {(r["chunker"], r["target"]): r for r in json.loads((ROOT / "results/retrieval/summary_eval.json").read_text()) if r["dataset"] == ds_name}
    wss = {s["theta"] // 2: s for s in map(json.loads, open(WS / "summary.jsonl")) if s["dataset"] == ds_name and s["alpha"] == 0.75 and not s.get("table_iso") and "cap" not in s}
    out = defaultdict(list)
    for r in base:
        if r["dataset"] != ds_name or r["chunker"] not in NAME:
            continue
        c, t = r["chunker"], r["target"]
        if c == "struct_ward":
            s = wss[t]; nm = f"wardS_a0.75_t{s['theta']}_l{s['lam']}"
            cp, rp = WS / "chunks" / ds_name / f"{nm}.jsonl", WS / "results" / ds_name / nm
            rank = {k: s[f"eval_{k}"] for k in M.KEYS}
        else:
            nm = sizes[(c, t)]; cp, rp = ROOT / "data/chunks" / ds_name / f"{nm}.jsonl", ROOT / "results/retrieval" / ds_name / nm
            sc = [x for x in map(json.loads, open(f"{rp}.all.scores.jsonl", encoding="utf-8")) if x["split"] == "eval"]
            rank = {k: st.mean(x[k] for x in sc) for k in M.KEYS}
        out[NAME[c]].append((f"{t}", cp, rp, r["tune"], r["eval"], rank))
    tws = {s["name"]: s for s in map(json.loads, open(TW / "summary.jsonl")) if s["dataset"] == ds_name}
    knee = json.loads((TW / f"curve_{ds_name}_t1024.json").read_text())["knee_lam"]
    for r in json.loads((B.OUT / "tree_ward.json").read_text()):
        if r["dataset"] != ds_name or r["header"]:
            continue
        s = tws[r["name"]]; cr = r.get("cross", 1.0)
        item = (f"λ{r['lam']:.1f}" + ("" if cr == 1.0 else f",c{cr:g}"), TW / "chunks" / ds_name / f"{r['name']}.jsonl", TW / "results" / ds_name / r["name"],
                r["tune"], r["eval"], {k: s[f"eval_{k}"] for k in M.KEYS})
        out["제목 트리 Ward(경계 비용)" if cr != 1.0 else "제목 트리 Ward(경계 비용 없음)"].append(item)
        if cr == 1.0 and abs(r["lam"] - knee) < 1e-6:
            out["제목 트리 Ward(팔꿈치 λ, 질문 안 봄)"].append(item)
    return {k: max(v, key=lambda x: sc3(x[3])) for k, v in out.items()}


def chunk_stats(cp, heads):
    toks, cross = [], []
    for l in open(cp, encoding="utf-8"):
        r = json.loads(l); toks.append(r["n_tokens"]); H = heads.get(r["doc_id"], [])
        cross.append(max(0, bisect.bisect_left(H, r["end"]) - bisect.bisect_right(H, r["start"])))
    t = np.array(toks)
    return {"n": len(t), "mean": t.mean(), "p10": np.percentile(t, 10), "p50": np.median(t), "p90": np.percentile(t, 90), "std": t.std(),
            "cross": float(np.mean(np.array(cross) > 0))}


def multi_section_rate(cp, heads, qs):
    by = defaultdict(list)
    for l in open(cp, encoding="utf-8"):
        r = json.loads(l); H = heads.get(r["doc_id"], [])
        by[r["doc_id"]].append((r["start"], r["end"], bisect.bisect_left(H, r["end"]) - bisect.bisect_right(H, r["start"]) > 0))
    n = m = 0
    for q in qs:
        a = min(s for s, _ in q.evidence); b = max(e for _, e in q.evidence)
        ch = [c for c in by[q.doc_id] if c[0] <= a and b <= c[1]]
        if ch:
            n += 1; m += ch[0][2]
    return m / n if n else float("nan")


def boot(a, b, docs_of, n=2000):
    qs = sorted(set(a) & set(b)); docs = sorted({docs_of[q] for q in qs}); pos = {d: i for i, d in enumerate(docs)}
    s = np.zeros(len(docs)); c = np.zeros(len(docs))
    for q in qs:
        s[pos[docs_of[q]]] += a[q] - b[q]; c[pos[docs_of[q]]] += 1
    Mx = np.random.default_rng(0).multinomial(len(docs), np.full(len(docs), 1 / len(docs)), size=n); bb = (Mx @ s) / (Mx @ c)
    lo, hi = np.percentile(bb, [2.5, 97.5])
    return ("▲" if lo > 0 else "▼" if hi < 0 else "·") + f"{s.sum() / c.sum():+.4f} [{lo:+.4f}, {hi:+.4f}]"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    md = ["# 각자 최적 설정 비교(평가 질문, 2026-11-11)\n", "고르기 = 개발 질문 [상위 5개, @2,048, @4,096] 근거 재현율 평균 최고. 굵게 = 열 1위. LumberChunker는 PDF·docx에서 제외.\n"]
    for ds_name in ("vectara", "docx_corpus", "allganize"):
        ds = load(ds_name); starts = M.token_starts(ds, log=lambda *_: None)
        qall = {q.qid: q for q in ds.questions(None)}; qev = [q for q in qall.values() if q.split == "eval"]
        heads = {}
        for p in glob.glob(str(ROOT / f"data/structure/{ds_name}/*.json")):
            if not p.endswith("_summary.json"):
                r = json.load(open(p)); heads[r["doc_id"]] = sorted(h["start"] for h in r["headings"])
        best = candidates(ds_name)
        rows = []
        for name, (cfg, cp, rp, tune, evb, rank) in best.items():
            cs = chunk_stats(cp, heads)
            rows.append({"name": name, "cfg": cfg, "dev": sc3(tune), "ev3": sc3(evb), **{k: evb[k] for k in evb if k != "n"}, **rank, **cs,
                         "multi": multi_section_rate(cp, heads, qev), "cp": cp, "rp": rp})
        rows.sort(key=lambda r: -r["ev3"])
        cols = [("ev3", "세 지표 평균"), ("evrec_top5", "상위5 재현율"), ("evrec_1024", "재현율@1k"), ("evrec_2048", "재현율@2k"), ("evrec_4096", "재현율@4k"),
                ("evfull_1024", "포함@1k"), ("evfull_2048", "포함@2k"), ("evfull_4096", "포함@4k"), ("doc_1024", "문서@1k"), ("doc_2048", "문서@2k"),
                ("ev_mrr10", "근거MRR@10"), ("doc_mrr10", "문서MRR@10"), ("doc_hit5", "문서Hit@5"), ("ev_f1_5", "근거F1@5")]
        md.append(f"\n## {ds_name}(평가 질문 {len(qev)})\n")
        md.append("| 청커 | 설정 | 개발 점수 | " + " | ".join(h for _, h in cols) + " |")
        md.append("|---|---|---|" + "---|" * len(cols))
        top = {k: max(r[k] for r in rows) for k, _ in cols}
        for r in rows:
            md.append(f"| {r['name']} | {r['cfg']} | {r['dev']:.4f} | " + " | ".join(("**%.3f**" if abs(r[k] - top[k]) < 5e-4 else "%.3f") % r[k] for k, _ in cols) + " |")
        md.append("\n| 청커 | 청크 수 | 평균 | 10% | 50% | 90% | 표준편차 | 절을 넘은 청크 | 근거가 여러 절 청크에 |")
        md.append("|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            md.append(f"| {r['name']} | {r['n']:,} | {r['mean']:.0f} | {r['p10']:.0f} | {r['p50']:.0f} | {r['p90']:.0f} | {r['std']:.0f} | {r['cross']:.1%} | {r['multi']:.1%} |")
        # 부트스트랩: 제목 트리 Ward(경계 비용 > 없음 중 개발 점수 높은 판) − Docling, 구조 Ward
        tw = max([r for r in rows if r["name"].startswith("제목 트리 Ward(경계")], key=lambda r: r["dev"])
        per = {}
        for r in [tw] + [x for x in rows if x["name"] in ("Docling 구조", "구조 Ward(α 0.75)")]:
            s = B.evaluate(ds, starts, qall, r["cp"], Path(str(r["rp"]) + ".hits.jsonl"))
            per[r["name"]] = {x["qid"]: sc3(x) for x in s if x["split"] == "eval"}
        docs_of = {q.qid: q.doc_id for q in qev}
        md.append(f"\n부트스트랩(세 지표 평균, 문서 단위 95%): **{tw['name']} {tw['cfg']}** − Docling 구조 {boot(per[tw['name']], per['Docling 구조'], docs_of)}, "
                  f"− 구조 Ward {boot(per[tw['name']], per['구조 Ward(α 0.75)'], docs_of)}\n")
        print(ds_name, "끝", flush=True)
    (OUT / "compare.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("저장", OUT / "compare.md")


if __name__ == "__main__":
    main()
