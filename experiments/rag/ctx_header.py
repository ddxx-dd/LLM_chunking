"""구조 문맥(제목 경로) 임베딩 시험(tests 전용, 2026-11-13).

청크 위치·채점은 그대로 두고, 임베딩할 글만 "문서 제목\\n상위 제목\\n…\\n청크 글"로 바꿔 검색한다
(Docling contextualize 형식, Anthropic Contextual Retrieval·StrucChunk 제목 경로와 같은 생각). 모든 구조 청커에 똑같이 적용.
제목 경로 = 구조 파일의 제목 중 청크 시작보다 앞에 있는 것들로 만든 수준 스택(수준이 하나뿐이면 번호 깊이로 보완,
section_struct.levels_of). 청크가 제목으로 시작하면 그 제목은 이미 청크 글에 있으므로 경로에서 뺀다.

  source env.sh && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore experiments/rag/ctx_header.py --dataset vectara
결과: experiments/rag/out/ctx/{chunks,index,results}, summary.jsonl
"""
import argparse
import glob
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from chunking import section_struct as SS  # noqa: E402
from rag import budget as B, chunks as C, experiment as X, index as I, metrics as M  # noqa: E402
from rag.datasets import load  # noqa: E402

OUT = ROOT / "experiments/rag/out/ctx"


def heading_paths(ds):
    """문서마다 (제목 시작 위치 목록, 그 위치까지의 경로)."""
    out = {}
    for p in glob.glob(str(ROOT / f"data/structure/{ds.name}/*.json")):
        if p.endswith("_summary.json"):
            continue
        r = json.load(open(p, encoding="utf-8")); d = r["doc_id"]
        if d not in ds.docs:
            continue
        text = ds.docs[d]
        heads = sorted(r["headings"], key=lambda h: h["start"])
        lv = SS.levels_of(text, heads)
        stack, starts, paths = [], [], []
        for h, l in zip(heads, lv):
            stack = [x for x in stack if x[0] < l] + [(l, " ".join(text[h["start"]:h["end"]].split()))]
            starts.append(h["start"]); paths.append([t for _, t in stack])
        out[d] = (starts, paths)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--names", default="struct,struct_recursive,TW")
    ap.add_argument("--no-title", action="store_true", help="문서 제목 없이 장·절 제목 경로만")
    a = ap.parse_args()
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)  # noqa: E731
    from common.models import load_embedder, make_encode
    import bisect
    ds = load(a.dataset)
    titles = {}
    for d in ds.docs:
        cj = ROOT / "data/clean_text" / ds.name / f"{d}.json"
        titles[d] = (json.loads(cj.read_text(encoding="utf-8")).get("title") or "") if cj.exists() else ""
    hp = heading_paths(ds)
    bud = json.loads((ROOT / "results/main/summary_budget.json").read_text())
    tw = next(r["name"] for r in bud if r["dataset"] == ds.name and r["name"].startswith("tw_"))
    base = make_encode(load_embedder()); plain = lambda t: I.embed(t, base, log=None)[0]  # noqa: E731
    starts = M.token_starts(ds, log=log); qs = {q.qid: q for q in ds.questions(None)}
    for src in a.names.split(","):
        src = tw if src == "TW" else src
        name = f"{src}_{'p' if a.no_title else 'h'}"
        rows = []
        for l in open(ROOT / "data/chunks" / ds.name / f"{src}.jsonl", encoding="utf-8"):
            r = json.loads(l); d = r["doc_id"]
            hs, ps = hp.get(d, ([], []))
            k = bisect.bisect_right(hs, r["start"]) - 1
            path = list(ps[k]) if k >= 0 else []
            if k >= 0 and hs[k] == r["start"] and path:
                path = path[:-1]                           # 청크가 이 제목으로 시작 → 글에 이미 있음
            head = [t for t in ([] if a.no_title else [titles.get(d, "")]) + path if t]
            r["text"] = "\n".join(head + [r["text"]]) if head else r["text"]
            rows.append(r)
        out, meta, _ = C.paths(ds.name, name, OUT / "chunks")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        meta.write_text(json.dumps({"dataset": ds.name, "chunker": f"{src}+{'장절경로' if a.no_title else '제목경로'}(tests)", "params": {"src": src}, "corpus_hash": C.corpus_hash(ds.docs),
                                    "chunks_version": C.VERSION, "name": name, "summary": C.summary(rows),
                                    "created": datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False, indent=1), encoding="utf-8")
        rec = {"name": name, "corpus_hash": C.corpus_hash(ds.docs), "target": 0, "chunker": name}
        r2 = X.run_config(ds, rec, plain, starts, chunks_root=OUT / "chunks", index_root=OUT / "index", results_root=OUT / "results", log=log)
        sc = B.evaluate(ds, starts, qs, out, I.hits_path(ds.name, name, OUT / "results"))
        rec_out = {"dataset": ds.name, "name": name, "src": src, "variant": "p" if a.no_title else "h",
                   **{sp: {**B.mean_by(sc, None if sp == "all" else sp), **{kk: r2[sp][kk] for kk in M.KEYS}} for sp in ("all", "tune", "eval")}}
        with open(OUT / "summary.jsonl", "a") as f:
            f.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
        log(f"끝 {name}: 평가 근거MRR {r2['eval']['ev_mrr10']:.4f}, 평가 @2k {rec_out['eval']['evrec_2048']:.4f}")


if __name__ == "__main__":
    main()
