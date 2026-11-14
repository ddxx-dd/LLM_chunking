"""제목 트리 Ward(tests/chunking/out/tw) 결과를 토큰 예산 지표로 채점해 out/budget/tree_ward.json에 덧붙임(2026-11-11)."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tests/rag"))
import budget_eval as B
from rag import metrics as M
from rag.datasets import load
TW = ROOT / "tests/chunking/out/tw"
outp = B.OUT / "tree_ward.json"
done = {(r["dataset"], r["name"]) for r in (json.loads(outp.read_text()) if outp.exists() else [])}
res = json.loads(outp.read_text()) if outp.exists() else []
summ = [json.loads(l) for l in open(TW / "summary.jsonl")]
for ds_name in sorted({s["dataset"] for s in summ}):
    todo = [s for s in summ if s["dataset"] == ds_name and (ds_name, s["name"]) not in done]
    if not todo:
        continue
    ds = load(ds_name); starts = M.token_starts(ds, log=lambda *_: None); qs = {q.qid: q for q in ds.questions(None)}
    for s in todo:
        sc = B.evaluate(ds, starts, qs, TW / "chunks" / ds_name / f"{s['name']}.jsonl", TW / "results" / ds_name / f"{s['name']}.hits.jsonl")
        r = {"dataset": ds_name, "name": s["name"], "lam": s["lam"], "header": s["header"], "cross": s.get("cross", 1.0), "mean": s["mean"], "tune": B.mean_by(sc, "tune"), "eval": B.mean_by(sc, "eval")}
        res.append(r); e = r["eval"]
        print(ds_name, s["name"], "개발 %.3f | 평가 @1024 %.3f @2048 %.3f @4096 %.3f 포함@2048 %.3f 문서@2048 %.3f" % (r["tune"]["evrec_2048"], e["evrec_1024"], e["evrec_2048"], e["evrec_4096"], e["evfull_2048"], e["doc_2048"]), flush=True)
outp.write_text(json.dumps(res, ensure_ascii=False, indent=1))
