"""본 실험(2026-11-12): 기준선 5개(기본값·흔한 값) + 제목 트리 Ward(팔꿈치 λ)를 같은 검색·채점으로 비교(PDF·docx 데이터셋).

  source env.sh && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore scripts/run_main.py --dataset vectara
  옵션: --chunkers fixed,recursive,semantic,paragraph,struct,tree_ward

설정(사용자 결정 2026-11-11): fixed·recursive 256 bge-m3 토큰(겹침 없음), semantic LangChain 기본값(백분위 95, buffer 1),
paragraph 문단 하나 = 청크 하나, struct 절 단위 max 400, tree_ward λ = 데이터셋별 개발 질문 튜닝값(scripts/tree_ward_tune.py), θ 400. 머리말 없음(청크 글만 임베딩).
단계: 청킹(data/chunks, 있으면 건너뜀) → 인덱스·검색(코퍼스 전체, 상위 100) → 순위 지표(M.KEYS) → 예산 지표(rag.budget).
결과: results/main/<데이터셋>/<설정>.{hits,all.scores,budget}.jsonl, results/main/summary_{all,tune,eval}.json(순위),
     results/main/summary_budget.json(예산, 분할 all/tune/eval). 본 표 = 질문 전체(all, 사용자 결정 2026-11-12).
"""
import argparse
import json
import sys
import time
from pathlib import Path

from common.config import ROOT
from common.filelock import locked
from rag import budget as B
from rag import chunks as C
from rag import experiment as X
from rag import index as I
from rag import metrics as M
from rag.datasets import load

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tree_ward_tune as TUNE  # noqa: E402

RES = ROOT / "results/main"
CONFIGS = {"fixed": {"chunk_size": 256, "unit": "token"}, "recursive": {"chunk_size": 256, "unit": "token"}, "semantic": {},
           "paragraph": {"raw": 1}, "struct": {}, "struct_rec": {"split": "recursive"}, "tree_ward": None}
# tree_ward(2026-11-13 개선판 C): θ 400(struct와 같음), λ = 데이터셋별 개발 질문 튜닝값(scripts/tree_ward_tune.py)


def save_budget(ds, name, chunker, sc):
    p = RES / ds.name / f"{name}.budget.jsonl"
    p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in sc), encoding="utf-8")
    row = {"dataset": ds.name, "name": name, "chunker": chunker, **{sp: B.mean_by(sc, None if sp == "all" else sp) for sp in ("all", "tune", "eval")}}
    sp = RES / "summary_budget.json"
    with locked(sp):
        data = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else []
        data = [r for r in data if (r["dataset"], r["name"]) != (ds.name, name)] + [row]
        data.sort(key=lambda r: (r["dataset"], r["name"]))
        sp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--chunkers", default=",".join(CONFIGS))
    a = ap.parse_args()
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)  # noqa: E731
    from common.models import load_embedder, make_encode, make_token_counter
    t0 = time.time()
    ds = load(a.dataset)
    count = make_token_counter()
    base = make_encode(load_embedder())
    plain = lambda texts: I.embed(texts, base, log=None)[0]  # noqa: E731
    starts = M.token_starts(ds, log=log)
    qs = {q.qid: q for q in ds.questions(None)}
    log(f"{ds.name}: 문서 {len(ds.docs):,}, 질문 {len(qs):,}")
    for label in a.chunkers.split(","):
        t1 = time.time()
        chunker = {"struct_rec": "struct"}.get(label, label)
        encode = C.memo_encode(plain) if chunker in C.NEEDS_ENCODE else None
        params = CONFIGS[label]
        if label == "tree_ward":
            cp = TUNE.tune_path(ds.name)
            cal = json.loads(cp.read_text()) if cp.exists() else None
            if cal is None or cal.get("corpus_hash") != C.corpus_hash(ds.docs):
                raise SystemExit(f"{cp} 없음 또는 코퍼스 다름: scripts/tree_ward_tune.py 먼저")
            params = {"lam": cal["best_lam"], "theta": cal["theta"]}
            log(f"tree_ward λ* = {params['lam']}(개발 질문 튜닝), θ = {params['theta']}")
        name = C.build(ds, chunker, params, encode=encode, count=count)
        del encode
        rec = {"name": name, "corpus_hash": C.corpus_hash(ds.docs), "target": 0, "chunker": label}
        out = X.run_config(ds, rec, plain, starts, results_root=RES, log=log)
        cp = C.paths(ds.name, name)[0]
        sc = B.evaluate(ds, starts, qs, cp, I.hits_path(ds.name, name, RES))
        bud = save_budget(ds, name, label, sc)
        log(f"끝 {ds.name}/{name}: 근거 MRR@10 {out['all']['ev_mrr10']:.3f}, 상위5 재현율 {bud['all']['evrec_top5']:.3f}, "
            f"@2k {bud['all']['evrec_2048']:.3f}, @4k {bud['all']['evrec_4096']:.3f} ({time.time() - t1:.0f}s)")
    log(f"{ds.name} 전체 끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
