"""여러 구간 청크 채점 확장(2026-11-09) 회귀 검사: 저장된 모든 설정을 새 채점으로 다시 계산해 질문별 6개 지표가 저장값과 같은지(1e-12).

  PYTHONPATH=src .venv311/bin/python tests/rag/multispan_regression.py --dataset vectara
검색은 다시 하지 않는다(저장된 상위 100 결과). 결과: tests/rag/out/multispan_regression_<데이터셋>.json
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rag import chunks as C  # noqa: E402
from rag import index as I  # noqa: E402
from rag import metrics as M  # noqa: E402
from rag.datasets import load  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    ds = load(a.dataset)
    starts = M.token_starts(ds, log=lambda *_: None)
    names = sorted({r["name"] for r in json.loads((ROOT / "results/retrieval/summary_all.json").read_text(encoding="utf-8")) if r["dataset"] == ds.name}
                   | {p.name[:-len(".all.scores.jsonl")] for p in (ROOT / "results/retrieval" / ds.name).glob("*.all.scores.jsonl")})
    out, bad = [], 0
    for name in names:
        hp = ROOT / "results/retrieval" / ds.name / f"{name}.hits.jsonl"
        if not hp.exists() or not C.paths(ds.name, name)[0].exists():
            out.append({"name": name, "skip": "검색 결과 또는 청크 파일 없음"})
            continue
        rows = C.load_chunks(ds, name)
        hits = I.load_hits(ds.name, name)
        new = {x["qid"]: x for x in M.score(ds, rows, hits, starts, None)}
        old = {x["qid"]: x for x in map(json.loads, open(ROOT / "results/retrieval" / ds.name / f"{name}.all.scores.jsonl", encoding="utf-8"))}
        diff = max(abs(new[q][k] - old[q][k]) for q in old for k in M.KEYS)
        same_q = set(new) == set(old)
        ok = diff <= 1e-12 and same_q
        bad += not ok
        out.append({"name": name, "questions": len(old), "max_abs_diff": diff, "same_questions": same_q, "ok": ok})
        print(f"{ds.name} {name}: 질문 {len(old)}, 최대 차이 {diff:.1e} {'OK' if ok else '★ 다름'}", flush=True)
    (ROOT / "tests/rag/out").mkdir(parents=True, exist_ok=True)
    (ROOT / f"tests/rag/out/multispan_regression_{ds.name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"== {ds.name}: 설정 {len([o for o in out if 'skip' not in o])}개 검사, 다름 {bad}, 건너뜀 {len([o for o in out if 'skip' in o])}")


if __name__ == "__main__":
    main()
