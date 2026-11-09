"""구조 정보 위치 파일 만들기(2026-11-09): data/meta_text_v2 + data/clean_text → data/structure/<데이터셋>/<문서>.json + _summary.json

  PYTHONPATH=src .venv311/bin/python scripts/build_structure.py --datasets vectara,docx_corpus,allganize
clean_text는 바꾸지 않는다. 문서마다 preprocess.structure.check로 검사하고, 데이터셋별 일치율·못 찾은 예를 _summary.json에 남긴다.
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preprocess import structure as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="vectara,docx_corpus,allganize")
    a = ap.parse_args()
    for ds in a.datasets.split(","):
        out_dir = ROOT / "data/structure" / ds
        out_dir.mkdir(parents=True, exist_ok=True)
        tot, misses, docs, no_clean = Counter(), [], 0, 0
        for f in sorted((ROOT / "data/meta_text_v2" / ds).glob("*.json")):
            meta = json.loads(f.read_text(encoding="utf-8"))
            cf = ROOT / "data/clean_text" / ds / f"{meta['doc_id']}.json"
            if not cf.exists():
                no_clean += 1
                continue
            text = json.loads(cf.read_text(encoding="utf-8"))["text"]
            rec, st, miss = S.locate(meta, text)
            S.check(rec, text)
            (out_dir / f"{meta['doc_id']}.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
            tot.update(st)
            misses += [{"doc_id": meta["doc_id"], **m} for m in miss]
            docs += 1
        rate = lambda a_, b_: round(tot[a_] / tot[b_], 4) if tot[b_] else None
        summ = {"dataset": ds, "docs": docs, "meta_without_clean_text": no_clean, **dict(tot),
                "heading_rate": round(tot["heading_found"] / max(1, tot["heading"] - tot["heading_too_long"] - tot["heading_no_key"]), 4), "table_rate": rate("table_found", "table"),
                "caption_rate": rate("caption_found", "caption"), "heading_own_line_rate": rate("heading_own_line", "heading_found"),
                "caption_adjacent_rate": rate("caption_adjacent", "caption_found"),
                "miss_by_type": dict(Counter(m["type"] for m in misses)),
                "miss_examples": random.Random(0).sample(misses, min(40, len(misses)))}
        (out_dir / "_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({k: v for k, v in summ.items() if k != "miss_examples"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
