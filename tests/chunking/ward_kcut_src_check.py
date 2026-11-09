"""src semantic_ward(개수로 자르기)가 tests/chunking/ward_variants.py의 kcut+c2 판과 같은 청크를 내는지 대조(2026-11-08).

  source env.sh && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore tests/chunking/ward_kcut_src_check.py
"""
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from common.models import load_embedder, make_encode, make_token_counter  # noqa: E402
from rag import chunks as C  # noqa: E402
from rag.datasets import load  # noqa: E402

count = make_token_counter()
from rag import index as I  # noqa: E402
base = make_encode(load_embedder())
encode = C.memo_encode(lambda t: I.embed(t, base, log=None)[0])   # scripts/tune.py와 같은 인코딩(길이순 배치)
for ds_name, n in (("gutenqa", 15), ("vectara", 60), ("docx_corpus", 60), ("allganize", 20)):
    ds = load(ds_name)
    files = glob.glob(str(ROOT / f"tests/chunking/out/wv/chunks/{ds_name}/kcut_c2_t1024_s514.0.jsonl"))
    ref = {}
    if files:
        for l in open(files[0], encoding="utf-8"):
            r = json.loads(l)
            ref.setdefault(r["doc_id"], []).append((r["start"], r["end"]))
    same = diff = 0
    for d in sorted(ds.docs)[:n]:
        pieces = C.split_doc(ds.docs[d], "semantic_ward", {"theta": 1024, "size": 514.0, "protect": 0}, ds.lang, encode, count)
        spans, _ = C.align(ds.docs[d], pieces, False, d)
        C.check(ds.docs[d], spans, pieces, False, d)
        if d in ref:
            same += spans == ref[d]
            diff += spans != ref[d]
    print(f"{ds_name}: 문서 {n}편 src 청크 위치 검사 통과" + (f", tests 판과 같음 {same} / 다름 {diff}" if ref else " (tests 판 없음)"), flush=True)
