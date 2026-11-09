"""src semantic_ward(정확한 Ward, lam)가 tests/chunking/ward_variants.py의 dp+c2 판과 같은 청크를 내는지 대조(2026-11-09).

  source env.sh && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore tests/chunking/ward_dp_src_check.py
같은 λ(tests 판 탐색 기록의 마지막 값)로 문서 일부를 src로 청킹해 경계를 비교한다. 인코딩은 scripts/tune.py와 같은 방식(index.embed).
"""
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from common.models import load_embedder, make_encode, make_token_counter  # noqa: E402
from rag import chunks as C  # noqa: E402
from rag import index as I  # noqa: E402
from rag.datasets import load  # noqa: E402

count = make_token_counter()
base = make_encode(load_embedder())
encode = C.memo_encode(lambda t: I.embed(t, base, log=None)[0])
lam_of = {s["dataset"]: s["tries"][-1][0] for s in map(json.loads, open(ROOT / "tests/chunking/out/wv/summary.jsonl")) if s["variant"] == "dp+c2"}
for ds_name, n in (("gutenqa", 15), ("vectara", 60), ("docx_corpus", 60)):
    ds = load(ds_name)
    ref = {}
    for l in open(glob.glob(str(ROOT / f"tests/chunking/out/wv/chunks/{ds_name}/dp_c2_t1024_l*.jsonl"))[0], encoding="utf-8"):
        r = json.loads(l)
        ref.setdefault(r["doc_id"], []).append(r["start"])
    same = diff = b_all = b_same = 0
    for d in sorted(ds.docs)[:n]:
        pieces = C.split_doc(ds.docs[d], "semantic_ward", {"theta": 1024, "lam": lam_of[ds_name], "protect": 0}, ds.lang, encode, count)
        spans, _ = C.align(ds.docs[d], pieces, False, d)
        C.check(ds.docs[d], spans, pieces, False, d)
        st = [s for s, _ in spans]
        same += st == ref[d]; diff += st != ref[d]
        b_all += len(ref[d]); b_same += len(set(st) & set(ref[d]))
    print(f"{ds_name}: λ {lam_of[ds_name]}, 문서 {n}편 위치 검사 통과, tests 판과 같음 {same} / 다름 {diff}, 경계 일치 {b_same}/{b_all} ({b_same / b_all:.2%})", flush=True)
