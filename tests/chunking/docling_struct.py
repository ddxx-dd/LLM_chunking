"""Docling HybridChunker 재현판(tests 전용, 2026-11-09 3단계 ③): 같은 clean_text + 같은 구조 파일(data/structure) 위에서 Docling 규칙대로 청킹.

  source env.sh && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore tests/chunking/docling_struct.py --dataset vectara --target 512

Docling(docling-core HybridChunker, 설치된 소스 확인) 규칙과 재현
  ① 요소 하나 = 청크 하나(HierarchicalChunker): 요소 = clean_text 빈 줄 문단, 구조 파일의 표(+앞에 붙은 캡션)는 한 요소.
     제목 경로 = 구조 파일 제목 위치·수준으로(같은 수준 이상을 갈아 끼우는 스택).
  ② 큰 요소 나누기(_split_using_plain_text·segment): 토큰 > max_tokens인 요소만. 글은 semchunk(Docling과 같은 라이브러리, bge-m3 토큰 수,
     chunk_size = max_tokens), 표는 줄 단위로 담되 머리 행을 조각마다 반복하고 캡션(앞글)은 첫 조각에만(LineBasedTokenChunker).
  ③ 같은 제목 경로 합치기(_merge_chunks_with_matching_metadata): 이웃 청크의 제목 경로가 같고 합친 토큰 ≤ max_tokens인 동안 앞에서부터 합침.
Docling과 다른 점(채점·공정성 때문, 기록): 제목 줄은 메타데이터로만 두지 않고 바로 아래 요소 앞에 둠(원문을 빠짐없이 덮어야 함),
  크기는 청크 글 토큰으로만 셈(Docling은 제목 경로를 붙인 글로 셈 — 우리는 모든 청커가 '청크 글 = 임베딩 글'),
  머리 행 복사 조각은 앞 청크와 합치지 않음(청크 구간 = 복사본 + 원문 한 구간 형식 유지).
크기: max_tokens를 이분 탐색해 평균을 목표 ±1%에. 평가: rag.experiment.run_config(같은 채점, 여러 구간 청크 지원).
"""
import argparse
import json
import re
import statistics as st
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import semchunk

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preprocess import structure as S  # noqa: E402
from rag import chunks as C  # noqa: E402
from rag import experiment as X  # noqa: E402
from rag import index as I  # noqa: E402
from rag import metrics as M  # noqa: E402
from rag.datasets import load  # noqa: E402

OUT = HERE / "out" / "ds"
PARA = re.compile(r"\n[ \t]*\n")


def paragraphs(text, s, e):
    """[s, e) 안의 빈 줄 문단 → [(시작, 끝)](앞뒤 공백 뺀 원문 위치)."""
    out, pos = [], s
    for m in list(PARA.finditer(text, s, e)) + [None]:
        a, b = pos, (m.start() if m else e)
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if a < b:
            out.append((a, b))
        if m:
            pos = m.end()
    return out


def items_of(text, srec):
    """→ 요소 목록 [{main, kind, table, path}] (원문 순서, 제목만 담은 문단은 다음 요소 앞에 붙임)."""
    raw, pos = [], 0
    for t in srec["tables"]:
        cap = t["caption"] if (t["caption"] and t["caption"]["adjacent"] and t["caption"]["end"] <= t["start"]) else None
        rs = cap["start"] if cap else t["start"]
        raw += [{"main": p, "kind": "text"} for p in paragraphs(text, pos, rs)]
        raw.append({"main": (rs, t["end"]), "kind": "table", "table": t, "cap": cap})
        pos = t["end"]
    raw += [{"main": p, "kind": "text"} for p in paragraphs(text, pos, len(text))]
    heads = {h["start"]: h for h in srec["headings"]}
    stack, out, pending = {}, [], None
    for it in raw:
        s0, e0 = it["main"]
        hs = [h for a, h in heads.items() if s0 <= a < e0 and (a == s0 or text[a - 1] == "\n")]   # 이 요소 안 줄 시작 제목(앞에서부터)
        for h in sorted(hs, key=lambda h: h["start"]):
            lv = h["level"] if h["level"] is not None else 1
            for k in [k for k in stack if k >= lv]:
                stack.pop(k)
            stack[lv] = text[h["start"]:h["end"]]
        only_head = bool(hs) and len(hs) == 1 and hs[0]["start"] == s0 and e0 <= hs[0]["end"] and it["kind"] == "text"
        if only_head:
            pending = s0 if pending is None else pending
            continue
        if pending is not None:
            it = {**it, "main": (pending, e0)}
            pending = None
        it["path"] = tuple(stack[k] for k in sorted(stack))
        out.append(it)
    if pending is not None:                                  # 문서 끝 제목
        if out:
            out[-1]["main"] = (out[-1]["main"][0], max(out[-1]["main"][1], len(text.rstrip())))
        else:
            out.append({"main": (pending, len(text.rstrip())), "kind": "text", "path": ()})
    return out


def split_item(text, it, max_tokens, count, sem):
    """② 큰 요소 나누기 → 청크 목록 [{main, copies, path, tok}]."""
    s0, e0 = it["main"]
    tok = count([text[s0:e0]])[0]
    if tok <= max_tokens:
        return [{"main": (s0, e0), "copies": [], "path": it["path"], "tok": tok}]
    if it["kind"] == "table":
        t = it["table"]
        head = tuple(t["header"])
        fixed_end = max([head[1]] + [x[1] for x in t["sep"]])
        rows = [tuple(r) for r in t["rows"] if r[0] >= fixed_end]
        out, i, first = [], 0, True
        while i < len(rows):
            copies = [] if first else [head]
            start = s0 if first else rows[i][0]
            j = i
            while j < len(rows) and count(["\n".join([text[a:b] for a, b in copies] + [text[start:rows[j][1]]])])[0] <= max_tokens:
                j += 1
            if j == i:
                if copies:                                   # 머리 행 + 행 하나도 넘침 → 머리 행 없이
                    copies = []
                    while j < len(rows) and count([text[start:rows[j][1]]])[0] <= max_tokens:
                        j += 1
                if j == i:                                   # 행 하나(첫 조각이면 앞 머리 부분 포함)가 혼자 넘침 → semchunk로
                    seg_s, seg_e = start, rows[i][1]
                    segs, offs = sem(text[seg_s:seg_e], offsets=True)
                    out += [{"main": (seg_s + a, seg_s + b), "copies": [], "path": it["path"]} for a, b in offs if text[seg_s + a:seg_s + b].strip()]
                    i, first = i + 1, False
                    continue
            out.append({"main": (start, rows[j - 1][1]), "copies": copies, "path": it["path"]})
            i, first = j, False
        if not rows:
            segs, offs = sem(text[s0:e0], offsets=True)
            out = [{"main": (s0 + a, s0 + b), "copies": [], "path": it["path"]} for a, b in offs if text[s0 + a:s0 + b].strip()]
    else:
        segs, offs = sem(text[s0:e0], offsets=True)
        out = [{"main": (s0 + a, s0 + b), "copies": [], "path": it["path"]} for a, b in offs if text[s0 + a:s0 + b].strip()]
    for c in out:                                            # semchunk 위치의 앞뒤 공백 정리
        a, b = c["main"]
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        c["main"] = (a, b)
    toks = count(["\n".join([text[a:b] for a, b in c["copies"]] + [text[c["main"][0]:c["main"][1]]]) for c in out])
    for c, t_ in zip(out, toks):
        c["tok"] = int(t_)
    return out


def merge_peers(chs, max_tokens):
    """③ 같은 제목 경로 이웃 합치기(앞에서부터, 합친 토큰 ≤ max_tokens; 머리 행 복사 조각은 앞 청크와 합치지 않음)."""
    out = []
    for c in chs:
        if out and not c["copies"] and out[-1]["path"] == c["path"] and out[-1]["tok"] + c["tok"] <= max_tokens:
            p = out[-1]
            out[-1] = {"main": (p["main"][0], c["main"][1]), "copies": p["copies"], "path": p["path"], "tok": p["tok"] + c["tok"]}
        else:
            out.append(dict(c))
    return out


def chunk_doc(text, srec, max_tokens, count, sem):
    its = items_of(text, srec)
    chs = [c for it in its for c in split_item(text, it, max_tokens, count, sem)]
    return merge_peers(chs, max_tokens)


def check(text, srec, chs):
    C.check(text, [c["main"] for c in chs], [text[a:b] for a, b in [c["main"] for c in chs]], False, srec["doc_id"])
    ok = {tuple(t["header"]) for t in srec["tables"]}
    assert all(tuple(x) in ok for c in chs for x in c["copies"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--target", type=int, default=512)
    a = ap.parse_args()
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)
    t0 = time.time()
    ds = load(a.dataset)
    from common.models import load_embedder, make_encode, make_token_counter
    count = make_token_counter()
    sem_cache = {}
    srecs = {}
    for d in sorted(ds.docs):
        sp = ROOT / "data/structure" / ds.name / f"{d}.json"
        srecs[d] = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {"doc_id": d, "clean_text_sha1": S.sha1(ds.docs[d]), "headings": [], "tables": []}
        assert srecs[d]["clean_text_sha1"] == S.sha1(ds.docs[d]), d

    def counter1(t):
        return count([t])[0]

    def run(mt):
        if mt not in sem_cache:
            sem = semchunk.chunkerify(counter1, chunk_size=mt)
            sem_cache.clear()
            sem_cache[mt] = {d: chunk_doc(ds.docs[d], srecs[d], mt, count, sem) for d in sorted(ds.docs)}
        return sem_cache[mt]

    lo, hi, tries, best = int(a.target * 0.6), int(a.target * 3), [], None
    for _ in range(14):
        mt = (lo + hi) // 2
        res = run(mt)
        m = st.mean(c["tok"] for chs in res.values() for c in chs)
        tries.append((mt, round(m, 1)))
        log(f"max_tokens {mt} → 평균 {m:.1f}")
        if best is None or abs(m - a.target) < abs(best[1] - a.target):
            best = (mt, m)
        if abs(m - a.target) <= 0.005 * a.target or hi - lo <= 1:
            break
        lo, hi = (mt, hi) if m < a.target else (lo, mt)
    mt = best[0]
    res = run(mt)
    rows = []
    for d in sorted(ds.docs):
        chs = res[d]
        check(ds.docs[d], srecs[d], chs)
        texts = ["\n".join([ds.docs[d][x:y] for x, y in c["copies"]] + [ds.docs[d][c["main"][0]:c["main"][1]]]) for c in chs]
        toks = count(texts) if texts else []
        for i, (c, tx, t_) in enumerate(zip(chs, texts, toks)):
            row = {"chunk_id": f"{d}#{i}", "doc_id": d, "i": i, "start": c["main"][0], "end": c["main"][1], "n_tokens": int(t_), "text": tx}
            if c["copies"]:
                row["copies"] = [list(x) for x in c["copies"]]
            rows.append(row)
    name = f"doclingS_m{mt}"
    out, meta, _ = C.paths(ds.name, name, OUT / "chunks")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    meta.write_text(json.dumps({"dataset": ds.name, "chunker": "docling_struct(tests)", "params": {"max_tokens": mt}, "corpus_hash": C.corpus_hash(ds.docs),
                                "chunks_version": C.VERSION, "name": name, "summary": C.summary(rows), "created": datetime.now().isoformat(timespec="seconds")},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    toks = [r["n_tokens"] for r in rows]
    q = np.percentile(toks, [10, 50, 90])
    log(f"{name}: 청크 {len(rows):,}, 평균 {st.mean(toks):.1f}, 10/50/90% {q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f}, 머리 행 복사 청크 {sum('copies' in r for r in rows)}")
    base = make_encode(load_embedder())
    encode = C.memo_encode(lambda texts: I.embed(texts, base, log=None)[0])
    rec = {"name": name, "corpus_hash": C.corpus_hash(ds.docs), "target": a.target, "chunker": "docling_struct"}
    r2 = X.run_config(ds, rec, encode, M.token_starts(ds), chunks_root=OUT / "chunks", index_root=OUT / "index", results_root=OUT / "results", log=log)
    rec_out = {"dataset": ds.name, "target": a.target, "max_tokens": mt, "mean": round(st.mean(toks), 1), "p10": float(q[0]), "p50": float(q[1]), "p90": float(q[2]),
               "tries": tries, **{f"{sp}_{k}": r2[sp][k] for sp in ("tune", "eval", "all") for k in M.KEYS}, "seconds": round(time.time() - t0)}
    with open(OUT / "summary.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
    log("끝 " + json.dumps({k: rec_out[k] for k in ("dataset", "target", "mean", "eval_ev_mrr10", "all_ev_mrr10")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
