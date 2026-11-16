"""구조 Ward 시험(tests 전용, 2026-11-09 3단계-나). src는 바꾸지 않는다.

  준비(데이터셋마다 한 번): 구조 단위 만들기 + 단위 임베딩 → 캐시
    source env.sh && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore experiments/chunking/ward_struct.py --dataset vectara --prepare
  α 하나 시험: λ 이분 탐색(평균 = 목표 ±0.5%) → 청크 저장 → 검색·채점(rag.experiment.run_config)
    ... ward_struct.py --dataset vectara --alpha 0.5

구조 단위(data/structure 위치 파일, clean_text 해시가 맞아야 함)
  ① 표: 표에 붙은 캡션(앞쪽) + 표 ≤ θ → 쪼개지 않는 한 단위. > θ → 행 경계에서 조각: 첫 조각 = 캡션 + 머리 행 + 구분선 + 행들(원문 한 구간),
        다음 조각 = [캡션 복사] + [머리 행 복사] + 행들. 조각마다 θ 이하(복사본 포함). 캡션 + 머리 행 + 행 하나가 θ를 넘으면 캡션 복사를 빼고,
        머리 행 + 행 하나도 넘으면 복사 없이, 행 하나가 혼자 θ를 넘으면 그 행만 토큰 경계에서 자름. 떨어진 캡션·표 뒤 캡션은 복사하지 않음(본문 문단).
  ② 제목: 제목만 담은 단위는 다음 단위와 묶음(합이 θ 이하일 때) → 제목이 청크 끝에 홀로 남지 않음.
  ③ 제목 앞 경계: 제목으로 시작하는 청크의 벌점 = λ(1 − α). 제목 수준은 쓰지 않음(사용자 결정).
  나머지: units.make_units(보호 없음) 그대로.
정확한 Ward(동적 계획법) 확장: 청크 벌점 = 시작 단위에 따라 λ 또는 λ(1 − α), 복사본이 있는 단위는 청크 맨 앞에만(→ 청크 구간 = 복사본 + 원문 한 구간).
청크 글 = 복사본 원문들 + 본문 구간 원문을 '\\n'으로 이음, 청크 줄의 copies = 복사본 위치(rag.chunks.row_spans).
"""
import argparse
import json
import pickle
import statistics as st
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chunking import units as L  # noqa: E402
from preprocess import structure as S  # noqa: E402
from rag import chunks as C  # noqa: E402
from rag import experiment as X  # noqa: E402
from rag import index as I  # noqa: E402
from rag import metrics as M  # noqa: E402
from rag.datasets import load  # noqa: E402

OUT = HERE / "out" / "ws"
CAP_FACTOR = 2.0


# ---------- 구조 단위 ----------

def spans_of(text, us, base=0):
    """단위 글 목록 → [(시작, 끝)](원문 위치, 끝 = 마지막 공백 아닌 글자 다음). 단위는 원문 글자를 공백만 바꿔 담는다."""
    idx = [i for i, ch in enumerate(text) if not ch.isspace()]
    out, n = [], 0
    for u in us:
        k = len("".join(u.split()))
        out.append((base + idx[n], base + idx[n + k - 1] + 1))
        n += k
    if n != len(idx):
        raise ValueError("단위 글자가 원문과 다름")
    return out


def plain_units(text, s, e, count, lang, theta):
    seg = text[s:e]
    if not seg.strip():
        return []
    us = [u for u, _ in L.make_units(seg, count, lang, theta, protect=False)]
    return [{"main": sp, "copies": []} for sp in spans_of(seg, us, s)]


def table_units(text, t, count, theta):
    """표 하나(+ 앞쪽에 붙은 캡션) → 단위 목록."""
    cap = t["caption"] if (t["caption"] and t["caption"]["adjacent"] and t["caption"]["end"] <= t["start"]) else None
    rs = cap["start"] if cap else t["start"]
    re_ = t["end"]
    if count([text[rs:re_]])[0] <= theta:
        return [{"main": (rs, re_), "copies": [], "table": True}]
    rows = [tuple(r) for r in t["rows"]]
    head = tuple(t["header"])
    last_fixed = max([head[1]] + [s_[1] for s_ in t["sep"]])           # 머리 행·구분선 끝(첫 조각에 원문 그대로)
    rows = [r for r in rows if r[0] >= last_fixed]
    if not rows:                                                       # 머리 행·구분선만으로 θ 초과(드묾) → 일반 단위
        return [{"main": sp, "copies": []} for sp in spans_of(text[rs:re_], [u for u, _ in L.make_units(text[rs:re_], count, "en", theta, protect=False)], rs)]
    rtok = count([text[a:b] for a, b in rows])
    out, i = [], 0
    first = True
    while i < len(rows):
        if first:
            copies, start = [], rs
        else:
            copies = ([(cap["start"], cap["end"])] if cap else []) + [head]
            start = rows[i][0]
        while True:                                                    # 넣을 수 있는 행 수를 늘려 가며 실제 토큰으로 확인
            j = i
            while j < len(rows):
                body = text[start:rows[j][1]]
                if count(["\n".join([text[a:b] for a, b in copies] + [body])])[0] > theta:
                    break
                j += 1
            if j > i:
                break
            if copies:                                                 # 행 하나도 못 넣음 → 캡션 복사부터 빼고, 그다음 머리 행 복사도 뺌
                copies = copies[1:] if len(copies) > 1 else []
                continue
            if first:                                                  # 첫 조각(캡션 + 머리 행 + 구분선)에 행 하나도 못 넣음 → 머리 부분만 한 단위
                seg = text[start:last_fixed]                           # 머리 부분이 혼자 θ를 넘으면(머리 행이 아주 긴 표) 일반 단위 규칙으로 잘게(2026-11-09 θ 256 실측)
                if count([seg])[0] <= theta:
                    out.append({"main": (start, last_fixed), "copies": [], "table": True})
                else:
                    us = [u for u, _ in L.make_units(seg, count, "en", theta, protect=False)]
                    out += [{"main": sp, "copies": [], "table": True} for sp in spans_of(seg, us, start)]
                first = False
                start = rows[i][0]
                continue
            # 행 하나가 혼자 θ 초과 → 그 행만 토큰 경계에서 자름(복사 없음)
            pieces = L.token_cut(text[rows[i][0]:rows[i][1]], theta, count)
            out += [{"main": sp, "copies": [], "table": True} for sp in spans_of(text[rows[i][0]:rows[i][1]], pieces, rows[i][0])]
            i += 1
            j = None
            break
        if j is None:
            first = False
            continue
        out.append({"main": (start, rows[j - 1][1]), "copies": copies, "table": True})
        i, first = j, False
    return out


def struct_units(text, srec, count, lang, theta):
    """문서 → 구조 단위 목록 [{main, copies, table?, head}] (원문 순서, main이 원문을 빈틈없이 덮음)."""
    if srec["clean_text_sha1"] != S.sha1(text):
        raise ValueError(f"{srec['doc_id']}: 구조 파일이 지금 clean_text와 다름(scripts/build_structure.py 다시)")
    units, pos = [], 0
    for t in srec["tables"]:
        cap = t["caption"] if (t["caption"] and t["caption"]["adjacent"] and t["caption"]["end"] <= t["start"]) else None
        rs = cap["start"] if cap else t["start"]
        units += plain_units(text, pos, rs, count, lang, theta)
        units += table_units(text, t, count, theta)
        pos = t["end"]
    units += plain_units(text, pos, len(text), count, lang, theta)
    heads = {h["start"]: h["end"] for h in srec["headings"]}
    for u in units:
        u["text"] = "\n".join([text[a:b] for a, b in u["copies"]] + [text[u["main"][0]:u["main"][1]]])
    tok = count([u["text"] for u in units])
    for u, t_ in zip(units, tok):
        u["tok"] = int(t_)
    # ② 제목만 담은 단위 + 다음 단위 묶기
    out, i = [], 0
    while i < len(units):
        u = units[i]
        s0, e0 = u["main"]
        if (not u["copies"] and s0 in heads and e0 <= heads[s0] and i + 1 < len(units) and not units[i + 1]["copies"]
                and u["tok"] + units[i + 1]["tok"] <= theta):
            v = units[i + 1]
            m = {"main": (s0, v["main"][1]), "copies": [], "table": v.get("table", False)}
            m["text"] = text[s0:v["main"][1]]
            m["tok"] = int(count([m["text"]])[0])
            if m["tok"] <= theta:
                out.append(m)
                i += 2
                continue
        out.append(u)
        i += 1
    for u in out:
        u["head"] = u["main"][0] in heads and not u["copies"]
        u["glued_head"] = u["head"] and u["main"][1] > heads.get(u["main"][0], -1)
    return out


def check_units(text, srec, units, theta):
    """단위 검사: main이 원문을 순서대로 빈틈없이 덮음, 복사본 = 그 표의 캡션·머리 행 위치, 단위 ≤ θ(혼자 넘는 행을 자른 조각 포함),
    θ 이하 표(+캡션)는 단위 하나 안에 통째로."""
    mains = [u["main"] for u in units]
    C.check(text, mains, [text[a:b] for a, b in mains], False, srec["doc_id"])
    ok_copy = set()
    for t in srec["tables"]:
        ok_copy.add(tuple(t["header"]))
        if t["caption"]:
            ok_copy.add((t["caption"]["start"], t["caption"]["end"]))
    for u in units:
        assert all(tuple(c) in ok_copy for c in u["copies"]), u["copies"]
        assert u["tok"] <= theta, (u["tok"], theta, u["main"])
    starts = [a for a, _ in mains]
    for t in srec["tables"]:
        cap = t["caption"] if (t["caption"] and t["caption"]["adjacent"] and t["caption"]["end"] <= t["start"]) else None
        rs = cap["start"] if cap else t["start"]
        inside = [a for a in starts if rs < a < t["end"]]
        whole = any(a <= rs and t["end"] <= b for a, b in mains)
        assert whole or inside, ("표 경계", rs, t["end"])


# ---------- 정확한 Ward(구조판) ----------

def dp_struct(tokens, V, theta, lam, w, start_only, group=None):
    """min Σ [SSE + λ·w(시작 단위)], 단위 둘 이상인 청크 ≤ θ, start_only 단위는 청크 맨 앞에만. → [(i, j)].
    group(선택, 표 강제 분리 2026-11-10): 단위마다 표 번호(표 아님 = -1). 한 청크 안의 단위는 group이 모두 같아야 함
    (= 표 조각끼리만, 표가 아닌 글끼리만 한 청크; Unstructured "Table element is always isolated", Jimeno Yepes 외 2024)."""
    n = len(tokens)
    if n == 0:
        return []
    m = np.asarray(tokens, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    Mc = np.concatenate([[0.0], np.cumsum(m)])
    Sc = np.vstack([np.zeros((1, V.shape[1])), np.cumsum(m[:, None] * V, axis=0)])
    SS = np.einsum("ij,ij->i", Sc, Sc)
    pen = lam * np.asarray(w, dtype=np.float64)
    best = np.full(n + 1, np.inf); best[0] = 0.0
    arg = np.zeros(n + 1, dtype=np.int64)
    lo, last_so, run = 0, 0, 0
    for j in range(1, n + 1):
        if start_only[j - 1]:
            last_so = j - 1
        if group is not None and j >= 2 and group[j - 1] != group[j - 2]:
            run = j - 1                                     # 같은 group이 이어지는 구간의 시작
        while Mc[j] - Mc[lo] > theta and lo < j - 1:
            lo += 1
        lo_j = max(lo, last_so, run)
        i = np.arange(lo_j, j)
        mass = Mc[j] - Mc[i]
        sse = mass - (SS[j] + SS[i] - 2 * (Sc[i] @ Sc[j])) / mass
        cost = best[i] + sse + pen[i]
        k = int(np.argmin(cost))
        best[j], arg[j] = cost[k], i[k]
    out, j = [], n
    while j > 0:
        out.append((int(arg[j]), j)); j = int(arg[j])
    return out[::-1]


def chunks_of(text, units, ranges):
    out = []
    for i, j in ranges:
        u0 = units[i]
        ms, me = u0["main"][0], units[j - 1]["main"][1]
        copies = [list(c) for c in u0["copies"]]
        body = text[ms:me]
        out.append({"start": ms, "end": me, "copies": copies, "text": "\n".join([text[a:b] for a, b in u0["copies"]] + [body])})
    return out


def check_chunks(text, srec, units, ranges, chunks):
    """청크 검사: 복사 조각은 청크 맨 앞에만, 청크 글 = 복사본 + 본문 구간, 본문 구간이 원문을 빈틈없이 덮음. → 제목만 담은 단위가 청크 끝에 남은 수(θ 때문에 못 묶은 경우)."""
    heads = {h["start"]: h["end"] for h in srec["headings"]}
    lone = 0
    for (i, j) in ranges:
        assert all(not units[k]["copies"] for k in range(i + 1, j)), "복사 조각이 청크 중간"
        s0, e0 = units[j - 1]["main"]
        lone += j < len(units) and s0 in heads and e0 <= heads[s0] and not units[j - 1]["copies"]
    for c in chunks:
        assert c["text"] == "\n".join([text[a:b] for a, b in c["copies"]] + [text[c["start"]:c["end"]]])
    C.check(text, [(c["start"], c["end"]) for c in chunks], [text[c["start"]:c["end"]] for c in chunks], False, srec["doc_id"])
    return lone


# ---------- 실행 ----------

def cache_path(ds, theta):
    return OUT / "cache" / f"{ds}_t{theta}.pkl"


def prepare(ds, target, log, cap=CAP_FACTOR):
    from common.models import load_embedder, make_encode, make_token_counter
    count = make_token_counter()
    theta = int(round(cap * target))
    base = make_encode(load_embedder())
    docs = {}
    stats = {"docs": 0, "units": 0, "table_units": 0, "copy_units": 0, "glued_heads": 0, "head_units": 0}
    allu = []
    for d in sorted(ds.docs):
        text = ds.docs[d]
        sp = ROOT / "data/structure" / ds.name / f"{d}.json"
        srec = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {"doc_id": d, "clean_text_sha1": S.sha1(text), "headings": [], "tables": []}
        units = struct_units(text, srec, count, ds.lang, theta)
        check_units(text, srec, units, theta)
        docs[d] = (srec, units)
        allu += [u["text"] for u in units]
        stats["docs"] += 1; stats["units"] += len(units)
        stats["table_units"] += sum(bool(u.get("table")) for u in units)
        stats["copy_units"] += sum(bool(u["copies"]) for u in units)
        stats["glued_heads"] += sum(u["glued_head"] for u in units)
        stats["head_units"] += sum(u["head"] for u in units)
    log(f"{ds.name}: 구조 단위 {stats}")
    # 같은 데이터셋의 다른 θ 캐시에 같은 글의 임베딩이 있으면 그대로 씀(같은 모델·같은 글 → 같은 벡터), 없는 글만 새로 임베딩(2026-11-11)
    known = {}
    for cp in sorted((OUT / "cache").glob(f"{ds.name}_t*.pkl")):
        if cp == cache_path(ds.name, theta):
            continue
        with open(cp, "rb") as f:
            old = pickle.load(f)
        texts = [u["text"] for _, (_, us) in sorted(old["docs"].items()) for u in us]
        if len(texts) == len(old["V"]):
            known.update(zip(texts, old["V"]))
        del old
    todo = sorted({t for t in allu if t not in known})
    log(f"임베딩 재사용 {len(allu) - sum(t not in known for t in allu):,} / {len(allu):,}, 새로 {len(todo):,}")
    if todo:
        known.update(zip(todo, np.asarray(I.embed(todo, base, log=None)[0], dtype=np.float32)))
    V = np.asarray([known[t] for t in allu], dtype=np.float32)
    cache_path(ds.name, theta).parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path(ds.name, theta), "wb") as f:
        pickle.dump({"docs": docs, "V": V, "stats": stats, "theta": theta, "corpus_hash": C.corpus_hash(ds.docs)}, f)
    log(f"캐시 저장 {cache_path(ds.name, theta)}")


def table_groups(srec, units):
    """단위마다 속한 표 번호(캡션 포함 구간 [rs, 표 끝) 안에서 시작하는 표 단위), 아니면 -1. 제목+표로 붙은 단위는 표 쪽."""
    rngs = []
    for k, t in enumerate(srec["tables"]):
        cap = t["caption"] if (t["caption"] and t["caption"]["adjacent"] and t["caption"]["end"] <= t["start"]) else None
        rngs.append((cap["start"] if cap else t["start"], t["end"], k))
    out = []
    for u in units:
        g = -1
        if u.get("table"):
            a, b = u["main"]
            g = next((k for rs, re_, k in rngs if a < re_ and b > rs), -1)
        out.append(g)
    return out


def chunk_all(cache, alpha, lam, table_iso=False):
    out, k = {}, 0
    V = cache["V"]
    for d, (srec, units) in cache["docs"].items():
        n = len(units)
        Vd = V[k:k + n].astype(np.float64); k += n
        if n == 0:
            out[d] = ([], [])
            continue
        Vd /= np.linalg.norm(Vd, axis=1, keepdims=True)
        w = [(1 - alpha) if u["head"] else 1.0 for u in units]
        rg = dp_struct([u["tok"] for u in units], Vd, cache["theta"], lam, w, [bool(u["copies"]) for u in units],
                       table_groups(srec, units) if table_iso else None)
        out[d] = (rg, [u["tok"] for u in units])
    return out


def approx_mean(res):
    xs = [sum(tk[i:j]) for rg, tk in res.values() for i, j in rg]
    return st.mean(xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--target", type=int, default=512)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--table-iso", action="store_true", help="표(+캡션) 앞뒤를 반드시 자름(표 조각끼리만 한 청크)")
    ap.add_argument("--tol", type=float, default=0.005, help="평균 크기 허용 오차(비율)")
    ap.add_argument("--cap", type=float, default=CAP_FACTOR, help="θ = cap × 목표(기본 2.0)")
    a = ap.parse_args()
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)
    t0 = time.time()
    ds = load(a.dataset)
    theta = int(round(a.cap * a.target))
    if a.prepare:
        prepare(ds, a.target, log, a.cap)
        return
    with open(cache_path(ds.name, theta), "rb") as f:
        cache = pickle.load(f)
    assert cache["corpus_hash"] == C.corpus_hash(ds.docs)
    lo, hi, tries, best = -3.0, 5.0, [], None
    for _ in range(30):
        mid = (lo + hi) / 2
        m = approx_mean(chunk_all(cache, a.alpha, 10 ** mid, a.table_iso))
        tries.append((round(10 ** mid, 4), round(m, 1)))
        if best is None or abs(m - a.target) < abs(best[1] - a.target):
            best = (10 ** mid, m)
        if abs(m - a.target) <= a.tol * a.target or hi - lo < 1e-4:
            break
        lo, hi = (mid, hi) if m < a.target else (lo, mid)
    lam = float(f"{best[0]:.4g}")
    log(f"α {a.alpha}: λ {lam} (시도 {len(tries)})")
    res = chunk_all(cache, a.alpha, lam, a.table_iso)
    mono = sorted(tries)                                       # λ 순 평균이 줄어드는 곳(단조성 깨짐) 기록
    n_struct_mono = sum(1 for x, y in zip(mono, mono[1:]) if y[1] < x[1] - 1e-9)
    from common.models import make_token_counter
    count = make_token_counter()
    rows = []
    n_struct = {"chunks_head_start": 0, "chunks_with_copies": 0}
    for d in sorted(ds.docs):
        srec, units = cache["docs"][d]
        rg, _ = res[d]
        chs = chunks_of(ds.docs[d], units, rg)
        n_struct["lone_heading_end"] = n_struct.get("lone_heading_end", 0) + check_chunks(ds.docs[d], srec, units, rg, chs)
        toks = count([c["text"] for c in chs]) if chs else []
        for i, (c, t) in enumerate(zip(chs, toks)):
            row = {"chunk_id": f"{d}#{i}", "doc_id": d, "i": i, "start": c["start"], "end": c["end"], "n_tokens": int(t), "text": c["text"]}
            if c["copies"]:
                row["copies"] = c["copies"]
            rows.append(row)
        n_struct["chunks_head_start"] += sum(units[i]["head"] for i, _ in rg)
        n_struct["chunks_with_copies"] += sum(bool(c["copies"]) for c in chs)
    tag = "_ti" if a.table_iso else ""
    name = f"wardS_a{a.alpha}{tag}_t{theta}_l{lam}"
    out, meta, _ = C.paths(ds.name, name, OUT / "chunks")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    meta.write_text(json.dumps({"dataset": ds.name, "chunker": "ward_struct(tests)", "params": {"alpha": a.alpha, "theta": theta, "lam": lam, "table_iso": a.table_iso},
                                "corpus_hash": C.corpus_hash(ds.docs), "chunks_version": C.VERSION, "name": name, "summary": C.summary(rows),
                                "created": datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False, indent=1), encoding="utf-8")
    toks = [r["n_tokens"] for r in rows]
    q = np.percentile(toks, [10, 50, 90])
    log(f"{name}: 청크 {len(rows):,}, 평균 {st.mean(toks):.1f}, 10/50/90% {q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f}, θ 초과 {sum(t > theta for t in toks)}, {n_struct}")
    from common.models import load_embedder, make_encode
    base = make_encode(load_embedder())                       # 모델은 한 번만 올림
    encode = C.memo_encode(lambda texts: I.embed(texts, base, log=None)[0])
    rec = {"name": name, "corpus_hash": C.corpus_hash(ds.docs), "target": a.target, "chunker": f"wardS_a{a.alpha}{tag}"}
    res2 = X.run_config(ds, rec, encode, M.token_starts(ds), chunks_root=OUT / "chunks", index_root=OUT / "index", results_root=OUT / "results", log=log)
    rec_out = {"dataset": ds.name, "target": a.target, "cap": a.cap, "alpha": a.alpha, "table_iso": a.table_iso, "mono_breaks": n_struct_mono, "lam": lam, "theta": theta, "mean": round(st.mean(toks), 1), "p10": float(q[0]), "p50": float(q[1]),
               "p90": float(q[2]), "over_theta": sum(t > theta for t in toks), "tries": tries, **n_struct, "unit_stats": cache["stats"],
               **{f"{sp}_{k}": res2[sp][k] for sp in ("tune", "eval", "all") for k in M.KEYS}, "seconds": round(time.time() - t0)}
    with open(OUT / "summary.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
    log("끝 " + json.dumps({k: rec_out[k] for k in ("dataset", "alpha", "mean", "tune_ev_mrr10", "all_ev_mrr10")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
