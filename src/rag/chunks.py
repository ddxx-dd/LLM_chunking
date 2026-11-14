"""청킹 결과 저장: 데이터셋 × 청커 설정 하나 → 청크 글 + 원문 위치(start, end) + 토큰 수, 검사 후 data/chunks에 저장.

  from rag.datasets import load
  from rag import chunks as C
  ds = load("vectara")
  name = C.build(ds, "fixed", {"chunk_size": 1360}, count=count)                 # → data/chunks/vectara/fixed_c1360.jsonl + .meta.json
  name = C.build(ds, "semantic_ward", {"lam": 50}, encode=encode, count=count)
  rows = C.load_chunks(ds, name)                                                # [{chunk_id, doc_id, i, start, end, n_tokens, text}]

나누기는 src/chunking/의 청커 4종이 그대로 하고(바꾸지 않음), 여기서는 부르기 → 위치 붙이기 → 검사 → 저장 → 다시 읽기만 한다.
청크 글(text)은 청커가 낸 글 그대로다(semantic은 문장을 공백으로 이어 줄바꿈이 원문과 다를 수 있음). 위치는 원문 기준이고 평가는 위치로 한다.

위치 붙이기(align): 청커는 원문의 공백 아닌 글자를 바꾸지 않는다(2026-10-29 실제 문서 123편 확인: 문장 분리·fixed·recursive 0건).
  그래서 공백을 뺀 글자열에서 청크를 맞춘다. 겹침 0이면 청크는 바로 앞 청크가 끝난 자리에서만 시작할 수 있다(그 자리에서 안 맞으면 오류,
  다른 곳을 찾지 않으므로 같은 문장이 반복돼도 자리가 하나뿐). start = 청크 첫 글자, end = 마지막 글자 + 1(공백 아님, 파이썬 자르기).
  겹침이 있는 설정(LangChain 기본값 참고 줄)만 앞 청크 안에서 시작하는 가장 앞 자리를 찾는다(자리가 둘 이상이면 meta에 수를 남김).
검사(check, 위치 붙이기와 따로 원문에서 다시 확인, 하나라도 어긋나면 ChunkError로 멈춤)
  1 원문[start:end] = 청크 글(공백만 무시), start·end-1은 공백이 아닌 글자
  2 순서대로 이어짐: 겹침 0이면 앞 end ≤ 다음 start이고 사이는 공백뿐, 겹침이면 다음 start ≤ 앞 청크들의 끝
  3 문서의 공백 아닌 글자를 빠짐없이 덮음(첫 청크 앞·마지막 청크 뒤는 공백뿐), 빈 청크 없음
저장: <설정>.jsonl(청크 한 줄씩) + <설정>.meta.json(설정·코퍼스 해시·코드 버전·크기 요약). meta가 마지막에 써지므로 meta가 있으면 완성본.
  같은 설정·같은 코퍼스 해시의 완성본이 있으면 건너뛴다. 중간에 끊기면 <설정>.partial.jsonl의 끝난 문서부터 이어 한다
  (문서마다 청크 줄 뒤에 완료 표시 줄을 쓰고, 표시가 없는 문서는 다시 한다).
"""
import hashlib
import json
import os
import statistics as st
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from common.config import CHUNKS_DIR, EMBED_MAX_TOKENS, ROOT

# 청커별 설정값과 기본값(None = 꼭 줘야 함). 파일 이름에는 기본값과 다른 값만 붙인다(기본값은 meta에 모두 남김).
SPECS = {
    "fixed": {"chunk_size": None, "chunk_overlap": 0, "separator": "", "unit": "char"},     # unit token = bge-m3 토큰(2026-11-11 본 기준선)
    "recursive": {"chunk_size": None, "chunk_overlap": 0, "unit": "char"},
    "semantic": {"percentile": 95, "buffer_size": 1},
    "semantic_ward": {"theta": 700, "size": 0, "lam": 0, "protect": 1},   # lam > 0 = 정확한 Ward(2026-11-09 본 방식), size > 0 = 개수로 자르기, 둘 다 0 = θ 채우기
    "paragraph": {"theta": 700, "protect": 1, "raw": 0},   # raw 1 = 문단 하나 = 청크 하나(2026-11-11 본 기준선, LumberChunker의 Paragraph-Level 기준선)
    "lumberchunker": {"theta": 550, "protect": 1},
    "tree_ward": {"lam": None, "theta": 400},            # 2026-11-13 우리 방법(개선판 C: struct 뼈대 + 큰 절 안 Ward), λ = 데이터셋별 개발 질문 튜닝
    "struct": {"max_tokens": 400, "split": "pack"},       # split recursive = 절 안을 LangChain recursive로(2026-11-13)                       # 2026-11-11 구조 기반 기준선(제목 트리 절 단위 + max_tokens, chunking.section_struct; Docling 재현판 대신)       # protect 1 = 표·수식 보호(옛 규칙), 0 = 보호 없음(2026-11-07 본 실험)
}
SHORT = {"fixed": "fixed", "recursive": "recursive", "semantic": "semantic", "semantic_ward": "ward", "paragraph": "para", "lumberchunker": "lumberllm", "struct": "struct", "tree_ward": "tw"}
ABBR = {"chunk_size": "c", "chunk_overlap": "o", "separator": "s", "percentile": "p", "buffer_size": "b", "theta": "t", "alpha": "a", "protect": "pr", "size": "s", "lam": "l", "max_tokens": "m", "unit": "u", "raw": "r", "split": ""}
SEP_NAME = {"": "char", "\n\n": "para", "\n": "line", " ": "space"}
NEEDS_ENCODE = ("semantic", "semantic_ward", "tree_ward")
# LangChain 기본값 그대로(참고 줄): CharacterTextSplitter·RecursiveCharacterTextSplitter 4,000자 / 겹침 200, CharacterTextSplitter 구분자 '\n\n'
LANGCHAIN_DEFAULTS = {
    "fixed": {"chunk_size": 4000, "chunk_overlap": 200, "separator": "\n\n"},
    "recursive": {"chunk_size": 4000, "chunk_overlap": 200},
    "semantic": {"percentile": 95, "buffer_size": 1},
}
VERSION = 1          # 저장 형식·위치 규칙 판(바뀌면 옛 파일을 다시 쓰지 않게 meta에 남긴다)


class ChunkError(ValueError):
    """청크 위치·검사 실패. 어느 문서 몇 번째 청크인지와 앞뒤 글을 담는다."""


# ---------- 설정 ----------

def full_params(chunker, params):
    """설정값에 기본값을 채우고 모르는 값·빠진 값을 거른다."""
    if chunker not in SPECS:
        raise ValueError(f"모르는 청커 {chunker!r} (가능: {list(SPECS)})")
    unknown = set(params) - set(SPECS[chunker])
    if unknown:
        raise ValueError(f"{chunker}: 모르는 설정값 {sorted(unknown)}")
    p = {**SPECS[chunker], **params}
    missing = [k for k, v in p.items() if v is None]
    if missing:
        raise ValueError(f"{chunker}: 꼭 줘야 하는 설정값 {missing}")
    if chunker == "struct" and p["split"] not in ("pack", "recursive"):
        raise ValueError("struct: split은 pack 또는 recursive")
    if chunker in ("fixed", "recursive") and p["unit"] not in ("char", "token"):
        raise ValueError(f"{chunker}: unit은 char 또는 token")
    if chunker == "fixed" and p["separator"] not in SEP_NAME:
        raise ValueError(f"fixed: separator는 {list(SEP_NAME)} 중 하나")
    return p


def _val(v):
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v)


def config_name(chunker, params):
    """설정 → 파일 이름. 예: fixed_c1360, recursive_c4000_o200, semantic_p87.5, struct, fixed_c4000_o200_spara."""
    p = full_params(chunker, params)
    parts = [SHORT[chunker]]
    for k, v in p.items():
        if SPECS[chunker][k] is None or v != SPECS[chunker][k]:
            parts.append(ABBR[k] + (SEP_NAME[v] if k == "separator" else _val(v)))
    return "_".join(parts)


def overlapping(chunker, params):
    return full_params(chunker, params).get("chunk_overlap", 0) > 0


# ---------- 청커 부르기 ----------

def split_doc(text, chunker, params, lang, encode=None, count=None):
    """청커 6종을 같은 모양으로 부른다 → 청크 글 목록(청커가 낸 그대로)."""
    p = full_params(chunker, params)
    if chunker == "fixed":
        from chunking import fixed
        return fixed.chunk(text, p["chunk_size"], p["chunk_overlap"], p["separator"], p["unit"])
    if chunker == "recursive":
        from chunking import recursive
        return recursive.chunk(text, p["chunk_size"], p["chunk_overlap"], p["unit"])
    if chunker == "lumberchunker":                     # LLM 경계는 scripts/lumberchunker_run.py가 미리 저장(문서 글 해시 → 단위 범위)
        from chunking import lumberchunker
        if count is None:
            raise ValueError("lumberchunker: count(토큰 세기 함수)가 필요함")
        units, toks = lumberchunker.units_of(text, count, lang, p["theta"], bool(p["protect"]))
        ranges = lumberchunker_ranges(text, p["theta"], p["protect"])
        if [i for i, _ in ranges][1:] != [j for _, j in ranges][:-1] or (units and (ranges[0][0], ranges[-1][1]) != (0, len(units))):
            raise ChunkError(f"lumberchunker: 저장된 범위가 지금 단위와 맞지 않음(θ {p['theta']})")
        return lumberchunker.chunks_from_ranges(text, units, ranges)
    if chunker == "struct":
        from chunking import section_struct
        if count is None:
            raise ValueError("struct: count(토큰 세기 함수)가 필요함")
        return section_struct.chunk(text, count, p["max_tokens"], lang)
    if chunker == "paragraph":
        from chunking import paragraph
        if p["raw"]:
            return paragraph.chunk_raw(text)
        if count is None:
            raise ValueError("paragraph: count(토큰 세기 함수)가 필요함")
        return paragraph.chunk(text, count, lang, p["theta"], protect=bool(p["protect"]))
    if encode is None:
        raise ValueError(f"{chunker}: encode(임베딩 함수)가 필요함")
    if chunker == "semantic":
        from chunking import semantic
        return semantic.chunk(text, encode, lang, "percentile", p["percentile"], p["buffer_size"])
    if count is None:
        raise ValueError(f"{chunker}: count(토큰 세기 함수)가 필요함")
    from chunking import semantic_ward
    return semantic_ward.chunk(text, encode, count, lang, p["theta"], protect=bool(p["protect"]), size=p["size"] or None, lam=p["lam"] or None)


LUMBER_CACHE = CHUNKS_DIR / "_lumberchunker"     # t<θ>/<데이터셋>.json = {문서 글 sha1: [[i, j], ...]}
_lumber_mem = {}


def lumber_dir(theta, protect=1):
    return LUMBER_CACHE / (f"t{theta}" if protect else f"t{theta}_pr0")


def lumberchunker_ranges(text, theta, protect=1):
    """scripts/lumberchunker_run.py가 저장한 LLM 경계(단위 범위). 없으면 오류."""
    key = (theta, protect)
    if key not in _lumber_mem:
        d = lumber_dir(theta, protect)
        _lumber_mem[key] = {k: v for f in sorted(d.glob("*.json")) if not f.name.endswith(".stats.json")
                            for k, v in json.loads(f.read_text(encoding="utf-8")).items()} if d.exists() else {}
    h = hashlib.sha1(text.encode("utf-8")).hexdigest()
    if h not in _lumber_mem[key]:
        raise ChunkError(f"lumberchunker θ {theta} protect {protect}: 이 문서의 LLM 경계가 없음 → scripts/lumberchunker_run.py 먼저")
    return [tuple(r) for r in _lumber_mem[key][h]]


# ---------- 위치 ----------

def row_spans(r):
    """청크 줄 → 원문 구간 목록. 여러 구간 청크(2026-11-09, 구조 Ward의 표 조각): 'copies' = 앞에 붙인 캡션·머리 행 복사본의 원래 위치,
    청크 글 = 복사본 원문들 + 본문 구간 원문을 '\n'으로 이은 것. 복사본이 없으면 [(start, end)] 하나(다른 청커 전부)."""
    return [tuple(x) for x in r.get("copies", [])] + [(r["start"], r["end"])]


def _flat(t):
    return "".join(t.split())


def _nonspace(text):
    idx = [i for i, ch in enumerate(text) if not ch.isspace()]
    return "".join(text[i] for i in idx), idx


def _ctx(text, pos, w=40):
    return repr(text[max(0, pos - w):pos + w])


def align(text, pieces, overlap=False, doc_id=""):
    """청크 글 목록 → ([(start, end)], 자리가 둘 이상이던 청크 수). 겹침 0이면 바로 앞 청크 끝에서만 시작할 수 있다."""
    F, idx = _nonspace(text)
    spans, ambiguous = [], 0
    cur = 0                        # 겹침 0: 다음 청크가 시작해야 하는 자리(공백 뺀 글자 번호)
    ps = pe = None                 # 겹침: 앞 청크의 (시작, 끝) 공백 뺀 글자 번호
    for k, piece in enumerate(pieces):
        q = _flat(piece)
        if not q:
            raise ChunkError(f"{doc_id} 청크 {k}: 공백뿐인 청크")
        L = len(q)
        if not overlap or ps is None:
            if F[cur:cur + L] != q:
                at = idx[cur] if cur < len(idx) else len(text)
                raise ChunkError(f"{doc_id} 청크 {k}: 앞 청크가 끝난 자리에서 시작하지 않음(원문 글자가 바뀌었거나 순서·빠짐 문제)\n"
                                 f"  원문 {at}: {_ctx(text, at)}\n  청크: {piece[:80]!r}")
            p = cur
        else:
            p = F.find(q, ps + 1, pe + L)             # 앞 청크 안(ps, pe]에서 시작하는 가장 앞 자리
            if p < 0:
                raise ChunkError(f"{doc_id} 청크 {k}: 앞 청크 안에서 시작하는 자리가 없음(겹침 설정)\n  청크: {piece[:80]!r}")
            ambiguous += F.find(q, p + 1, pe + L) >= 0
        spans.append((idx[p], idx[p + L - 1] + 1))
        if overlap:
            ps, pe = p, max(p + L, pe or 0)
        cur = max(cur, p + L)
    if cur != len(F):
        at = idx[cur]
        raise ChunkError(f"{doc_id}: 청크가 문서 끝까지 덮지 않음(공백 뺀 글자 {len(F) - cur}개 빠짐)\n  원문 {at}: {_ctx(text, at)}")
    return spans, ambiguous


def check(text, spans, pieces, overlap=False, doc_id=""):
    """위치를 원문에서 다시 확인(align과 따로). 어긋나면 ChunkError."""
    if len(spans) != len(pieces):
        raise ChunkError(f"{doc_id}: 위치 {len(spans)}개 / 청크 {len(pieces)}개")
    if not spans:
        if text.strip():
            raise ChunkError(f"{doc_id}: 글이 있는데 청크가 없음")
        return
    reach = 0                      # 지금까지 청크가 덮은 원문 끝
    for k, ((s, e), piece) in enumerate(zip(spans, pieces)):
        if not (0 <= s < e <= len(text)):
            raise ChunkError(f"{doc_id} 청크 {k}: 위치 {(s, e)}가 문서 길이 {len(text)} 밖")
        if text[s].isspace() or text[e - 1].isspace():
            raise ChunkError(f"{doc_id} 청크 {k}: 위치 {(s, e)}의 처음·끝이 공백")
        if _flat(text[s:e]) != _flat(piece):
            raise ChunkError(f"{doc_id} 청크 {k}: 원문[{s}:{e}]이 청크 글과 다름\n  원문: {text[s:e][:80]!r}\n  청크: {piece[:80]!r}")
        if k == 0:
            if text[:s].strip():
                raise ChunkError(f"{doc_id}: 첫 청크 앞에 덮이지 않은 글 {_ctx(text, s)}")
        elif not overlap:
            if s < reach:
                raise ChunkError(f"{doc_id} 청크 {k}: 앞 청크와 겹침(겹침 0 설정) {(s, reach)}")
            if text[reach:s].strip():
                raise ChunkError(f"{doc_id} 청크 {k}: 앞 청크와 사이에 덮이지 않은 글 {text[reach:s][:80]!r}")
        else:
            if s <= spans[k - 1][0]:
                raise ChunkError(f"{doc_id} 청크 {k}: 시작이 앞 청크보다 앞(겹침 설정) {s} ≤ {spans[k - 1][0]}")
            if text[reach:s].strip():
                raise ChunkError(f"{doc_id} 청크 {k}: 앞 청크들과 사이에 덮이지 않은 글 {text[reach:s][:80]!r}")
        reach = max(reach, e)
    if text[reach:].strip():
        raise ChunkError(f"{doc_id}: 마지막 청크 뒤에 덮이지 않은 글 {_ctx(text, reach)}")


def chunk_doc(text, chunker, params, lang, encode=None, count=None, doc_id=""):
    """문서 하나 → (청크 줄 목록, 자리가 둘 이상이던 청크 수). 청킹 → 위치 → 검사 → 토큰 수."""
    if chunker in SPAN_CHUNKERS:                         # 청커가 원문 위치(+ 복사본)를 직접 냄: 본문 구간만 원문 검사, 복사본은 앞에 붙임
        return _span_rows(text, chunker, params, count, doc_id, lang, encode), 0
    ov = overlapping(chunker, params)
    pieces = split_doc(text, chunker, params, lang, encode, count)
    spans, amb = align(text, pieces, ov, doc_id)
    check(text, spans, pieces, ov, doc_id)
    toks = count(pieces) if pieces else []
    rows = [{"chunk_id": f"{doc_id}#{i}", "doc_id": doc_id, "i": i, "start": s, "end": e, "n_tokens": int(t), "text": c}
            for i, ((s, e), c, t) in enumerate(zip(spans, pieces, toks))]
    return rows, amb


SPAN_CHUNKERS = ("struct", "tree_ward")


def _span_rows(text, chunker, params, count, doc_id, lang="en", encode=None):
    from chunking import section_struct
    p = full_params(chunker, params)
    if count is None:
        raise ValueError(f"{chunker}: count(토큰 세기 함수)가 필요함")
    if chunker == "tree_ward":
        from chunking import tree_ward
        if encode is None:
            raise ValueError("tree_ward: encode(임베딩 함수)가 필요함")
        chs = tree_ward.chunk_spans(text, encode, count, p["lam"], p["theta"], lang=lang)
    else:
        chs = section_struct.chunk_spans(text, count, p["max_tokens"], lang=lang, split=p["split"])
    mains = [c["main"] for c in chs]
    check(text, mains, [text[a:b] for a, b in mains], False, doc_id)
    texts = [section_struct.chunk_text(text, c) for c in chs]
    toks = count(texts) if texts else []
    rows = []
    for i, (c, tx, t) in enumerate(zip(chs, texts, toks)):
        r = {"chunk_id": f"{doc_id}#{i}", "doc_id": doc_id, "i": i, "start": c["main"][0], "end": c["main"][1], "n_tokens": int(t), "text": tx}
        if c["copies"]:
            r["copies"] = [list(x) for x in c["copies"]]
        rows.append(r)
    return rows


# ---------- 저장 ----------

def corpus_hash(docs):
    h = hashlib.sha256()
    for d in sorted(docs):
        h.update(d.encode("utf-8") + b"\0" + docs[d].encode("utf-8") + b"\0")
    return h.hexdigest()


def _code_version():
    out = {"chunks_version": VERSION}
    try:
        out["git"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        out["git_dirty"] = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "src"], capture_output=True, text=True).stdout.strip())
    except OSError:
        pass
    from importlib.metadata import PackageNotFoundError, version
    for pkg in ("langchain-text-splitters", "langchain-experimental", "transformers", "sentence-transformers"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    return out


def paths(ds_name, name, root=CHUNKS_DIR):
    base = Path(root) / ds_name
    return base / f"{name}.jsonl", base / f"{name}.meta.json", base / f"{name}.partial.jsonl"


def summary(rows):
    t = sorted(r["n_tokens"] for r in rows)
    if not t:
        return {"chunks": 0}
    q = lambda f: t[min(len(t) - 1, int(f * len(t)))]
    return {"chunks": len(t), "tokens_mean": round(st.mean(t), 1), "median": st.median(t), "p10": q(0.1), "p90": q(0.9),
            "min": t[0], "max": t[-1], "over_embed_max": sum(x > EMBED_MAX_TOKENS for x in t)}


def _read_partial(path, header):
    """중간 파일 → {doc_id: 청크 줄 목록}(완료 표시가 있고 수가 맞는 문서만). 머리 기록이 다르면 오류(옛 설정의 중간 파일)."""
    done, cur = {}, {}
    with open(path, encoding="utf-8") as fh:
        first = fh.readline()
        try:
            h = json.loads(first).get("_header")
        except json.JSONDecodeError:
            h = None
        if h != header:
            raise ChunkError(f"{path}: 중간 파일의 설정·코퍼스가 지금과 다름. 확인 후 지우고 다시 실행(fresh=True)")
        for line in fh:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:          # 끊긴 마지막 줄
                break
            if "_done" in r:
                rows = cur.pop(r["_done"], [])
                if len(rows) == r["n"]:
                    done[r["_done"]] = rows
                cur = {}
            else:
                cur.setdefault(r["doc_id"], []).append(r)
    return done


def build(ds, chunker, params, encode=None, count=None, root=CHUNKS_DIR, fresh=False, log_every=50):
    """데이터셋 하나 × 설정 하나 → 저장하고 설정 이름을 돌려준다. 같은 설정·코퍼스의 완성본이 있으면 건너뛴다."""
    p = full_params(chunker, params)
    name = config_name(chunker, p)
    out, meta_path, part = paths(ds.name, name, root)
    if count is None:
        from common.models import make_token_counter
        count = make_token_counter()
    if chunker in NEEDS_ENCODE and encode is None:
        from chunking.embeddings import default_encode
        encode = default_encode()
    chash = corpus_hash(ds.docs)
    header = {"dataset": ds.name, "chunker": chunker, "params": p, "corpus_hash": chash, "chunks_version": VERSION}
    if meta_path.exists() and out.exists() and not fresh:
        m = json.loads(meta_path.read_text(encoding="utf-8"))
        if {k: m.get(k) for k in header} == header:
            print(f"[{ds.name}/{name}] 완성본 있음, 건너뜀", flush=True)
            return name
        raise ChunkError(f"{meta_path}: 같은 이름인데 설정·코퍼스가 다름. 확인 후 fresh=True로 다시 만들 것")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {} if fresh or not part.exists() else _read_partial(part, header)
    with open(part, "w", encoding="utf-8") as fh:                     # 끝난 문서만 남겨 다시 쓴 뒤 이어 쓴다
        fh.write(json.dumps({"_header": header}, ensure_ascii=False) + "\n")
        for d in sorted(done):
            for r in done[d]:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.write(json.dumps({"_done": d, "n": len(done[d])}) + "\n")
    t0, amb, todo = time.time(), 0, [d for d in sorted(ds.docs) if d not in done]
    if done:
        print(f"[{ds.name}/{name}] 중간 파일에서 {len(done)}편 이어 함", flush=True)
    with open(part, "a", encoding="utf-8") as fh:
        for k, d in enumerate(todo):
            rows, a = chunk_doc(ds.docs[d], chunker, p, ds.lang, encode, count, d)
            amb += a
            fh.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows) + json.dumps({"_done": d, "n": len(rows)}) + "\n")
            fh.flush()
            if log_every and (k + 1) % log_every == 0:
                print(f"[{ds.name}/{name}] {k + 1}/{len(todo)}편 {time.time() - t0:.0f}s", flush=True)
    rows = []
    for d, rs in sorted(_read_partial(part, header).items()):
        rows.extend(rs)
    got = {r["doc_id"] for r in rows}
    extra = sorted(got - set(ds.docs))
    if extra:
        raise ChunkError(f"{ds.name}/{name}: 코퍼스에 없는 문서의 청크 {extra[:5]}")
    missing = [d for d, t in ds.docs.items() if t.strip() and d not in got]
    if missing:
        raise ChunkError(f"{ds.name}/{name}: 청크가 없는 문서 {missing[:5]}")
    tmp = out.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, out)
    meta = {**header, "name": name, "lang": ds.lang, "docs": len(ds.docs), "summary": summary(rows), "ambiguous_overlap": amb,
            "code": _code_version(), "seconds_this_run": round(time.time() - t0, 1), "created": datetime.now().isoformat(timespec="seconds")}
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    part.unlink()
    print(f"[{ds.name}/{name}] 청크 {len(rows):,}, 평균 {meta['summary'].get('tokens_mean')}토큰, {meta['seconds_this_run']}s", flush=True)
    return name


def load_chunks(ds, name, root=CHUNKS_DIR):
    """저장된 청크 읽기. 지금 코퍼스와 해시가 다르거나 수가 맞지 않으면 오류(옛 청크를 잘못 쓰지 않게)."""
    out, meta_path, _ = paths(ds.name, name, root)
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path} 없음(완성되지 않았거나 만들지 않음)")
    m = json.loads(meta_path.read_text(encoding="utf-8"))
    if m["corpus_hash"] != corpus_hash(ds.docs):
        raise ChunkError(f"{ds.name}/{name}: 청크를 만든 코퍼스가 지금 코퍼스와 다름(다시 만들 것)")
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    if len(rows) != m["summary"]["chunks"]:
        raise ChunkError(f"{out}: 청크 {len(rows)}줄 / meta {m['summary']['chunks']}")
    return rows


def meta(ds_name, name, root=CHUNKS_DIR):
    return json.loads(paths(ds_name, name, root)[1].read_text(encoding="utf-8"))


# ---------- 임베딩 메모(같은 실행 안, 선택) ----------

def memo_encode(encode):
    """같은 글은 한 번만 임베딩(lumber θ 후보 여러 개를 같은 실행에서 돌릴 때). float32 그대로 보관해 값이 바뀌지 않는다.
    주의: 처음 계산할 때의 배치 구성이 달라질 수 있어 fp16 계산에서 아주 작은 차이가 날 수 있다(위치 규칙과는 무관)."""
    store = {}

    def enc(texts):
        texts = list(texts)
        if not texts:
            return encode([])
        new = list(dict.fromkeys(t for t in texts if t not in store))
        if new:
            for t, v in zip(new, np.asarray(encode(new), dtype=np.float32)):
                store[t] = v
        return np.stack([store[t] for t in texts])
    enc.store = store
    return enc
