"""검색: 저장된 청크(rag.chunks) → bge-m3 벡터 → FAISS 정확 검색 → 질문마다 상위 청크. (데이터셋 × 청커 설정)마다 벡터 하나.

  from rag import index as I
  I.build(ds, "recursive_c1000", encode)                      # 청크 벡터 → data/index/<데이터셋>/<설정>.npy + .meta.json(있으면 건너뜀)
  hits = I.search(ds, "recursive_c1000", encode, k=100)       # {qid: [(청크 줄 번호, 점수), …]} 점수 높은 순
  I.save_hits(ds, "lumber_t700", hits) / I.load_hits(...)  # results/retrieval/<데이터셋>/<설정>.hits.jsonl

모든 청커가 같은 검색기를 쓴다: bge-m3 dense(make_encode, 길이 1) + FAISS IndexFlatIP(근사 없음, 내적 = 코사인), 질문 지시문 없음(bge-m3 방식).
동점은 청크 줄 번호가 앞인 것이 먼저(FAISS가 k보다 넉넉히 가져온 뒤 (-점수, 번호)로 다시 정렬). 질문 벡터는 데이터셋마다 하나(_questions.npy).
벡터 행 번호 = 청크 파일 줄 번호. meta에 청크 파일 해시를 적어, 청크를 다시 만들어 내용이 바뀌면 옛 벡터를 읽지 않는다.
긴 청크: bge-m3 입력 상한(8,192토큰, 특수 토큰 포함)을 넘으면 모델이 뒤를 자른다 → 잘린 청크 수를 meta에 남긴다.
메모리 부족(OOM): 배치를 길이순(긴 것 먼저)으로 만들고, 터진 배치만 반으로 나눠 다시 한다(나머지 배치 크기는 그대로). 나눈 횟수를 meta에 남긴다.
검사: 벡터 수 = 청크 수, 모두 유한, 길이 1(±1e-3). 어긋나면 IndexError_로 멈춘다.
"""
import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from common.config import CHUNKS_DIR, EMBED_MAX_TOKENS, EMBED_MODEL, INDEX_DIR, RESULTS_DIR
from rag import chunks as C

BATCH = 32
TOP_K = 100
MARGIN = 32           # 동점 정렬용으로 FAISS에서 더 가져오는 수
VERSION = 1


class IndexError_(ValueError):
    """벡터·검색 검사 실패."""


def _sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def paths(ds_name, name, root=INDEX_DIR):
    base = Path(root) / ds_name
    return base / f"{name}.npy", base / f"{name}.meta.json"


def _is_oom(e):
    return isinstance(e, MemoryError) or "out of memory" in str(e).lower()


def _free_gpu():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def embed(texts, encode, batch=BATCH, log=None):
    """글 목록 → (벡터 float32 (n, d), OOM으로 배치를 나눈 횟수). 긴 글부터 배치를 만들고 결과는 원래 순서로 돌려놓는다."""
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    out, splits = [None] * len(texts), 0

    def run(ids):
        nonlocal splits
        oom = False
        try:
            vs = np.asarray(encode([texts[i] for i in ids]), dtype=np.float32)
        except Exception as e:                     # noqa: BLE001 - OOM만 처리하고 나머지는 다시 던진다
            if not _is_oom(e) or len(ids) == 1:
                raise
            oom = True
        if oom:
            # except 블록 밖에서 다시 시도한다: 예외(와 그 traceback이 붙잡은 GPU 텐서)가 살아 있으면 메모리가 풀리지 않아
            # 나눈 배치도 계속 OOM이 난다(2026-11-03 실측: 배치 256 → 23.5GB에서 멈춤)
            import gc
            gc.collect()
            _free_gpu()
            splits += 1
            if log:
                log(f"  메모리 부족: 배치 {len(ids)}개 → {len(ids) // 2} + {len(ids) - len(ids) // 2}로 나눠 다시")
            h = len(ids) // 2
            run(ids[:h]); run(ids[h:])
            return
        for i, v in zip(ids, vs):
            out[i] = v

    t0 = time.time()
    for k in range(0, len(order), batch):
        run(order[k:k + batch])
        if log and (k // batch) % 200 == 199:
            log(f"  {k + batch:,}/{len(texts):,} {time.time() - t0:.0f}s")
    if not texts:
        return np.zeros((0, 0), np.float32), 0
    return np.stack(out), splits


def _check_vectors(V, n, what):
    if V.ndim != 2 or V.shape[0] != n:
        raise IndexError_(f"{what}: 벡터 {V.shape} / 기대 {n}개")
    if not np.isfinite(V).all():
        raise IndexError_(f"{what}: NaN·무한대 벡터 {int((~np.isfinite(V)).any(axis=1).sum())}개")
    norms = np.linalg.norm(V, axis=1)
    bad = np.abs(norms - 1) > 1e-3
    if bad.any():
        raise IndexError_(f"{what}: 길이 1이 아닌 벡터 {int(bad.sum())}개(예: {norms[bad][:3]})")


def _save_npy(path, V):
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, V)
    os.replace(tmp, path)


def build(ds, name, encode, chunks_root=CHUNKS_DIR, root=INDEX_DIR, model=f"{EMBED_MODEL} fp16", fresh=False, log=print):
    """청크 벡터를 만들어 저장(같은 청크 파일의 벡터가 있으면 건너뜀). meta를 돌려준다."""
    rows = C.load_chunks(ds, name, root=chunks_root)             # 코퍼스 해시 확인 포함
    chunk_file = C.paths(ds.name, name, chunks_root)[0]
    header = {"dataset": ds.name, "name": name, "chunks_sha256": _sha_file(chunk_file), "n": len(rows), "model": model,
              "index_version": VERSION}
    vec, meta_path = paths(ds.name, name, root)
    if meta_path.exists() and vec.exists() and not fresh:
        m = json.loads(meta_path.read_text(encoding="utf-8"))
        if {k: m.get(k) for k in header} == header:
            log(f"[{ds.name}/{name}] 벡터 있음, 건너뜀")
            return m
        raise IndexError_(f"{meta_path}: 같은 이름인데 청크 파일·모델이 다름. 확인 후 fresh=True로 다시 만들 것")
    vec.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    V, splits = embed([r["text"] for r in rows], encode, log=log)
    _check_vectors(V, len(rows), f"{ds.name}/{name}")
    _save_npy(vec, V)
    m = {**header, "dim": int(V.shape[1]), "truncated": sum(r["n_tokens"] + 2 > EMBED_MAX_TOKENS for r in rows), "oom_splits": splits,
         "seconds": round(time.time() - t0, 1), "created": datetime.now().isoformat(timespec="seconds")}
    meta_path.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"[{ds.name}/{name}] 벡터 {len(rows):,}개, 잘린 청크 {m['truncated']}, 배치 나눔 {splits}, {m['seconds']}s")
    return m


def load_vectors(ds, name, chunks_root=CHUNKS_DIR, root=INDEX_DIR):
    """(청크 줄 목록, 벡터). 청크 파일이 벡터를 만들 때와 다르면 오류."""
    rows = C.load_chunks(ds, name, root=chunks_root)
    vec, meta_path = paths(ds.name, name, root)
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path} 없음(build 먼저)")
    m = json.loads(meta_path.read_text(encoding="utf-8"))
    if m["chunks_sha256"] != _sha_file(C.paths(ds.name, name, chunks_root)[0]):
        raise IndexError_(f"{ds.name}/{name}: 청크 파일이 벡터를 만들 때와 다름(다시 build)")
    V = np.load(vec)
    _check_vectors(V, len(rows), f"{ds.name}/{name}")
    return rows, V


def question_vectors(ds, encode, root=INDEX_DIR, log=print):
    """데이터셋의 사용 질문 전부(tune + eval) → ({qid: 행 번호}, 벡터). 질문 글이 같으면 저장본을 쓴다."""
    qs = sorted(ds.qs, key=lambda q: q.qid)
    h = hashlib.sha256("".join(f"{q.qid}\0{q.question}\0" for q in qs).encode("utf-8")).hexdigest()
    vec, meta_path = paths(ds.name, "_questions", root)
    pos = {q.qid: i for i, q in enumerate(qs)}
    if meta_path.exists() and vec.exists():
        m = json.loads(meta_path.read_text(encoding="utf-8"))
        if m.get("questions_sha256") == h:
            V = np.load(vec)
            _check_vectors(V, len(qs), f"{ds.name}/질문")
            return pos, V
    vec.parent.mkdir(parents=True, exist_ok=True)
    V, splits = embed([q.question for q in qs], encode)
    _check_vectors(V, len(qs), f"{ds.name}/질문")
    _save_npy(vec, V)
    meta_path.write_text(json.dumps({"dataset": ds.name, "questions_sha256": h, "n": len(qs), "oom_splits": splits,
                                     "created": datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"[{ds.name}] 질문 벡터 {len(qs):,}개")
    return pos, V


def top_k(V, Q, k=TOP_K):
    """정확 검색: 질문 벡터 Q (m, d) × 청크 벡터 V (n, d) → [[(줄 번호, 점수)] 점수 높은 순, 동점은 번호 앞]."""
    import faiss

    n = V.shape[0]
    if n == 0:
        return [[] for _ in range(len(Q))]
    index = faiss.IndexFlatIP(V.shape[1])
    index.add(np.ascontiguousarray(V, dtype=np.float32))
    kk = min(n, k + MARGIN)
    S, I = index.search(np.ascontiguousarray(Q, dtype=np.float32), kk)
    out = []
    for s, ids in zip(S, I):
        pairs = sorted(((int(i), float(x)) for i, x in zip(ids, s) if i >= 0), key=lambda p: (-p[1], p[0]))
        out.append(pairs[:k])
    return out


def search(ds, name, encode, k=TOP_K, split=None, chunks_root=CHUNKS_DIR, root=INDEX_DIR):
    """질문마다 상위 k개 청크 → {qid: [(청크 줄 번호, 점수)]}. 결과의 번호는 load_chunks 줄 번호."""
    rows, V = load_vectors(ds, name, chunks_root, root)
    pos, QV = question_vectors(ds, encode, root)
    qs = ds.questions(split)
    res = top_k(V, QV[[pos[q.qid] for q in qs]], k)
    hits = {q.qid: r for q, r in zip(qs, res)}
    if any(i >= len(rows) for r in res for i, _ in r):
        raise IndexError_(f"{ds.name}/{name}: 검색 결과 번호가 청크 수 밖")
    return hits


def hits_path(ds_name, name, root=RESULTS_DIR / "retrieval"):
    return Path(root) / ds_name / f"{name}.hits.jsonl"


def save_hits(ds, name, hits, rows, root=RESULTS_DIR / "retrieval"):
    """검색 결과 저장(질문 한 줄: qid, [chunk_id, 점수]…). chunk_id를 함께 적어 청크 파일 없이도 읽을 수 있게."""
    p = hits_path(ds.name, name, root)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        for qid, r in hits.items():
            fh.write(json.dumps({"qid": qid, "hits": [[rows[i]["chunk_id"], round(s, 6)] for i, s in r]}, ensure_ascii=False) + "\n")
    return p


def load_hits(ds_name, name, root=RESULTS_DIR / "retrieval"):
    return {x["qid"]: x["hits"] for x in map(json.loads, hits_path(ds_name, name, root).read_text(encoding="utf-8").splitlines())}
