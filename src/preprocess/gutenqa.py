"""GutenQA(LumberChunker, Duarte et al. 2024) 원본 → clean_text(책 하나 = 긴 텍스트 하나)·QA, 근거 판정 함수.

원본(data/raw/gutenqa, 받은 기록 data/manifests/gutenqa.json): 문단 parquet(Book ID, Chunk ID 순서, Chapter, Chunk = 문단 글)와
질문 parquet(Book ID, Question, Answer, Chunk Must Contain = 원문 근거 문자열, Chunk ID = 논문 Lumber 청크 번호).
문단은 데이터셋 저자가 이미 나눴으므로 다시 나누지 않는다(2026-10-27 사용자 결정).
책 텍스트
  - 문단을 Chunk ID 순서로 '\\n\\n'으로 잇는다. 장(Chapter) 값이 앞 문단과 달라지는 첫 문단 앞에 '장 제목\\n'을 붙인다(ⓑ, clean_text 제목 형식)
  - 공백만 정리: 문단 안 빈 줄(94개) → 줄바꿈 하나, 문단 앞뒤 공백(60개) 지움. 그래야 '\\n\\n' 문단 = 원본 문단 1:1 (paras와 대응)
근거 판정(has_evidence): 소문자 + 공백 정리 후 근거 문자열이 글자 그대로 포함되면 참. 논문 평가 코드(gold.lower() in chunk.lower())에
  공백 정리만 더했다(문단을 '\\n\\n'으로 이어 생긴 차이와 NBSP 때문에 판정이 갈리지 않게). 문장부호·따옴표 차이는 무시하지 않는다.
QA: 원본 질문 3,000개를 data/qa/gutenqa.jsonl 형식으로 옮긴다(글은 그대로). 판정 불가 근거·책 안에 여러 번 나오는 근거는 excluded에 이유,
  사용 질문의 근거는 다른 데이터셋과 같은 형식 {kind: sentences, text: [근거], spans: [[시작, 끝]], groups: [[0]]},
  분할은 책 단위 random.Random(0)으로 20권 tune / 80권 eval.
"""
import json
import random
import re

from common.config import CLEAN_DIR, QA_DIR, RAW_DIR, TEXT_DATASETS

NAME = "gutenqa"
CFG = TEXT_DATASETS[NAME]
RAW = RAW_DIR / CFG["raw"]
BLANK = re.compile(r"\n[^\S\n]*\n\s*")
N_TUNE = 20
EXCLUDE_NO_MATCH = "근거 문자열이 원문과 글자가 다름(논문 규칙: 소문자·공백 정리 후 그대로 포함되어야 함)"
EXCLUDE_MANY = "근거 문자열이 책 안에 여러 번 나와 위치를 정할 수 없음({n}번, 2026-10-29)"


def doc_id(book_id):
    return f"guten{int(book_id):02d}"


def norm(t):
    return " ".join(t.lower().split())


def has_evidence(text, evidence):
    """근거 문자열이 글 안에 그대로 있나(소문자·공백만 정리). 같은 책을 여러 번 보면 norm(text)를 미리 만들어 in으로 쓴다."""
    return norm(evidence) in norm(text)


def locate_ci(text, piece):
    """대소문자·공백을 무시하고 piece의 원문 위치 (시작, 끝), 없으면 None(근거 위치 spans용)."""
    idx = [i for i, ch in enumerate(text) if not ch.isspace()]
    flat = "".join(text[i] for i in idx).lower()
    q = "".join(piece.split()).lower()
    k = flat.find(q) if q else -1
    return None if k < 0 else (idx[k], idx[k + len(q) - 1] + 1)


def tidy(t):
    """공백만 정리: 문단(또는 장 제목) 안 빈 줄 → 줄바꿈 하나, 앞뒤 공백 제거. (정리한 글, 바뀌었나)"""
    s = BLANK.sub("\n", t).strip()
    return s, s != t


def _read(name):
    import pandas as pd
    return pd.read_parquet(RAW / CFG[name])


def book_text(rows):
    """한 책의 문단 행(Chunk ID 순서) → (텍스트, paras, 기록)."""
    parts, paras, log, prev = [], [], {"문단 공백 정리": 0, "장 제목 공백 정리": 0, "장 제목 줄": 0}, None
    for r in rows:
        body, changed = tidy(str(r["Chunk"]))
        log["문단 공백 정리"] += changed
        ch, ch_changed = tidy(str(r["Chapter"] or ""))
        head = bool(ch) and ch != prev
        if head:
            log["장 제목 줄"] += 1
            log["장 제목 공백 정리"] += ch_changed
            body = ch + "\n" + body
        prev = ch or prev
        parts.append(body)
        paras.append({"kind": "para", "chapter": ch, "chunk_id": int(r["Chunk ID"]), "heading": head})
    return "\n\n".join(parts), paras, log


def documents():
    """책 100권 → clean_text 형식 dict 목록(n_tokens 제외)."""
    P = _read("paragraphs")
    out = []
    for b, g in P.groupby("Book ID", sort=True):
        rows = g.sort_values("Chunk ID").to_dict("records")
        text, paras, log = book_text(rows)
        out.append({"doc_id": doc_id(b), "dataset": NAME, "lang": CFG["lang"], "title": str(rows[0]["Book Name"]).replace("_", " "),
                    "fmt": CFG["fmt"], "source": f"raw/{CFG['raw']}/{CFG['paragraphs']} (Book ID {int(b)})", "n_pages": None,
                    "n_paras": len(paras), "text": text, "paras": paras, "log": log})
    return out


def split_of(book_ids, n_tune=N_TUNE, seed=0):
    tune = set(random.Random(seed).sample(sorted(book_ids), n_tune))
    return {b: ("tune" if b in tune else "eval") for b in book_ids}


def qa_records(docs):
    """원본 질문 → data/qa 형식 기록 목록(질문·정답·근거 글은 그대로)."""
    Q = _read("questions")
    ntext = {d["doc_id"]: norm(d["text"]) for d in docs}
    split = split_of(sorted({int(b) for b in Q["Book ID"]}))
    text = {d["doc_id"]: d["text"] for d in docs}
    out = []
    for i, q in enumerate(Q.to_dict("records")):
        d = doc_id(q["Book ID"])
        ev = str(q["Chunk Must Contain"])
        n = ntext[d].count(norm(ev))
        evidence, excluded = {"kind": "string", "text": ev}, False
        if n == 0:
            excluded = EXCLUDE_NO_MATCH
        elif n > 1:
            excluded = EXCLUDE_MANY.format(n=n)
        else:                                   # 다른 데이터셋과 같은 형식(근거 하나짜리 목록 + 원문 위치), 2026-10-29
            sp = locate_ci(text[d], ev)
            evidence = {"kind": "sentences", "text": [ev], "spans": [list(sp)], "groups": [[0]], "added_header": [], "votes": [],
                        "method": "GutenQA Chunk Must Contain 그대로(소문자·공백 무시로 위치)"}
        out.append({"qid": f"{NAME}-{i:04d}", "dataset": NAME, "question": str(q["Question"]), "answer": str(q["Answer"]),
                    "doc_id": d, "qtype": "extractive", "source": "text", "evidence": evidence,
                    "paper_chunk_id": int(q["Chunk ID"]), "gold_page": None, "excluded": excluded, "split": split[int(q["Book ID"])]})
    return out


def write_clean_text(docs, count_tokens):
    folder = CLEAN_DIR / NAME
    folder.mkdir(parents=True, exist_ok=True)
    for d in docs:
        rec = dict(d)
        rec["n_tokens"] = count_tokens([d["text"]])[0]
        keys = ["doc_id", "dataset", "lang", "title", "fmt", "source", "n_pages", "n_paras", "n_tokens", "text", "paras", "log"]
        (folder / f"{d['doc_id']}.json").write_text(json.dumps({k: rec[k] for k in keys}, ensure_ascii=False), encoding="utf-8")
    return folder


def write_qa(records):
    path = QA_DIR / f"{NAME}.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path
