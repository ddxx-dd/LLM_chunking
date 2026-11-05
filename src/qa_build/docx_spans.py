"""docx_corpus QA 근거 구간 샘플링(LLM 없음) - 옛 legacy src/qa_build/docx_candidates.py(2026-10-06, 질문 422개를 만든 규칙)를
지금 clean_text(v6) 위로 옮긴 것(2026-11-04 docx 확대). **규칙·상수·시드는 옛 코드와 같다.** 바뀐 것은 입력뿐이다:

  옛: render(processed doc) 조각(paragraph/heading/table)   →   지금: clean_text 문단(text.split("\\n\\n"), paras[k].kind)
  - 문단 종류: para·list → 본문, table → 표, heading → 제목, references·toc·caption → 쓸 수 없는 단위(옛 코드는 제목 경로로 걸렀고,
    v6에서는 참고문헌·목차가 문단 종류로 표시돼 있어 그것을 그대로 쓴다. 제목 경로 검사(_BAD_HEADING)도 meta_text_v2의 heading_path로 함께 한다).
  - 긴 문단(600토큰 초과)은 문장으로 쪼갠다(옛: sizectl.semantic_core.sentence_spans → 지금: preprocess.sentences.split, 프로젝트 확정 분할기).
  - 구간 = clean_text text의 리터럴 슬라이스 [start, end) + block_ids(문단의 meta 블록 id 합).

공정성(옛 계획서 7.3절): 구간은 청커·제목 구조와 무관하게 무작위 앵커에서 앞뒤로 늘린다. 시드 = (42, doc_id)라 문서마다 독립.
"""
import json
import random
import re

from common.config import CLEAN_DIR, META2_DIR
from preprocess.sentences import split as split_sents

SEED = 42
MIN_TOKENS = 150
MAX_TOKENS = 600
PER_DOC = 6                                # 옛 5 → 6(2026-11-04: 필터 통과율 약 83%라 문서당 약 5개를 남기려고)
BIG_TABLE_MAX_TOKENS = 1600
MAX_TABLE_TRIES = 20
TABLE_PER_DOC = 2
MAX_ATTEMPTS = 300
MIN_ALPHA_RATIO = 0.55
MAX_EMPTY_CELL_RATIO = 0.5
MAX_TOC_LINE_RATIO = 0.3
MIN_TOC_LINES = 4
UNUSABLE_KINDS = {"references", "toc", "caption"}

_BAD_HEADING = re.compile(r"\b(table of contents|contents|references|bibliography|index|list of (tables|figures)|acknowledg\w*)\b", re.I)
_BAD_ANCESTOR = re.compile(r"\b(references|bibliography)\b", re.I)
_DOT_LEADER = re.compile(r"(\.\s?){5,}")
_TOC_LINE = re.compile(r"\S\t+[\w\-]*\d[\w\-]*\s*$")
_ENUM_START = re.compile(r"^\(?([a-z]|[ivx]+|\d+)\)(\s|$)", re.I)
_OPEN_END = re.compile(r"([:;,—–]|\b(and|or))\s*$", re.I)
_TOC_TITLE = re.compile(r"^\s*(table of (contents|figures)|contents)\s*$", re.I | re.M)
_CELL_SPLIT = re.compile(r"\s*\|\s*")


def _kind(k):
    return "text" if k in ("para", "list") else k


def pieces(doc):
    """clean_text → [(start, end, kind, block_ids)] 문단 단위(옛 render 조각에 해당)."""
    out, pos = [], 0
    for p, meta in zip(doc["text"].split("\n\n"), doc["paras"]):
        out.append((pos, pos + len(p), _kind(meta["kind"]), list(meta["block_ids"])))
        pos += len(p) + 2
    assert pos - 2 == len(doc["text"]), "문단 수와 paras 길이가 맞지 않음"
    return out


def _sentence_spans(text, s, e, lang):
    out, pos = [], s
    for sent in split_sents(text[s:e], lang):
        i = text.find(sent, pos, e)
        if i < 0:                                   # 분할기가 글자를 바꾼 경우(없어야 함): 문단 통째
            return [(s, e)]
        out.append((i, i + len(sent)))
        pos = i + len(sent)
    return out or [(s, e)]


def _atoms(text, ps, count, max_tokens, lang):
    atoms = []
    for s, e, kind, bids in ps:
        n = count(text[s:e])
        if kind in UNUSABLE_KINDS:
            atoms.append(dict(start=s, end=e, kind=kind, block_ids=bids, tokens=n, usable=False))
        elif n <= max_tokens:
            atoms.append(dict(start=s, end=e, kind=kind, block_ids=bids, tokens=n, usable=True))
        elif kind == "table":
            atoms.append(dict(start=s, end=e, kind=kind, block_ids=bids, tokens=n, usable=False))
        else:
            for a, b in _sentence_spans(text, s, e, lang):
                atoms.append(dict(start=a, end=b, kind=kind, block_ids=bids, tokens=count(text[a:b]), usable=True))
    return atoms


def _table_ok(table_text):
    rows = [l for l in table_text.split("\n") if l.startswith("|")]
    if len(rows) < 3 or len({r.count("|") for r in rows}) > 1:
        return False
    cells = [c for c in _CELL_SPLIT.split(table_text) if c != ""]
    if not cells:
        return False
    empty = sum(1 for c in cells if not re.search(r"\w", c))
    return empty / len(cells) <= MAX_EMPTY_CELL_RATIO


def _passes_filters(text, pieces_in_span, heading_path):
    if heading_path and (_BAD_HEADING.search(heading_path[-1]) or any(_BAD_ANCESTOR.search(h) for h in heading_path)):
        return "heading"
    body = re.sub(r"\s+", "", text)
    if not body or sum(ch.isalpha() for ch in body) / len(body) < MIN_ALPHA_RATIO:
        return "alpha"
    if _DOT_LEADER.search(text):
        return "dotleader"
    lines = [l for l in text.splitlines() if l.strip()]
    toc = sum(bool(_TOC_LINE.search(l)) for l in lines)
    if _TOC_TITLE.search(text) or (toc >= MIN_TOC_LINES and toc / len(lines) >= MAX_TOC_LINE_RATIO):
        return "toc"
    for kind, t in pieces_in_span:
        if kind == "table" and not _table_ok(t):
            return "table_empty"
    return None


def _grow(atoms, anchor, target, count, text, rng, max_tokens, allowed=None):
    i = j = anchor
    total = atoms[anchor]["tokens"]
    while total < target:
        options = []
        if i > 0 and atoms[i - 1]["usable"] and (allowed is None or allowed(i - 1)):
            options.append("L")
        if j + 1 < len(atoms) and atoms[j + 1]["usable"] and (allowed is None or allowed(j + 1)):
            options.append("R")
        rng.shuffle(options)
        for side in options:
            k = i - 1 if side == "L" else j + 1
            span_tokens = count(text[atoms[k]["start"]:atoms[j]["end"]] if side == "L" else text[atoms[i]["start"]:atoms[k]["end"]])
            if span_tokens <= max_tokens:
                i, j, total = (k, j, span_tokens) if side == "L" else (i, k, span_tokens)
                break
        else:
            break
    return i, j


def _start_open(atoms, i, text):
    t = text[atoms[i]["start"]:atoms[i]["end"]].lstrip()
    if not t or atoms[i]["kind"] == "table":
        return False
    if t[0].islower():
        return True
    return bool(_ENUM_START.match(t)) and i > 0 and atoms[i - 1]["kind"] != "heading"


def _end_open(atoms, j, text):
    if atoms[j]["kind"] in ("table", "heading"):
        return False
    t = text[atoms[j]["start"]:atoms[j]["end"]].rstrip()
    if _OPEN_END.search(t):
        return True
    nxt = j + 1
    return nxt < len(atoms) and atoms[nxt]["kind"] not in ("table", "heading") and text[atoms[nxt]["start"]:atoms[nxt]["end"]].lstrip()[:1].islower()


def _complete(atoms, i, j, text, count, max_tokens, allowed=None):
    ok = lambda k: 0 <= k < len(atoms) and atoms[k]["usable"] and (allowed is None or allowed(k))
    while atoms[i]["kind"] != "heading" and _start_open(atoms, i, text):
        if not ok(i - 1):
            return None
        i -= 1
        if count(text[atoms[i]["start"]:atoms[j]["end"]]) > max_tokens:
            return None
    while _end_open(atoms, j, text):
        if not ok(j + 1):
            return None
        j += 1
        if count(text[atoms[i]["start"]:atoms[j]["end"]]) > max_tokens:
            return None
    return i, j


def _trim_headings(atoms, i, j):
    while i <= j and atoms[i]["kind"] == "heading":
        i += 1
    while j >= i and atoms[j]["kind"] == "heading":
        j -= 1
    return (i, j) if i <= j else None


def _bid_key(x):
    return int(x[1:]) if x[1:].isdigit() else x


def heading_paths(doc_id):
    m = json.loads((META2_DIR / "docx_corpus" / f"{doc_id}.json").read_text(encoding="utf-8"))
    return {b["id"]: list(b.get("heading_path") or []) for b in m["blocks"]}


def sample_doc(doc, count, hp, topic=None, doc_type=None, per_doc=PER_DOC, seed=SEED, min_tokens=MIN_TOKENS, max_tokens=MAX_TOKENS):
    """clean_text 문서 하나 → (후보 목록, 거절 사유). 같은 입력이면 결과가 항상 같다. hp = {block_id: heading_path}."""
    text, lang = doc["text"], doc.get("lang", "en")
    ps = pieces(doc)
    atoms = _atoms(text, ps, count, max_tokens, lang)
    usable = [k for k, a in enumerate(atoms) if a["usable"] and a["kind"] != "heading"]
    table_anchors = [k for k in usable if atoms[k]["kind"] == "table" and _table_ok(text[atoms[k]["start"]:atoms[k]["end"]])]
    rng = random.Random(f"{seed}:{doc['doc_id']}")
    out, rejected, taken = [], {}, []
    attempts = table_tries = 0
    is_free = lambda k: not any(atoms[k]["start"] < b and a < atoms[k]["end"] for a, b in taken)
    rej = lambda r: rejected.__setitem__(r, rejected.get(r, 0) + 1)
    while len(out) < per_doc and attempts < MAX_ATTEMPTS and usable:
        attempts += 1
        free_tables = [k for k in table_anchors if is_free(k)]
        want_table = bool(free_tables) and sum(c["anchor"] == "table" for c in out) < TABLE_PER_DOC and table_tries < MAX_TABLE_TRIES
        table_tries += want_table
        pool = free_tables if want_table else [k for k in usable if is_free(k)]
        if not pool:
            break
        anchor = rng.choice(pool)
        target = rng.randint(min_tokens, max_tokens)
        i, j = _grow(atoms, anchor, target, count, text, rng, max_tokens, allowed=is_free)
        done = _complete(atoms, i, j, text, count, max_tokens, allowed=is_free)
        if done is None:
            rej("cut"); continue
        trimmed = _trim_headings(atoms, *done)
        if trimmed is None:
            rej("heading_only"); continue
        i, j = trimmed
        if _start_open(atoms, i, text) or _end_open(atoms, j, text):
            rej("cut"); continue
        s, e = atoms[i]["start"], atoms[j]["end"]
        n = count(text[s:e])
        if n < min_tokens or n > max_tokens:
            rej("length"); continue
        if any(not (e <= a or s >= b) for a, b in taken):
            rej("overlap"); continue
        in_span = [p for p in ps if p[0] < e and s < p[1]]
        block_ids = sorted({b for p in in_span for b in p[3]}, key=_bid_key)
        heading_path = hp.get(block_ids[0], []) if block_ids else []
        reason = _passes_filters(text[s:e], [(p[2], text[max(s, p[0]):min(e, p[1])]) for p in in_span], heading_path)
        if reason:
            rej(reason); continue
        taken.append((s, e))
        out.append(dict(doc_id=doc["doc_id"], topic=topic, type=doc_type, start=s, end=e, block_ids=block_ids, n_tokens=n,
                        has_table=any(p[2] == "table" for p in in_span),
                        table_ratio=round(sum(min(e, p[1]) - max(s, p[0]) for p in in_span if p[2] == "table") / (e - s), 3),
                        anchor="table" if want_table else "random", heading_path=heading_path, text=text[s:e]))
    out.sort(key=lambda c: c["start"])
    for k, c in enumerate(out):
        c["cid"] = f"{doc['doc_id']}#{k}"
    return out, rejected


def big_tables(doc, count, hp, topic=None, doc_type=None, avoid=(), min_tokens=MAX_TOKENS + 1, max_tokens=BIG_TABLE_MAX_TOKENS):
    """600토큰을 넘어 후보가 못 된 표를 통째로(최대 1,600토큰) 근거 구간으로(옛 보강 표본 규칙)."""
    text = doc["text"]
    out = []
    for s, e, kind, bids in pieces(doc):
        if kind != "table":
            continue
        t = text[s:e]
        n = count(t)
        if not (min_tokens <= n <= max_tokens) or not _table_ok(t) or any(s < b and a < e for a, b in avoid):
            continue
        block_ids = sorted(bids, key=_bid_key)
        heading_path = hp.get(block_ids[0], []) if block_ids else []
        if _passes_filters(t, [(kind, t)], heading_path):
            continue
        out.append(dict(doc_id=doc["doc_id"], topic=topic, type=doc_type, start=s, end=e, block_ids=block_ids, n_tokens=n,
                        has_table=True, table_ratio=1.0, anchor="table", heading_path=heading_path, text=t))
    for k, c in enumerate(out):
        c["cid"] = f"{doc['doc_id']}#b{k}"
    return out


def sample_docs(doc_ids, count, meta, per_doc=PER_DOC):
    """doc_ids의 clean_text → ({cid: 후보}, {doc_id: 문제}, 거절 사유 합). meta = {doc_id: manifest 항목}."""
    cands, problems, total = {}, {}, {}
    for did in doc_ids:
        doc = json.loads((CLEAN_DIR / "docx_corpus" / f"{did}.json").read_text(encoding="utf-8"))
        hp = heading_paths(did)
        m = meta[did]
        got, rej = sample_doc(doc, count, hp, topic=m["topic"], doc_type=m["type"], per_doc=per_doc)
        got += big_tables(doc, count, hp, topic=m["topic"], doc_type=m["type"], avoid=[(c["start"], c["end"]) for c in got])
        for c in got:
            assert doc["text"][c["start"]:c["end"]] == c["text"]
            cands[c["cid"]] = c
        for k, v in rej.items():
            total[k] = total.get(k, 0) + v
        if len([c for c in got if "#b" not in c["cid"]]) < per_doc:
            problems[did] = f"후보 {len(got)}/{per_doc}개"
    return cands, problems, total
