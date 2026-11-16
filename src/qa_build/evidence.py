"""근거 문장 뽑기(공용, 2026-10-28): 넓은 근거(정답 쪽·절) 안에서 정답을 뒷받침하는 원문 문장을 Gemma로 고른다(HiChunk 방식).

쓰는 곳: scripts/build_evidence.py(allganize, 이후 vectara), 평가(rag/metrics.py)의 원문 위치 찾기(locate).
후보: 범위 안 문단 → 줄(chunking.sentences.lines) → 문장(preprocess.sentences.split). 표 문단은 줄 하나 = 후보 하나(구분선 제외),
  머리 행 = 구분선 바로 위 '|' 줄(없으면 첫 '|' 줄), 캡션 줄은 'caption'.
판정: 질문·정답(문장 번호)·후보(번호)를 주고 '정답 문장마다 근거가 된 후보 번호'를 JSON으로 받는다(HiChunk 부록 Listing A3 형식).
  샘플링(온도 0.7) 5회, 4회 이상 뽑힌 후보만 근거(환각 방지). 시드 1000부터 고정해 같은 입력이면 같은 결과.
  출력 해석에 실패한 회차는 다음 시드로 다시 뽑아 해석된 5회를 채운다(최대 10번, 생성 길이 600토큰).
표: 데이터 행을 골랐으면 같은 표의 머리 행을 규칙으로 넣고 [머리 행, 행]을 한 묶음(groups)으로. 평가의 MRR은 묶음이 한 청크에 통째로 있어야 정답.
위치: 모든 근거는 원문에서 공백만 무시하고 그대로 찾아져야 한다(locate). 찾지 못하면 근거로 쓰지 않는다.
시험 기록: experiments/qa_build/out/allganize_evidence_pilot.md(5문제 2회, 2026-10-28).
"""
import json
import re
from collections import Counter

from chunking.sentences import is_table, lines
from preprocess.sentences import split

RUNS, KEEP, TEMP, SEED, MAX_TRIES, MAX_NEW = 5, 4, 0.7, 1000, 10, 600
SEP = re.compile(r"[|\-\s:]+")
PROMPT = {"ko": """다음은 문서의 일부를 문장 단위로 번호를 붙인 것입니다. 질문과 정답이 주어집니다.
정답의 각 문장마다, 그 문장을 만드는 데 정보로 쓰인 문서 문장의 번호를 모두 고르세요.

규칙
- 정답 내용의 근거가 되는 문장만 고릅니다. 비슷한 주제지만 정답 내용이 없는 문장은 고르지 않습니다.
- 문서에 근거가 없는 정답 문장은 결과에 넣지 않습니다.
- 아래 JSON 형식으로만 답하세요. 설명은 쓰지 마세요.
{{"정답 문장 번호": [문서 문장 번호, ...], ...}}

[문서 문장]
{context}

[질문]
{question}

[정답 문장]
{answer}
""", "en": """Below is part of a document, split into numbered sentences. A question and its answer are given.
For each answer sentence, list the numbers of ALL document sentences whose information was used to write that answer sentence.

Rules
- Pick only sentences that support the answer content. Do not pick sentences on a similar topic that do not contain the answer content.
- Leave out answer sentences that have no support in the document.
- Reply only in the JSON format below, with no explanation.
{{"answer sentence number": [document sentence numbers, ...], ...}}

[Document sentences]
{context}

[Question]
{question}

[Answer sentences]
{answer}
"""}


def candidates(paras, lang="ko"):
    """[(문단 글, 문단 번호)] → 후보 [{text, table(표 문단 번호 또는 None), kind: sent/caption/header/row}]."""
    out = []
    for p, pi in paras:
        if is_table(p):
            ls = [ln.strip() for ln in p.split("\n") if ln.strip()]
            rows = [i for i, ln in enumerate(ls) if ln.startswith("|")]
            seps = [i for i in rows if SEP.fullmatch(ls[i])]
            head = next((i - 1 for i in seps if i - 1 in rows and i - 1 not in seps), rows[0] if rows else None)
            for i, ln in enumerate(ls):
                if i in seps:
                    continue
                out.append({"text": ln, "table": pi, "kind": "caption" if i not in rows else ("header" if i == head else "row")})
        else:
            for ln in lines(p):
                out += [{"text": s, "table": None, "kind": "sent"} for s in split(ln, lang)]
    return out


def page_paras(doc, page, width=1):
    """clean_text 문서에서 page ± width 쪽에 걸친 문단 [(글, 문단 번호)]."""
    want = set(range(page - width, page + width + 1))
    return [(p, i) for i, (p, m) in enumerate(zip(doc["text"].split("\n\n"), doc["paras"])) if set(m["pages"]) & want]


def block_paras(doc, block_ids):
    """clean_text 문서에서 주어진 Docling 블록이 들어 있는 문단 [(글, 문단 번호)] (docx QA 생성 구간)."""
    want = set(block_ids)
    return [(p, i) for i, (p, m) in enumerate(zip(doc["text"].split("\n\n"), doc["paras"])) if want & set(m["block_ids"])]


def around(doc, piece, width=2):
    """piece가 들어 있는 문단 ± width 문단 [(글, 문단 번호)] (구간 연결이 안 될 때 대신 쓰는 범위)."""
    P = doc["text"].split("\n\n")
    hit = next((i for i, p in enumerate(P) if locate(p, piece)), None)
    return [] if hit is None else [(P[i], i) for i in range(max(0, hit - width), min(len(P), hit + width + 1))]


def table_row_of(doc, piece):
    """piece가 표 문단 안에 있으면 (그 행 전체, 그 표의 머리 행 또는 None), 표 밖이면 None."""
    for p in doc["text"].split("\n\n"):
        if is_table(p) and locate(p, piece):
            c = candidates([(p, 0)])
            row = next((x["text"] for x in c if locate(x["text"], piece)), None)
            head = next((x["text"] for x in c if x["kind"] == "header"), None)
            if row is None:
                return None
            return row, (None if head is None or head == row else head)
    return None


def from_support(doc, support):
    """support 문장을 그대로 근거로(Gemma 없음). 표 안이면 support를 담은 행 전체 + 같은 표 머리 행을 한 묶음으로."""
    t = table_row_of(doc, support)
    ev = ([t[1]] if t and t[1] else []) + [t[0] if t else support]
    spans = [locate(doc["text"], x) for x in ev]
    return {"evidence": ev, "groups": [list(range(len(ev)))], "added_header": [0] if t and t[1] else [], "votes": [],
            "spans": [list(x) if x else None for x in spans], "not_located": sum(x is None for x in spans),
            "method": "support 그대로" + (" (표 행 전체 + 머리 행 규칙)" if t else "")}


def covers(text, spans, piece):
    """piece의 원문 위치가 spans 구간들로 모두 덮이나."""
    p = locate(text, piece)
    if p is None:
        return False
    need = {i for i in range(*p) if not text[i].isspace()}
    have = {i for s in spans if s for i in range(*s)}
    return need <= have


def with_headers(cand, picked):
    """고른 후보 번호(1부터) → (근거 번호, 묶음, 규칙으로 넣은 머리 행 번호)."""
    head_of = {c["table"]: i + 1 for i, c in enumerate(cand) if c["kind"] == "header"}
    ids, groups, added = list(picked), [], []
    for k in picked:
        c = cand[k - 1]
        h = head_of.get(c["table"]) if c["kind"] == "row" else None
        if h:
            if h not in ids:
                ids.append(h)
                added.append(h)
            groups.append([h, k])
        elif not (c["kind"] == "header" and any(cand[j - 1]["table"] == c["table"] and cand[j - 1]["kind"] == "row" for j in picked)):
            groups.append([k])
    return sorted(ids), groups, sorted(added)


def locate(text, piece):
    """공백을 뺀 글자열에서 piece 위치 → 원문 (시작, 끝) 또는 None."""
    idx = [i for i, ch in enumerate(text) if not ch.isspace()]
    q = "".join(piece.split())
    k = "".join(text[i] for i in idx).find(q) if q else -1
    return None if k < 0 else (idx[k], idx[k + len(q) - 1] + 1)


def para_ranges(text, para_ids):
    """clean_text 문단 번호들 → 원문 글자 구간 [(시작, 끝)] (문단은 '\n\n'으로 나뉜다)."""
    out, pos, want = [], 0, set(para_ids)
    for i, p in enumerate(text.split("\n\n")):
        if i in want:
            out.append((pos, pos + len(p)))
        pos += len(p) + 2
    return out


def locate_in(text, piece, ranges):
    """piece 위치를 후보 구간(ranges) 안에서 먼저 찾고, 없으면 문서 전체에서 찾는다. (위치, 구간 안에서 찾았나).
    같은 문장이 문서 앞부분(초록·목차 등)에도 있으면 문서 전체 검색은 엉뚱한 첫 위치를 잡는다(2026-10-28 dq-0147에서 발견)."""
    for a, b in ranges:
        p = locate(text[a:b], piece)
        if p:
            return (a + p[0], a + p[1]), True
    return locate(text, piece), False


# vectara: 공식 코퍼스 절(Mistral OCR 마크다운) → 우리 clean_text 범위(2026-10-28 비교 experiments/qa_build/vectara_align.py: NG12가 가장 정확,
# 실패하면 NG8; 99.8%에서 찾음). 낱말 = 영문자 2글자 이상, 공식 절의 $…$ 수식은 뺀다.
_WORD = re.compile(r"[a-z]{2,}")
_MATH = re.compile(r"\$\$.*?\$\$|\$[^$]*\$", re.S)
REF_TITLE = re.compile(r"^#+\s*(references|bibliography|reference list|literature cited|works cited)\b", re.I)


_IDX = {}          # 마지막 문서 하나의 (낱말 목록, n별 위치 표). 같은 문서의 질문이 이어지면 다시 만들지 않는다


def _doc_index(text, n):
    key = (hash(text), len(text))
    if _IDX.get("key") != key:
        _IDX.clear()
        _IDX["key"] = key
        _IDX["ct"] = [(m.group(0), m.start()) for m in _WORD.finditer(text.lower())]
    if n not in _IDX:
        pos, words = {}, [w for w, _ in _IDX["ct"]]
        for i in range(len(words) - n + 1):
            pos.setdefault(tuple(words[i:i + n]), []).append(i)
        _IDX[n] = pos
    return _IDX["ct"], _IDX[n]


def _ng_region(sec, ct, n, pos):
    L = len(sec)
    if L < n:
        return None
    hits = sorted(p for i in range(L - n + 1) for p in pos.get(tuple(sec[i:i + n]), ()))
    if len(hits) < 5:
        return None
    W, best, j = int(1.5 * L) + n, (0, 0, 0), 0
    for i in range(len(hits)):
        while hits[i] - hits[j] > W:
            j += 1
        if i - j + 1 > best[0]:
            best = (i - j + 1, j, i)
    return ct[hits[best[1]]][1], ct[hits[best[2]] + n - 1][1] + 1


def section_paras(doc, section_text, ns=(12, 8)):
    """공식 절 글 → 우리 clean_text에서 그 절에 해당하는 문단 [(글, 문단 번호)], 못 찾으면 []."""
    text = doc["text"]
    sec = _WORD.findall(_MATH.sub(" ", section_text.lower()))
    for n in ns:
        ct, pos = _doc_index(text, n)
        g = _ng_region(sec, ct, n, pos)
        if g:
            P, pos, out = text.split("\n\n"), 0, []
            for i, p in enumerate(P):
                if pos + len(p) > g[0] and pos < g[1]:
                    out.append((p, i))
                pos += len(p) + 2
            return out
    return []


def sample(llm, prompt, seed):
    import torch
    tok, model = llm
    torch.manual_seed(seed)
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=MAX_NEW, do_sample=True, temperature=TEMP, top_p=1.0)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def sample_many(llm, prompt, n, seed):
    """한 번에 n개 샘플(num_return_sequences). 메모리가 모자라면 n을 반씩 줄여 나눠 뽑는다. 반환: 글 n개."""
    import torch
    tok, model = llm
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True).to(model.device)
    out, k, step = [], 0, n
    while len(out) < n:
        m = min(step, n - len(out))
        torch.manual_seed(seed + k)
        try:
            with torch.no_grad():
                g = model.generate(**ids, max_new_tokens=MAX_NEW, do_sample=True, temperature=TEMP, top_p=1.0, num_return_sequences=m)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if step == 1:
                raise
            step = max(1, step // 2)
            continue
        out += [tok.decode(x[ids["input_ids"].shape[1]:], skip_special_tokens=True).strip() for x in g]
        k += 1
    return out


def parse(raw, n):
    """Gemma 출력 → 후보 번호 집합(1~n), 해석 못 하면 None."""
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    ids = set()
    for v in d.values():
        for x in (v if isinstance(v, list) else [v]):
            try:
                k = int(str(x).strip("[] "))
            except ValueError:
                continue
            if 1 <= k <= n:
                ids.add(k)
    return ids


def extract(llm, text, cand, question, answer, lang="ko", batch=False, ranges=()):
    """한 질문의 근거 → 기록 dict(근거 글, 묶음, 추가 머리 행, 투표, 원문 위치, 회차별 선택). 근거가 없으면 evidence = []."""
    ans = split(answer, lang)
    prompt = PROMPT[lang].format(context="\n".join(f"[{i + 1}] {c['text']}" for i, c in enumerate(cand)), question=question,
                                 answer="\n".join(f"<{i + 1}> {s}" for i, s in enumerate(ans)))
    votes, runs, failed = Counter(), [], 0
    if batch:                                  # 한 번에 5개 생성(2026-10-28 docx부터). 해석 실패분만큼 다음 시드로 더 뽑는다
        k = 0
        while len(runs) < RUNS and k < MAX_TRIES:
            for raw in sample_many(llm, prompt, RUNS - len(runs), SEED + 100 * k):
                ids = parse(raw, len(cand))
                if ids is None:
                    failed += 1
                    continue
                runs.append(sorted(ids))
                votes.update(ids)
            k += 1
    for k in range(MAX_TRIES if not batch else 0):                 # 해석 못 한 회차는 다음 시드로 다시 뽑아 해석된 회차 RUNS개를 채운다(2026-10-28: 300토큰에서 JSON이 잘린 2문제)
        if len(runs) == RUNS:
            break
        ids = parse(sample(llm, prompt, SEED + k), len(cand))
        if ids is None:
            failed += 1
            continue
        runs.append(sorted(ids))
        votes.update(ids)
    picked = [i for i in sorted(votes) if votes[i] >= KEEP]
    ev, groups, added = with_headers(cand, picked)
    spans = {i: locate_in(text, cand[i - 1]["text"], ranges)[0] for i in ev}
    lost = [i for i in ev if spans[i] is None]
    ev = [i for i in ev if spans[i] is not None]
    groups = [g for g in groups if all(j in ev for j in g)]
    return {"evidence": [cand[i - 1]["text"] for i in ev], "groups": [[ev.index(j) for j in g] for g in groups],
            "added_header": [ev.index(j) for j in added if j in ev], "votes": [votes.get(i, 0) for i in ev],
            "spans": [list(spans[i]) for i in ev], "cand_ids": ev, "not_located": len(lost), "runs": runs,
            "dropped_low_votes": {i: votes[i] for i in sorted(votes) if votes[i] < KEEP}, "n_candidates": len(cand), "prompt_chars": len(prompt), "parse_failed": failed, "batch": batch}
