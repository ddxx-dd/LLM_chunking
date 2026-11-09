"""docling_struct: 구조 기반 기준선 청커 = Docling HybridChunker 규칙을 같은 clean_text + 같은 구조 파일(data/structure) 위에서 재현(2026-11-09).

Docling(docling-core HybridChunker, 설치된 소스 확인)과 같은 세 단계
  ① 요소 하나 = 청크 하나(HierarchicalChunker): 요소 = clean_text 빈 줄 문단, 구조 파일의 표(+앞에 붙은 캡션)는 한 요소.
     제목 경로 = 구조 파일 제목 위치·수준(같은 수준 이상을 갈아 끼우는 스택).
  ② 큰 요소 나누기: 토큰 > max_tokens인 요소만. 글은 semchunk(Docling과 같은 라이브러리, chunk_size = max_tokens),
     표는 줄 단위로 담되 머리 행을 조각마다 반복하고 캡션(앞글)은 첫 조각에만(Docling LineBasedTokenChunker).
  ③ 같은 제목 경로 합치기(merge_peers): 이웃 청크의 제목 경로가 같고 합친 토큰 ≤ max_tokens인 동안 앞에서부터 합침.
Docling과 다른 점(채점·공정성): 제목 줄은 메타데이터로만 두지 않고 바로 아래 요소 앞에 둠(원문을 빠짐없이 덮어야 함),
  크기는 청크 글 토큰(Docling은 제목 경로를 붙인 글), 머리 행 복사 조각은 앞 청크와 합치지 않음(청크 = 복사본 + 원문 한 구간).
  실측 대조(문서 25편 × 3 데이터셋, max_tokens 600): 청크 평균 토큰 Docling 441/334/259 대 재현 434/351/308, 청크 수 비 0.89~0.95
  (Docling 원본 글이 정리 전이라 4~11% 더 김).
구조 파일은 clean_text sha1로 찾는다(preprocess.structure.for_text). 없으면 구조 없음(문단만).
"""
import re

import semchunk

from preprocess import structure as S

PARA = re.compile(r"\n[ \t]*\n")
_SEM = {}


def paragraphs(text, s, e):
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
    """① 요소 목록 [{main, kind, table?, path}] (원문 순서, 제목만 담은 문단은 다음 요소 앞에 붙임)."""
    raw, pos = [], 0
    for t in srec["tables"]:
        cap = t["caption"] if (t["caption"] and t["caption"]["adjacent"] and t["caption"]["end"] <= t["start"]) else None
        rs = cap["start"] if cap else t["start"]
        raw += [{"main": p, "kind": "text"} for p in paragraphs(text, pos, rs)]
        raw.append({"main": (rs, t["end"]), "kind": "table", "table": t})
        pos = t["end"]
    raw += [{"main": p, "kind": "text"} for p in paragraphs(text, pos, len(text))]
    heads = {h["start"]: h for h in srec["headings"]}
    stack, out, pending = {}, [], None
    for it in raw:
        s0, e0 = it["main"]
        hs = sorted((h for a, h in heads.items() if s0 <= a < e0 and (a == s0 or text[a - 1] == "\n")), key=lambda h: h["start"])
        for h in hs:
            lv = h["level"] if h["level"] is not None else 1
            for k in [k for k in stack if k >= lv]:
                stack.pop(k)
            stack[lv] = text[h["start"]:h["end"]]
        if it["kind"] == "text" and len(hs) == 1 and hs[0]["start"] == s0 and e0 <= hs[0]["end"]:
            pending = s0 if pending is None else pending
            continue
        if pending is not None:
            it = {**it, "main": (pending, e0)}
            pending = None
        it["path"] = tuple(stack[k] for k in sorted(stack))
        out.append(it)
    if pending is not None:                                  # 문서 끝 제목: 혼자 한 요소(앞 요소가 큰 표면 행 조각에 안 들어가 빠지던 문제, 2026-11-09 docx 실측)
        out.append({"main": (pending, len(text.rstrip())), "kind": "text", "path": tuple(stack[k] for k in sorted(stack))})
    return out


def _trim(text, a, b):
    while a < b and text[a].isspace():
        a += 1
    while b > a and text[b - 1].isspace():
        b -= 1
    return a, b


def _sem_split(text, s, e, path, sem):
    _, offs = sem(text[s:e], offsets=True)
    out = []
    for a, b in offs:
        a, b = _trim(text, s + a, s + b)
        if a < b:
            out.append({"main": (a, b), "copies": [], "path": path})
    return out


def split_item(text, it, max_tokens, count, sem):
    """② 큰 요소 나누기 → [{main, copies, path, tok}]."""
    s0, e0 = it["main"]
    tok = count([text[s0:e0]])[0]
    if tok <= max_tokens:
        return [{"main": (s0, e0), "copies": [], "path": it["path"], "tok": int(tok)}]
    out = []
    if it["kind"] == "table":
        t = it["table"]
        head = tuple(t["header"])
        fixed_end = max([head[1]] + [x[1] for x in t["sep"]])
        rows = [tuple(r) for r in t["rows"] if r[0] >= fixed_end]
        i, first = 0, True
        while i < len(rows):
            copies = [] if first else [head]
            start = s0 if first else rows[i][0]
            j = i
            while j < len(rows) and count(["\n".join([text[a:b] for a, b in copies] + [text[start:rows[j][1]]])])[0] <= max_tokens:
                j += 1
            if j == i and copies:                            # 머리 행 + 행 하나도 넘침 → 머리 행 없이
                copies = []
                while j < len(rows) and count([text[start:rows[j][1]]])[0] <= max_tokens:
                    j += 1
            if j == i:                                       # 행 하나(첫 조각이면 앞 머리 부분 포함)가 혼자 넘침 → semchunk
                out += _sem_split(text, start, rows[i][1], it["path"], sem)
                i, first = i + 1, False
                continue
            out.append({"main": (start, rows[j - 1][1]), "copies": copies, "path": it["path"]})
            i, first = j, False
        if not rows:
            out = _sem_split(text, s0, e0, it["path"], sem)
    else:
        out = _sem_split(text, s0, e0, it["path"], sem)
    toks = count(["\n".join([text[a:b] for a, b in c["copies"]] + [text[c["main"][0]:c["main"][1]]]) for c in out]) if out else []
    for c, t_ in zip(out, toks):
        c["tok"] = int(t_)
    return out


def merge_peers(chs, max_tokens):
    """③ 같은 제목 경로 이웃 합치기(앞에서부터, 토큰 합 ≤ max_tokens; 머리 행 복사 조각은 앞 청크와 합치지 않음)."""
    out = []
    for c in chs:
        if out and not c["copies"] and out[-1]["path"] == c["path"] and out[-1]["tok"] + c["tok"] <= max_tokens:
            p = out[-1]
            out[-1] = {"main": (p["main"][0], c["main"][1]), "copies": p["copies"], "path": p["path"], "tok": p["tok"] + c["tok"]}
        else:
            out.append(dict(c))
    return out


def _sem(count, max_tokens):
    key = (id(count), max_tokens)
    if key not in _SEM:
        if len(_SEM) > 8:
            _SEM.clear()
        _SEM[key] = semchunk.chunkerify(lambda t: count([t])[0], chunk_size=max_tokens)
    return _SEM[key]


def chunk_spans(text, count_tokens, max_tokens, srec=None):
    """텍스트 → 청크 [{main: (s, e), copies: [(s, e)…]}] (원문 위치, 복사본 = 머리 행)."""
    if not text.strip():
        return []
    if srec is None:
        srec = S.for_text(text)
    sem = _sem(count_tokens, max_tokens)
    chs = [c for it in items_of(text, srec) for c in split_item(text, it, max_tokens, count_tokens, sem)]
    return [{"main": c["main"], "copies": list(c["copies"])} for c in merge_peers(chs, max_tokens)]


def chunk_text(text, c):
    return "\n".join([text[a:b] for a, b in c["copies"]] + [text[c["main"][0]:c["main"][1]]])


def chunk(text, count_tokens, max_tokens):
    """텍스트 → 청크 글 목록(복사한 머리 행 포함)."""
    return [chunk_text(text, c) for c in chunk_spans(text, count_tokens, max_tokens)]
