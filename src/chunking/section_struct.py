"""section_struct: 구조 기반 기준선 청커 = 제목 트리를 위에서부터 재귀, 절(제목 + 본문) 단위 + max_tokens(2026-11-11, docling_struct 대신).

구조 읽기는 제목 트리 Ward(experiments/chunking/tree_ward.py)와 같다(같은 clean_text + 구조 파일 data/structure, 같은 단위·트리 규칙).
  단위  문단('\\n\\n') ≤ max → 한 단위, 넘으면 줄 → 문장 → 토큰(단어 경계)으로(units.make_units, protect=False).
        표(+ 앞에 붙은 캡션) ≤ max → 한 단위, 넘으면 행 경계 조각(둘째 조각부터 캡션·머리 행 복사, 복사 조각은 청크 맨 앞에만).
        제목만 담은 단위는 다음 단위와 묶음(합이 max 이하일 때).
  트리  구조 파일 제목의 수준으로(같거나 높은 수준 제목에서 앞 절이 끝남). 문서 안 수준이 하나뿐이면 번호 깊이("1.2" → 2)로 보완.
청크(제목 트리 위에서부터)
  절 전체(하위 절 포함) ≤ max → 절 통째로 한 청크.
  넘으면 머리 부분(제목 ~ 첫 하위 절 전)은 문단 단위로 앞에서부터 max까지 채우고(문단 > max면 그 문단의 단위로), 하위 절마다 재귀.
  머리 부분이 제목뿐이면 첫 하위 절 앞에 붙여 함께 처리(제목만 있는 청크 방지). 하위 절이 없는 큰 절도 머리 부분처럼 채움.
  절 경계는 넘지 않고, 작은 절은 이웃과 합치지 않는다(의미 판단 없음). 겹침 없음.
max_tokens 기본 400(2026-11-11 사용자 결정: 평균 크기가 다른 기준선 256과 비슷해지는 값, cAST(Findings of EMNLP 2025)의
  "청크 통계가 고정 크기 기준선과 비슷해지도록 최대 크기를 정함"과 같은 근거). 크기는 bge-m3 토큰(count_tokens).
"""
import bisect
import re

from chunking.units import make_units, token_cut
from preprocess import structure as S

MAX_TOKENS = 400
NUM = re.compile(r"^\s*(\d+(?:\.\d+)*)[.)]?\s")


# ---------- 단위 ----------

def spans_of(text, us, base=0):
    """단위 글 목록 → [(시작, 끝)](원문 위치). 단위는 원문 글자를 공백만 바꿔 담는다."""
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
    us = [u for u, _ in make_units(seg, count, lang, theta, protect=False)]
    return [{"main": sp, "copies": []} for sp in spans_of(seg, us, s)]


def _caption(t):
    return t["caption"] if (t["caption"] and t["caption"]["adjacent"] and t["caption"]["end"] <= t["start"]) else None


def table_units(text, t, count, theta):
    """표 하나(+ 앞쪽에 붙은 캡션) → 단위 목록."""
    cap = _caption(t)
    rs = cap["start"] if cap else t["start"]
    re_ = t["end"]
    if count([text[rs:re_]])[0] <= theta:
        return [{"main": (rs, re_), "copies": [], "table": True}]
    head = tuple(t["header"])
    last_fixed = max([head[1]] + [s_[1] for s_ in t["sep"]])
    rows = [tuple(r) for r in t["rows"] if r[0] >= last_fixed]
    if not rows:
        us = [u for u, _ in make_units(text[rs:re_], count, "en", theta, protect=False)]
        return [{"main": sp, "copies": []} for sp in spans_of(text[rs:re_], us, rs)]
    out, i, first = [], 0, True
    while i < len(rows):
        if first:
            copies, start = [], rs
        else:
            copies = ([(cap["start"], cap["end"])] if cap else []) + [head]
            start = rows[i][0]
        while True:
            j = i
            while j < len(rows) and count(["\n".join([text[a:b] for a, b in copies] + [text[start:rows[j][1]]])])[0] <= theta:
                j += 1
            if j > i:
                break
            if copies:                                       # 행 하나도 못 넣음 → 캡션 복사부터, 그다음 머리 행 복사도 뺌
                copies = copies[1:] if len(copies) > 1 else []
                continue
            if first:                                        # 첫 조각(캡션 + 머리 행 + 구분선)에 행 하나도 못 넣음 → 머리 부분만
                seg = text[start:last_fixed]
                if count([seg])[0] <= theta:
                    out.append({"main": (start, last_fixed), "copies": [], "table": True})
                else:
                    us = [u for u, _ in make_units(seg, count, "en", theta, protect=False)]
                    out += [{"main": sp, "copies": [], "table": True} for sp in spans_of(seg, us, start)]
                first, start = False, rows[i][0]
                continue
            pieces = token_cut(text[rows[i][0]:rows[i][1]], theta, count)   # 행 하나가 혼자 넘침 → 토큰 경계에서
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
    """문서 → 단위 [{main, copies, tok, head, glued_head}] (원문 순서, main이 원문을 빈틈없이 덮음)."""
    units, pos = [], 0
    for t in srec["tables"]:
        cap = _caption(t)
        rs = cap["start"] if cap else t["start"]
        units += plain_units(text, pos, rs, count, lang, theta)
        units += table_units(text, t, count, theta)
        pos = t["end"]
    units += plain_units(text, pos, len(text), count, lang, theta)
    heads = {h["start"]: h["end"] for h in srec["headings"]}
    for u in units:
        u["text"] = "\n".join([text[a:b] for a, b in u["copies"]] + [text[u["main"][0]:u["main"][1]]])
    for u, t_ in zip(units, count([u["text"] for u in units]) if units else []):
        u["tok"] = int(t_)
    out, i = [], 0
    while i < len(units):                                    # 제목만 담은 단위 + 다음 단위
        u = units[i]
        s0, e0 = u["main"]
        if (not u["copies"] and s0 in heads and e0 <= heads[s0] and i + 1 < len(units) and not units[i + 1]["copies"]
                and u["tok"] + units[i + 1]["tok"] <= theta):
            v = units[i + 1]
            m = {"main": (s0, v["main"][1]), "copies": [], "table": v.get("table", False), "text": text[s0:v["main"][1]]}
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


# ---------- 제목 트리 ----------

def levels_of(text, heads):
    lv = [h["level"] if h["level"] is not None else 1 for h in heads]
    if len(set(lv)) <= 1:
        out = []
        for h in heads:
            m = NUM.match(text[h["start"]:h["end"]])
            out.append(m.group(1).count(".") + 1 if m else 1)
        return out
    return lv


def build_tree(text, srec, units):
    """→ 루트 {a, b, title, level, kids}(a, b = 단위 번호 구간). 단위 시작에 있지 않은 제목(표 안 등)은 넣지 않음."""
    heads = sorted(srec["headings"], key=lambda h: h["start"])
    lv = levels_of(text, heads)
    ustart = [u["main"][0] for u in units]
    root = {"a": 0, "b": len(units), "title": None, "level": 0, "kids": []}
    stack = [root]
    for h, l in zip(heads, lv):
        i = bisect.bisect_left(ustart, h["start"])
        if i >= len(units) or ustart[i] != h["start"]:
            continue
        while len(stack) > 1 and stack[-1]["level"] >= l:
            stack.pop()
        node = {"a": i, "b": None, "title": text[h["start"]:h["end"]].strip(), "level": l, "kids": []}
        stack[-1]["kids"].append(node)
        stack.append(node)

    def close(n, end):
        n["b"] = end
        for k, nxt in zip(n["kids"], n["kids"][1:] + [None]):
            close(k, nxt["a"] if nxt else end)
    close(root, len(units))
    return root


def path_of(root, i, j):
    """청크 [i, j)를 통째로 담는 가장 깊은 절까지의 제목 경로."""
    out, n = [], root
    while True:
        nxt = next((k for k in n["kids"] if k["a"] <= i and j <= k["b"]), None)
        if nxt is None:
            return out
        out.append(nxt["title"])
        n = nxt


# ---------- 청크 ----------

def para_starts(text, units):
    return [u["main"][0] == 0 or not text[:u["main"][0]].strip() or text[:u["main"][0]].rstrip(" \t").endswith("\n\n") for u in units]


def pack(a, b, tok, cap, start_only, pstart):
    """[a, b) 단위: 문단을 통째로 앞에서부터 max까지, max보다 큰 문단은 단위로. 복사 단위는 청크 맨 앞에만."""
    paras, k = [], a
    for i in range(a + 1, b + 1):
        if i == b or pstart[i] or start_only[i]:
            paras.append((k, i))
            k = i
    out, cs, size = [], None, 0
    for p0, p1 in paras:
        ps = sum(tok[p0:p1])
        if ps > cap:
            if cs:
                out.append(tuple(cs))
            cs = None
            for i in range(p0, p1):
                if cs is None or start_only[i] or size + tok[i] > cap:
                    if cs:
                        out.append(tuple(cs))
                    cs, size = [i, i + 1], tok[i]
                else:
                    cs[1], size = i + 1, size + tok[i]
            out.append(tuple(cs))
            cs = None
            continue
        if cs is None or start_only[p0] or size + ps > cap:
            if cs:
                out.append(tuple(cs))
            cs, size = [p0, p1], ps
        else:
            cs[1], size = p1, size + ps
    if cs:
        out.append(tuple(cs))
    return out


def solve(node, tok, cap, start_only, pstart, is_head, start=None, packer=None):
    """절 → 청크 목록. packer(a, b) = 크기로 나누는 구간 처리(기본 pack: 단위 범위 (i, j) 목록,
    split=recursive면 원문 위치 ("c", s, e, copies) 목록)."""
    packer = packer or (lambda a_, b_: pack(a_, b_, tok, cap, start_only, pstart))
    a = node["a"] if start is None else start
    b = node["b"]
    if b - a == 1 or sum(tok[a:b]) <= cap:
        return [(a, b)]
    if not node["kids"]:
        return packer(a, b)
    first = node["kids"][0]["a"]
    head_only = first > a and all(is_head[i] for i in range(a, first))
    out = packer(a, first) if first > a and not head_only else []
    for n, k in enumerate(node["kids"]):
        out += solve(k, tok, cap, start_only, pstart, is_head, start=a if (n == 0 and head_only) else None, packer=packer)
    return out


def recursive_region(text, units, a, b, cap):
    """크기로 나눌 구간 [a, b)를 LangChain RecursiveCharacterTextSplitter(bge-m3 토큰, 겹침 0)로 나눔(2026-11-13, 구조 + recursive 기준선).
    표 단위(+캡션, 큰 표의 행 조각과 머리 행 복사)는 struct와 같이 따로 두고, 그 사이 글 덩어리만 recursive로."""
    from chunking import recursive
    out, run = [], []

    def flush():
        if run:
            s0, e0 = units[run[0]]["main"][0], units[run[-1]]["main"][1]
            seg = text[s0:e0]
            pieces = recursive.chunk(seg, cap, 0, "token")
            out.extend(("c", x, y, []) for x, y in spans_of(seg, pieces, s0))
            run.clear()
    for i in range(a, b):
        if units[i].get("table") or units[i]["copies"]:
            flush()
            out.append(("c", units[i]["main"][0], units[i]["main"][1], list(units[i]["copies"])))
        else:
            run.append(i)
    flush()
    return out


def chunk_spans(text, count_tokens, max_tokens=MAX_TOKENS, srec=None, lang="en", split="pack"):
    """텍스트 → 청크 [{main: (s, e), copies: [(s, e)…], path: [제목…]}] (원문 위치, 복사본 = 캡션·머리 행)."""
    if not text.strip():
        return []
    if srec is None:
        srec = S.for_text(text)
    units = struct_units(text, srec, count_tokens, lang, max_tokens)
    if not units:
        return []
    tok = [u["tok"] for u in units]
    so = [bool(u["copies"]) for u in units]
    is_head = [u["head"] and not u["glued_head"] for u in units]
    root = build_tree(text, srec, units)
    if split == "recursive":
        rg = solve(root, tok, max_tokens, so, para_starts(text, units), is_head,
                   packer=lambda a, b: recursive_region(text, units, a, b, max_tokens))
        out = []
        for r in rg:
            if r[0] == "c":
                out.append({"main": (r[1], r[2]), "copies": r[3], "path": []})
            else:
                i, j = r
                out.append({"main": (units[i]["main"][0], units[j - 1]["main"][1]), "copies": list(units[i]["copies"]), "path": path_of(root, i, j)})
        return out
    rg = solve(root, tok, max_tokens, so, para_starts(text, units), is_head)
    assert rg[0][0] == 0 and rg[-1][1] == len(units) and all(x[1] == y[0] for x, y in zip(rg, rg[1:]))
    return [{"main": (units[i]["main"][0], units[j - 1]["main"][1]), "copies": list(units[i]["copies"]), "path": path_of(root, i, j)}
            for i, j in rg]


def chunk_text(text, c):
    return "\n".join([text[a:b] for a, b in c["copies"]] + [text[c["main"][0]:c["main"][1]]])


def chunk(text, count_tokens, max_tokens=MAX_TOKENS, lang="en"):
    """텍스트 → 청크 글 목록(복사한 캡션·머리 행 포함)."""
    return [chunk_text(text, c) for c in chunk_spans(text, count_tokens, max_tokens, lang=lang)]
