"""구조 정보 위치 파일(2026-11-09): data/meta_text_v2의 Docling 블록(제목·표·표 캡션)이 data/clean_text의 몇 번째 글자에 있는지 찾아
따로 저장한다(clean_text는 한 글자도 바꾸지 않는다 → 다른 청커 입력·근거 위치 그대로). 구조 Ward(3단계)만 이 파일을 읽는다.

  from preprocess import structure as S
  rec, stats = S.locate(meta_json, clean_text)      # {"headings": [...], "tables": [...]}, 일치 통계

맞추는 법(clean_text는 meta_text_v2에 v6 정리 규칙을 적용한 글이라 블록 글과 조금 다를 수 있음)
  열쇠   글자 하나씩 NFKC 후 글자·숫자만 남기고 소문자로(공백·문장부호·특수 문자 차이 무시, 예: '해결과제 ,' = '해결과제,', 표의 사용자 영역 기호 제거).
         열쇠 문자마다 원래 글자 위치를 기억해 찾은 구간을 원래 위치로 되돌린다.
  순서   제목: 모든 줄 시작 후보 중 순서를 지키며 가장 많이 맞는 조합(최장 증가 부분열). 표: 앞에서 찾은 표 다음부터(표끼리 순서).
  제목   150자 이하 Docling 제목만(더 긴 것은 본문에 제목 스타일). 표 줄('|')은 후보 아님. clean_text 줄의 시작(앞이 문서 처음이거나 줄바꿈, 앞 공백 허용)에서 열쇠가 시작하는 곳만 인정. 그 줄이 제목만으로 끝나면 own_line.
         줄 시작 = 줄 맨 앞, 또는 줄 앞의 기호('<', '·', '“', '(' 등)를 건너뛴 첫 글자. 줄 시작이 아니면(다른 문단에 합쳐짐 등) 구조 없음(억지로 맞추지 않음).
  표     clean_text의 '|'로 시작하는 줄이 이어진 묶음(표 묶음, 안에 구분선이 또 나오면 그 앞 줄에서 나눔)과 짝짓기: 찾는 위치 다음의 표 묶음 3개 중 열쇠 앞부분(400자) 유사도가
         가장 높고 0.8 이상인 것. 묶음 안에서 머리 행 = 첫 줄, 구분선 = '| - | - |' 꼴, 나머지 = 행.
  캡션   표 블록에 연결된 캡션(role='caption', for=표 id)을 표 묶음 앞뒤 3,000자 안에서 찾고, 사이에 글자·숫자가 없거나 짧은 표 번호 줄 하나뿐이면
         adjacent(이때 캡션 구간을 표 바로 앞/뒤까지 늘려 원문 한 구간이 되게).
저장: {"doc_id", "clean_text_sha1", "headings": [{start, end, level, own_line}], "tables": [{start, end, header, sep, rows,
       caption: {start, end, adjacent} | null}]} (위치는 clean_text 글자 위치, end 미포함)
"""
import difflib
import hashlib
import re
import unicodedata

SEP_LINE = re.compile(r"^\s*\|(\s*:?-+:?\s*\|)+\s*$")
TABLE_SIM = 0.8
TABLE_LOOKAHEAD = 3
CAPTION_WINDOW = 3000
KEY_HEAD = 400
HEADING_MAX = 150       # 이보다 긴 Docling 제목은 제목으로 쓰지 않음(vectara·allganize 제목 길이 99.9% 분위 ≈ 150자, docx는 8.3%가 넘음 = 본문에 제목 스타일)
ADJ_LABEL = 20          # 캡션과 표 사이에 이 길이 이하의 한 줄(표 번호)만 있으면 붙어 있음


def sha1(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def keyed(text):
    """→ (열쇠 문자열, 열쇠 문자마다 원래 위치). 글자 하나씩 NFKC(수학 글꼴 𝜆 → λ 등) 후 글자·숫자만, 소문자."""
    chars, pos = [], []
    for i, ch in enumerate(text):
        for c2 in (unicodedata.normalize("NFKC", ch) if ord(ch) > 127 else ch):
            if c2.isalnum():
                chars.append(c2.lower())
                pos.append(i)
    return "".join(chars), pos


def line_starts(text):
    """줄 시작 위치 집합: 줄 맨 앞(앞 공백 건너뜀)과, 줄의 첫 글자·숫자 위치(앞의 기호 '<', '·', '“', '(' 등을 건너뜀)."""
    out, i, n = set(), 0, len(text)
    while i <= n:
        j = i
        while j < n and text[j] in " \t":
            j += 1
        if j < n and text[j] == "|":                       # 표 줄은 제목 후보가 아님(2026-11-09 검증: '| 제목 |' 행에 제목이 걸림)
            k = text.find("\n", i)
            if k < 0:
                break
            i = k + 1
            continue
        out.add(j)
        while j < n and text[j] != "\n" and not text[j].isalnum():
            j += 1
        out.add(j)
        k = text.find("\n", i)
        if k < 0:
            break
        i = k + 1
    return out


def table_runs(text):
    """'|'로 시작하는 줄이 이어진 묶음 → [{start, end, lines: [(s, e)]}] (e는 줄바꿈 미포함)."""
    runs, cur, i, n = [], None, 0, len(text)
    while i < n:
        k = text.find("\n", i)
        e = n if k < 0 else k
        line = text[i:e]
        if line.lstrip().startswith("|"):
            if cur is None:
                cur = {"start": i, "end": e, "lines": []}
            cur["lines"].append((i, e))
            cur["end"] = e
        elif cur is not None:
            runs.append(cur)
            cur = None
        i = e + 1
    if cur is not None:
        runs.append(cur)
    out = []                                                # 빈 줄 없이 붙은 표 두 개: 묶음 안 두 번째 구분선의 바로 앞 줄(새 머리 행)에서 나눔
    for r in runs:
        ls = r["lines"]
        cuts = [0] + [k - 1 for k in range(2, len(ls)) if SEP_LINE.match(text[ls[k][0]:ls[k][1]]) and k - 1 > 0] + [len(ls)]
        cuts = sorted(set(cuts))
        for a, b in zip(cuts, cuts[1:]):
            if a < b:
                out.append({"start": ls[a][0], "end": ls[b - 1][1], "lines": ls[a:b]})
    return out


def lis_pick(cand):
    """(제목 번호, 시작, 끝) 후보 → 제목 번호와 시작이 함께 늘어나는 가장 긴 사슬(제목마다 하나). 같은 길이면 앞 위치를 고른다."""
    import bisect
    cand = sorted(cand, key=lambda c: (c[0], -c[1]))      # 같은 제목의 후보끼리는 위치가 줄어드는 순 → 엄격 증가 사슬에 둘 이상 못 들어감
    tails, tail_idx, prev = [], [], [None] * len(cand)
    for i, (_, s0, _) in enumerate(cand):
        j = bisect.bisect_left(tails, s0)
        if j == len(tails):
            tails.append(s0); tail_idx.append(i)
        else:
            tails[j] = s0; tail_idx[j] = i
        prev[i] = tail_idx[j - 1] if j > 0 else None
    out, i = [], (tail_idx[-1] if tail_idx else None)
    while i is not None:
        out.append(cand[i]); i = prev[i]
    return out[::-1]


def _sim(a, b):
    return difflib.SequenceMatcher(None, a[:KEY_HEAD], b[:KEY_HEAD], autojunk=False).ratio()


def locate(meta, text):
    """meta: meta_text_v2 문서 JSON, text: clean_text 글 → (구조 기록, 통계)."""
    key, kpos = keyed(text)
    starts = line_starts(text)
    runs = table_runs(text)
    run_keys = [keyed(text[r["start"]:r["end"]])[0] for r in runs]
    blocks = meta["blocks"]
    by_id = {b["id"]: b for b in blocks}
    captions = {b["for"]: b for b in blocks if b.get("role") == "caption" and b.get("for")}
    st = {"heading": 0, "heading_found": 0, "heading_own_line": 0, "heading_no_key": 0, "heading_too_long": 0,
          "table": 0, "table_found": 0, "caption": 0, "caption_found": 0, "caption_adjacent": 0}
    misses = []
    heads, tabs = [], []
    pt = 0                                  # 표를 찾을 위치 — 제목과 따로 둬서, 한쪽이 앞서 나가도 다른 쪽을 놓치지 않게
    ri = 0                                  # 다음 후보 표 묶음 번호

    def kidx(orig):                         # 원래 위치 → 그 위치 이상인 첫 열쇠 번호
        lo, hi = 0, len(kpos)
        while lo < hi:
            mid = (lo + hi) // 2
            if kpos[mid] < orig:
                lo = mid + 1
            else:
                hi = mid
        return lo

    # 제목: 모든 제목의 줄 시작 후보 중 순서를 지키며 가장 많이 맞는 조합(최장 증가 부분열) — 앞에서부터 욕심껏 맞추면
    # 목차·본문의 같은 글에 잘못 걸려 찾는 위치가 앞서 나가 뒤 제목을 놓친다(2026-11-09 실측: allganize 제목 226개)
    hblocks = [b for b in blocks if b["type"] == "heading"]
    cand = []                                            # (제목 번호, 시작, 끝)
    for hi, b in enumerate(hblocks):
        st["heading"] += 1
        hk, _ = keyed(b["text"])
        if not hk:
            st["heading_no_key"] += 1
            continue
        if len(b["text"]) > HEADING_MAX:                    # 본문에 제목 스타일을 쓴 경우(docx 8.3%) → 제목으로 쓰지 않음
            st["heading_too_long"] += 1
            continue
        k = key.find(hk)
        while k >= 0:
            s0 = kpos[k]
            if s0 in starts:
                cand.append((hi, s0, kpos[k + len(hk) - 1] + 1))
            k = key.find(hk, k + 1)
    chosen = lis_pick(cand)
    got = {hi: (s0, e0) for hi, s0, e0 in chosen}
    for hi, b in enumerate(hblocks):
        if hi not in got:
            if keyed(b["text"])[0] and len(b["text"]) <= HEADING_MAX:
                misses.append({"type": "heading", "text": b["text"][:120]})
            continue
        s0, e0 = got[hi]
        nl = text.find("\n", e0)
        own = not any(ch.isalnum() for ch in text[e0:(len(text) if nl < 0 else nl)])
        heads.append({"start": s0, "end": e0, "level": b.get("level"), "own_line": own})
        st["heading_found"] += 1
        st["heading_own_line"] += own
    for b in blocks:
        if b["type"] == "heading":
            continue
        elif b["type"] == "table":
            st["table"] += 1
            tk, _ = keyed(b["text"])
            while ri < len(runs) and runs[ri]["end"] <= pt:
                ri += 1
            best, bj = 0.0, None
            for j in range(ri, min(ri + TABLE_LOOKAHEAD, len(runs))):
                sc = _sim(tk, run_keys[j])
                if sc > best:
                    best, bj = sc, j
            if bj is None or best < TABLE_SIM:
                misses.append({"type": "table", "text": b["text"][:120], "best_sim": round(best, 3)})
                continue
            r = runs[bj]
            lines = r["lines"]
            sep = [ln for ln in lines if SEP_LINE.match(text[ln[0]:ln[1]])]
            body = [ln for ln in lines[1:] if ln not in sep]
            rec = {"start": r["start"], "end": r["end"], "header": list(lines[0]), "sep": [list(x) for x in sep],
                   "rows": [list(x) for x in body], "sim": round(best, 3), "caption": None}
            cb = captions.get(b["id"])
            if cb is not None:
                st["caption"] += 1
                ck, _ = keyed(cb["text"])
                lo = max(0, r["start"] - CAPTION_WINDOW)
                hi = min(len(text), r["end"] + CAPTION_WINDOW)
                cands = []
                k = key.find(ck, kidx(lo)) if ck else -1
                while k >= 0 and kpos[k] < hi:
                    cs, ce = kpos[k], kpos[k + len(ck) - 1] + 1
                    if ce <= r["start"] or cs >= r["end"]:
                        cands.append((min(abs(r["start"] - ce), abs(cs - r["end"])), cs, ce))
                    k = key.find(ck, k + 1)
                if cands:
                    _, cs, ce = min(cands)
                    between = text[ce:r["start"]] if ce <= r["start"] else text[r["end"]:cs]
                    # 붙어 있음 = 사이에 글자·숫자가 없거나(마침표·줄바꿈뿐), 짧은 표 번호 줄 하나('TABLE 5')뿐
                    adj = (not any(ch.isalnum() for ch in between)) or (len(between.strip()) <= ADJ_LABEL and between.strip().count("\n") == 0)
                    if adj:                                 # 캡션 구간을 표까지 이어지게(마침표·표 번호 포함, 원문 그대로 한 구간)
                        if ce <= r["start"]:
                            ce = r["start"]
                            while ce > cs and text[ce - 1].isspace():
                                ce -= 1
                        else:
                            cs = r["end"]
                            while cs < ce and text[cs].isspace():
                                cs += 1
                    rec["caption"] = {"start": cs, "end": ce, "adjacent": adj}
                    st["caption_found"] += 1
                    st["caption_adjacent"] += adj
                else:
                    misses.append({"type": "caption", "text": cb["text"][:120]})
            tabs.append(rec)
            st["table_found"] += 1
            ri = bj + 1
            pt = r["end"]
        elif b.get("role") == "caption" and b.get("for") and by_id.get(b["for"], {}).get("type") == "table":
            continue                                           # 표와 함께 처리
    out = {"doc_id": meta["doc_id"], "clean_text_sha1": sha1(text), "headings": heads, "tables": tabs}
    return out, st, misses


def check(rec, text):
    """저장 전 검사: 위치가 글 안, 순서대로, 제목은 줄 시작, 표 구간 줄은 모두 '|'로 시작, 캡션은 표와 겹치지 않음. 어긋나면 AssertionError."""
    n = len(text)
    assert rec["clean_text_sha1"] == sha1(text)
    starts = line_starts(text)
    last = -1
    for h in rec["headings"]:
        assert 0 <= h["start"] < h["end"] <= n and h["start"] in starts and h["start"] > last, h
        last = h["start"]
    last = -1
    for t in rec["tables"]:
        assert 0 <= t["start"] < t["end"] <= n and t["start"] > last, t
        last = t["end"]
        for s, e in [t["header"]] + t["sep"] + t["rows"]:
            assert t["start"] <= s < e <= t["end"] and text[s:e].lstrip().startswith("|"), (s, e)
        c = t["caption"]
        if c:
            assert 0 <= c["start"] < c["end"] <= n and (c["end"] <= t["start"] or c["start"] >= t["end"]), c


# ---------- 찾기(청커용) ----------

STRUCT_DIR = None
_BY_SHA = None


def for_text(text, root=None):
    """clean_text 글 → 그 글의 구조 기록(data/structure 안에서 clean_text_sha1로 찾음). 없으면 빈 구조(문단만). 청커(docling_struct·구조 Ward)용."""
    global _BY_SHA, STRUCT_DIR
    if root is None:
        from common.config import ROOT
        root = ROOT / "data" / "structure"
    if _BY_SHA is None or STRUCT_DIR != root:
        import json
        STRUCT_DIR, _BY_SHA = root, {}
        for p in sorted(root.glob("*/*.json")) if root.exists() else []:
            if p.name == "_summary.json":                    # 문서 이름이 '_'로 시작할 수 있음(allganize) → 요약 파일만 건너뜀
                continue
            rec = json.loads(p.read_text(encoding="utf-8"))
            _BY_SHA[rec["clean_text_sha1"]] = rec
    h = sha1(text)
    return _BY_SHA.get(h) or {"doc_id": "", "clean_text_sha1": h, "headings": [], "tables": []}
