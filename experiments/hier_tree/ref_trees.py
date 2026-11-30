"""레퍼런스 문서 트리·검색 점검(2026-11-24, 최종안 = 문장 단위 + 라운드 트리 + 같은 비중 경로 점수 + 칸 평균 우선순위).
여러 형식(HiCBench 논문·법률·재무, Qasper 논문, GutenQA 소설, vectara PDF, docx, allganize 한국어 PDF)에서
① 트리 윤곽(큰 칸부터, ★ = 실제 제목 줄에서 시작하는 칸) ② 제목 기준 지표 ③ 검색 추적(찍은 잎·담은 칸·근거 포함 여부).
출력: reports/레퍼런스 트리 점검.md
"""
import glob, json, re, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree"): sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)
STRIP = lambda l: re.sub(r'^( *#*)*', '', l, count=1) if re.match(r'^( *#*)*', l)[0].strip() != '' else l  # noqa: E731


def heading_offsets(orig):
    """원문('#' 제목 포함) → (제거한 글, 제목 줄 시작 위치 목록, 제목 글)."""
    out, pos, heads = [], 0, []
    for l in orig.split("\n"):
        s = STRIP(l)
        if re.match(r'^ *#+', l) and s.strip(): heads.append((pos + (len(s) - len(s.lstrip())), s.strip()))
        out.append(s); pos += len(s) + 1
    return "\n".join(out), heads


def build(text, lang, memo, llama, count, mode="ptr"):
    import grid as GR, cands as K, bu_lab as BU
    us = GR.sent_units(text, count, "src") if lang == "en" else ko_units(text, count)
    V = K.unit_vecs(us, memo); tk = np.array([u["tok"] for u in us], float)
    if mode == "bstr_leaf":
        lv, inner = BU.bstr_leaf(V, tk, 200)
    elif mode in ("avg3A", "avg3B", "g1", "g2"):
        lv, inner = BU.leaf_then_rounds(V, tk, 200, mode)
    elif mode in ("avg", "avgB") or mode.startswith("fill"):              # 11-24: 강한 연결 잎 + 현재 라운드 계열
        lv, inner = BU.leaf_then_rounds(V, tk, 200, "avg" if mode == "avgB" else mode, mode == "avgB")
    else:
        nodes, root = BU.rounds(V, tk, mode); lv, inner = K.cut(nodes, root, tk.astype(int), 200)
    f, texts = K.make_forest({"d": text}, {"d": (us, lv, inner)}, memo, llama, 8190, count)
    return f, texts, len(us)


def ko_units(text, count):
    from preprocess.sentences import split
    starts, pos = [], 0
    for line in text.split("\n"):
        cur = 0
        for snt in (split(line, "ko") if line.strip() else []):
            k = line.find(snt, cur)
            if k < 0:
                m = re.compile(r"\s+".join(re.escape(w) for w in snt.split())).search(line, cur); k = m.start() if m else cur
            starts.append(pos + k); cur = k + max(1, len(snt.split()[0]))
        pos += len(line) + 1
    starts = sorted(set(starts)); starts[0] = 0
    us = [{"main": (a, b), "copies": []} for a, b in zip(starts, starts[1:] + [len(text)]) if text[a:b].strip()]
    for u in us: u["text"] = text[u["main"][0]:u["main"][1]].strip()
    for u, t in zip(us, count([u["text"] for u in us])): u["tok"] = int(t)
    return us


def outline(f, text, heads, L, min_tok, max_lines=45):
    nodes = f.nodes; kids = {}
    for v, nd in enumerate(nodes):
        if nd["parent"] is not None: kids.setdefault(nd["parent"], []).append(v)
    root = next(v for v, nd in enumerate(nodes) if nd["parent"] is None)
    hs = {a for a, _ in heads}; lines = []
    def st(v): return f.starts[nodes[v]["lo"]]
    def rec(v, dep):
        if len(lines) >= max_lines: return
        s = st(v); snip = " ".join(text[s:s + 90].split())
        star = "★" if any(abs(s - h) <= 2 for h in hs) else " "
        kind = "잎" if v < f.n else f"{len(kids.get(v, []))}자식"
        lines.append(f"{'  ' * dep}{star} [{nodes[v]['tok']:>6}토큰, {kind}] {snip}")
        if v >= f.n and nodes[v]["tok"] >= min_tok:
            for k in sorted(kids.get(v, []), key=lambda k: nodes[k]["lo"]): rec(k, dep + 1)
    rec(root, 0)
    L.append("```"); L += lines; L.append("```" + ("\n(이하 생략)" if len(lines) >= max_lines else ""))


def head_stats(f, heads):
    nodes = f.nodes; starts = {f.starts[nodes[v]["lo"]] for v in range(len(nodes))}; leaf_st = {f.starts[i] for i in range(f.n)}
    near = lambda a, S: any(abs(a - s) <= 2 for s in S)  # noqa: E731
    hn = [near(a, starts) for a, _ in heads]; hl = [near(a, leaf_st) for a, _ in heads]
    mixed = sum(1 for i in range(f.n) if any(f.starts[i] + 2 < a < f.ends[i] for a, _ in heads))
    return np.mean(hn), np.mean(hl), mixed / f.n


def trace(f, texts, text, q, qv, L, budget=1024):
    import improve as IM
    from bench.hichunk_official import normalize_answer as NA
    nodes = f.nodes; lv = list(range(f.n)); s = {i: float(f.E[i] @ qv) for i in lv}; ltok = np.array([nodes[i]["tok"] for i in range(f.n)], float)
    def nsc(v):
        if v in s: return s[v]
        if f.ok[v]: return float(f.E[v] @ qv)
        lo, hi = nodes[v]["lo"], nodes[v]["hi"]; w = ltok[lo:hi + 1]; return float(np.dot([s[i] for i in range(lo, hi + 1)], w) / w.sum())
    def ps(i):
        p1 = nodes[i]["parent"]; p2 = nodes[p1]["parent"] if p1 is not None else None
        if p2 is not None and nodes[p2]["parent"] is None: p2 = None
        if p1 is not None and nodes[p1]["parent"] is None: p1 = None
        xs = [s[i]] + [nsc(u) for u in (p1, p2) if u is not None]; return sum(xs) / len(xs)
    P = {i: ps(i) for i in lv}
    fx = lambda x: NA(x.replace(". ", "."))  # noqa: E731
    evs = [fx(e.lstrip("# ")) for e in q["evidences"] if e.strip()]
    ft = [fx(t) for t in texts]
    evl = {i for i in lv if any(e and (e in ft[i] or (len(ft[i]) > 20 and ft[i] in e)) for e in evs)}
    order = sorted(lv, key=lambda i: -P[i]); rk = {i: r for r, i in enumerate(order)}
    L.append(f"\n**질문**: {q['input'][:160]}")
    L.append(f"- 근거 문장 {len(evs)}개, 근거 잎 {len(evl)}개, 근거 잎의 경로 점수 순위: {sorted(rk[i] + 1 for i in evl)[:8]} (잎 {f.n}개 중)")
    L.append("- 경로 점수 상위 5잎: " + " / ".join(f"{r + 1}등{'(근거)' if i in evl else ''} \"{' '.join(texts[i][:50].split())}…\"" for r, i in enumerate(order[:5])))
    items, _ = IM.select_bestfirst(f, lv, P, budget, ltok, noroot=True)
    used = sum(nodes[v]["tok"] for v in items); ev_tok = 0
    L.append(f"- 예산 {budget}토큰에 담은 것(담은 순서; 큰 칸은 안에 담겨 있던 작은 칸을 대체):")
    for v in items:
        lo, hi = nodes[v]["lo"], nodes[v]["hi"]; has = any(lo <= i <= hi for i in evl); ev_tok += nodes[v]["tok"] if has else 0
        n_ev = sum(1 for i in evl if lo <= i <= hi)
        L.append(f"  - {'잎' if v < f.n else f'칸(잎 {hi - lo + 1}개)'} {nodes[v]['tok']}토큰 {'✅ 근거 잎 ' + str(n_ev) + '개' if has else '❌ 근거 없음'} \"{' '.join(text[f.starts[lo]:f.starts[lo] + 70].split())}…\"")
    got = sum(1 for e in evs if any(e and e in fx(text[f.starts[nodes[v]['lo']]:f.ends[nodes[v]['hi']]]) for v in items))
    L.append(f"- 결과: 근거 문장 {got}/{len(evs)}개 담김, 근거 있는 칸이 쓴 예산 {100 * ev_tok / max(used, 1):.0f}%")


def main():
    from bench import data as D
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode, make_token_counter
    from rag import chunks as C
    memo = C.memo_encode(make_encode(load_embedder())); count = make_token_counter(); llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    D.NAMES = tuple(D.NAMES) + ("gutenqa25",); D.ERE_BRANCH["gutenqa25"] = "HiCBench"
    L = ["# 레퍼런스 문서 트리·검색 점검 (2026-11-24, 최종안)\n",
         "최종안 = 문장 단위(줄마다 확정 분리기) + 라운드 트리 + 잎 200 상한 + 같은 비중 경로 점수 + 칸 평균 우선순위(문서 전체 제외).",
         "- 트리 윤곽: 큰 칸만 펼침(작은 칸은 한 줄). ★ = 실제 제목 줄(원문 '#', GutenQA는 CHAPTER 줄)에서 시작하는 칸. 각 줄 = [크기, 자식 수] 칸 첫 글.",
         "- 제목 지표: 제목에서 시작하는 칸이 있는 비율(어느 단계든) / 잎 시작인 비율 / 잎 안에 제목이 끼어 있는(두 절이 섞인) 잎 비율.\n"]
    picks = []
    hb, hq = D.load("hicbench")
    for kw in ("paper", "legal", "finance"):
        cand = [d for d in sorted(hb) if kw in d.lower() and 3000 < len(hb[d].split()) < 9000]
        if cand: picks.append(("HiCBench " + kw, hb[cand[0]], "en", [q for q in hq if q["_id"] == cand[0]], "#"))
    qb, qq = D.load("qasper"); qd = next(d for d in sorted(qb) if 3000 < len(qb[d].split()) < 6000 and sum(q["_id"] == d for q in qq) >= 2)
    picks.append(("Qasper 논문", qb[qd], "en", [q for q in qq if q["_id"] == qd], "#"))
    gb, gq = D.load("gutenqa25"); gd = sorted(gb)[3]
    picks.append(("GutenQA 소설", gb[gd], "en", [q for q in gq if q["_id"] == gd], "chapter"))
    for c, nm, lang in (("vectara", "vectara PDF(논문)", "en"), ("docx_corpus", "docx(정부 지침)", "en"), ("allganize", "allganize PDF(한국어)", "ko")):
        fs = sorted(x for x in glob.glob(str(ROOT / f"data/clean_text/{c}/*.json")) if ".dropped" not in x)
        o = next(json.load(open(x)) for x in fs if 2500 < json.load(open(x)).get("n_tokens", 0) < 8000)
        picks.append((nm, o["text"], lang, [], None))
    summary = []
    for nm, orig, lang, qs, hmode in picks:
        if hmode == "#": text, heads = heading_offsets(orig)
        else:
            text = orig; heads = []
            if hmode == "chapter":
                pos = 0
                for l in text.split("\n"):
                    if re.match(r"^\s*(CHAPTER|Chapter|BOOK|PART)\b", l): heads.append((pos + len(l) - len(l.lstrip()), l.strip()))
                    pos += len(l) + 1
        f, texts, nu = build(text, lang, memo, llama, count)
        lt = np.array([f.nodes[i]["tok"] for i in range(f.n)])
        L.append(f"\n## {nm}\n\n문장 단위 {nu}개 → 잎 {f.n}개(평균 {lt.mean():.0f}토큰), 전체 {lt.sum():,}토큰, 실제 제목 {len(heads)}개")
        if heads:
            a, b, m = head_stats(f, heads); summary.append((nm, len(heads), a, b, m, lt.mean()))
            L.append(f"- 제목에서 시작하는 칸 있음 **{100 * a:.0f}%**, 제목 = 잎 시작 **{100 * b:.0f}%**, 두 절이 섞인 잎 **{100 * m:.0f}%**")
        else: summary.append((nm, 0, np.nan, np.nan, np.nan, lt.mean()))
        L.append("\n**트리 윤곽**")
        outline(f, text, heads, L, min_tok=max(600, int(lt.sum() / 12)))
        if qs:
            L.append("\n**검색 추적**(예산 1,024토큰)")
            Q = np.asarray(memo([q["input"].lower() for q in qs[:2]]), np.float32)
            for q, qv in zip(qs[:2], Q): trace(f, texts, text, q, qv, L)
        print(nm, "끝", flush=True)
    L.insert(4, "\n## 요약\n\n| 문서 | 실제 제목 | 제목에서 시작하는 칸 | 제목 = 잎 시작 | 두 절 섞인 잎 | 잎 평균 |\n|---|---|---|---|---|---|\n" +
             "\n".join(f"| {n} | {h} | {'–' if np.isnan(a) else f'{100*a:.0f}%'} | {'–' if np.isnan(b) else f'{100*b:.0f}%'} | {'–' if np.isnan(m) else f'{100*m:.0f}%'} | {lm:.0f} |" for n, h, a, b, m, lm in summary))
    (ROOT / "reports/레퍼런스 트리 점검.md").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L[:6]))


if __name__ == "__main__":
    main()
