"""가상 문서 트리·검색 점검(2026-11-24, 최종안 그대로, 보고 전용). 정답 구조를 아는 가상 문서(실제 절을 이어 붙임, Choi 2000식).
T1 서로 다른 논문 6편의 절 하나씩 / T2 논문 3편 × 연속 3절(2단계) / T3 T1에서 한 절을 1~2문장으로 / T4 T1·T2에서 제목 줄 삭제 / T5 소설 5권 장 앞부분.
검색: 가상 문서에 든 절의 원래 Qasper 질문(근거가 그 절 안에 통째로 있는 것)으로 최종안 검색.
출력: reports/가상 문서 트리 점검.md
"""
import random, re, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree"): sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)
STRIP = lambda l: re.sub(r'^( *#*)*', '', l, count=1).strip()  # noqa: E731


def sections(doc):
    """Qasper 글('#' 제목) → [(제목, 본문 줄들)]. 제목 없는 앞부분(제목·초록)은 버림."""
    out, cur = [], None
    for l in doc.split("\n"):
        if re.match(r"^ *#+ ", l):
            if cur and cur[1]: out.append(cur)
            cur = (STRIP(l), [])
        elif cur is not None and l.strip():
            cur[1].append(l.strip())
    if cur and cur[1]: out.append(cur)
    return out


def assemble(parts, keep_head=True):
    """parts = [(제목, 줄들, 꼬리표)] → (글, 절 구간[(시작, 끝, 꼬리표)])."""
    text, spans = "", []
    for h, ls, tag in parts:
        s = len(text); body = ([h] if keep_head and h else []) + ls
        text += "\n".join(body) + "\n"; spans.append((s, len(text) - 1, tag))
    return text.rstrip("\n"), spans


def node_spans(f):
    return [(f.starts[nd["lo"]], f.ends[nd["hi"]], v) for v, nd in enumerate(f.nodes)]


def jac(a, b):
    i = max(0, min(a[1], b[1]) - max(a[0], b[0])); u = max(a[1], b[1]) - min(a[0], b[0]); return i / u if u else 0


def eval_tree(f, text, gold):
    """gold = [(s, e, tag)] → 절마다 최고 Jaccard, 경계가 칸 시작인지, 경계가 잎 안에 섞였는지."""
    ns = node_spans(f); ws = lambda p: len(text[p:]) - len(text[p:].lstrip())  # noqa: E731
    best = [max(jac((s, e), (a, b)) for a, b, _ in ns) for s, e, _ in gold]
    starts = {a for a, _, _ in ns}
    bnd = [s + ws(s) for s, _, _ in gold[1:]]
    at_start = [any(abs(b - a) <= 1 for a in starts) for b in bnd]
    mixed = [any(f.starts[i] + 1 < b < f.ends[i] - 1 for i in range(f.n)) for b in bnd]
    return best, at_start, mixed


def retrieve(f, texts, text, q, qv, budget):
    import improve as IM
    nodes = f.nodes; lv = list(range(f.n)); s = {i: float(f.E[i] @ qv) for i in lv}; lt = np.array([nodes[i]["tok"] for i in range(f.n)], float)
    def nsc(v):
        if v in s: return s[v]
        if f.ok[v]: return float(f.E[v] @ qv)
        lo, hi = nodes[v]["lo"], nodes[v]["hi"]; w = lt[lo:hi + 1]; return float(np.dot([s[i] for i in range(lo, hi + 1)], w) / w.sum())
    def ps(i):
        p1 = nodes[i]["parent"]; p2 = nodes[p1]["parent"] if p1 is not None else None
        if p2 is not None and nodes[p2]["parent"] is None: p2 = None
        if p1 is not None and nodes[p1]["parent"] is None: p1 = None
        xs = [s[i]] + [nsc(u) for u in (p1, p2) if u is not None]; return sum(xs) / len(xs)
    P = {i: ps(i) for i in lv}
    items, _ = IM.select_bestfirst(f, lv, P, budget, lt, noroot=True)
    return [(f.starts[nodes[v]["lo"]], f.ends[nodes[v]["hi"]], nodes[v]["tok"]) for v in items], sorted(lv, key=lambda i: -P[i])


def main(mode="ptr"):
    import ref_trees as RT
    from bench import data as D
    from bench.hichunk_official import normalize_answer as NA
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode, make_token_counter
    from rag import chunks as C
    memo = C.memo_encode(make_encode(load_embedder())); count = make_token_counter(); llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    D.NAMES = tuple(D.NAMES) + ("gutenqa25",); D.ERE_BRANCH["gutenqa25"] = "HiCBench"
    rng = random.Random(0); fx = lambda x: NA(x.replace(". ", "."))  # noqa: E731
    qb, qq = D.load("qasper"); byd = {}
    for q in qq: byd.setdefault(q["_id"], []).append(q)
    secs = {}
    for d in sorted(qb):
        ss = [(h, ls) for h, ls in sections(qb[d]) if 150 <= count(["\n".join(ls)])[0] <= 700]
        if ss: secs[d] = ss
    papers = sorted(secs)
    def qa_in(d, ls):
        body = fx(" ".join(ls)); out = []
        for q in byd.get(d, []):
            evs = [fx(e.lstrip("# ")) for e in q["evidences"] if e.strip()]
            if evs and all(e in body for e in evs): out.append(q)
        return out
    L = ["# 가상 문서 트리·검색 점검 (2026-11-24, 최종안 그대로)\n",
         "가상 문서 = 실제 Qasper 논문 절·소설 장을 이어 붙인 글(정답 경계·계층을 앎). 최종안: 문장 단위 + 라운드 트리 + 잎 200 + 같은 비중 경로 점수 + 칸 평균 우선순위.",
         "- **절과 거의 같은 칸**: 정답 절과 겹침 비율(Jaccard) ≥ 0.9인 칸이 트리 어딘가에 있음. **정확히 같은 칸**: ≥ 0.98.",
         "- **경계 = 칸 시작**: 정답 경계에서 시작하는 칸(어느 단계든)이 있음. **경계가 잎 안**: 경계를 가운데 품은 잎(두 절이 섞인 잎)이 있음.\n"]
    res = {}; examples = {}; ret = {"T1": [], "T2": []}
    def run(name, parts_list, groups=None, short_idx=None):
        R = {"best": [], "start": [], "mixed": [], "grp": [], "short": []}
        for k, parts in enumerate(parts_list):
            text, spans = assemble(parts, keep_head=not name.startswith("T4"))
            f, texts, _ = RT.build(text, "en", memo, llama, count, mode)
            b, st, mx = eval_tree(f, text, spans); R["best"] += b; R["start"] += st; R["mixed"] += mx
            if groups:
                for g in groups:
                    gs = (spans[g[0]][0], spans[g[-1]][1]); R["grp"].append(max(jac(gs, (a, c)) for a, c, _ in node_spans(f)))
            if short_idx is not None: R["short"].append(b[short_idx])
            if k == 0: examples[name] = (f, text, spans)
            if name in ("T1", "T2"):
                for j, (h, ls, tag) in enumerate(parts):
                    for q in tag[1][:1]:
                        qv = np.asarray(memo([q["input"].lower()]), np.float32)[0]
                        evs = [fx(e.lstrip("# ")) for e in q["evidences"] if e.strip()]
                        for B in (1024, 2048):
                            items, order = retrieve(f, texts, text, q, qv, B)
                            ctx = fx(" ".join(text[a:c] for a, c, _ in items)); used = sum(t for _, _, t in items)
                            sec = spans[j]; pap = [sp for sp in spans if sp[2][0] == tag[0]]
                            in_sec = sum(t * jac((a, c), (a, c)) * (max(0, min(c, sec[1]) - max(a, sec[0])) / max(c - a, 1)) for a, c, t in items) / max(used, 1)
                            in_pap = sum(t * sum(max(0, min(c, p[1]) - max(a, p[0])) for p in pap) / max(c - a, 1) for a, c, t in items) / max(used, 1)
                            ret[name].append({"B": B, "erec": np.mean([e in ctx for e in evs]), "sec": in_sec, "pap": in_pap, "n_items": len(items)})
        res[name] = R
    # T1: 서로 다른 논문 6편
    T1 = []
    for _ in range(30):
        ds = rng.sample(papers, 6); T1.append([(h, ls, (d, qa_in(d, ls))) for d in ds for h, ls in [rng.choice(secs[d])]])
    run("T1", T1)
    # T2: 논문 3편 × 연속 3절
    full = {d: [(h, ls) for h, ls in sections(qb[d]) if 60 <= count(["\n".join(ls)])[0] <= 700] for d in sorted(qb)}
    cand = [d for d in sorted(full) if len(full[d]) >= 3]; T2 = []
    for _ in range(30):
        parts = []
        for d in rng.sample(cand, 3):
            i = rng.randrange(len(full[d]) - 2); parts += [(h, ls, (d, qa_in(d, ls))) for h, ls in full[d][i:i + 3]]
        T2.append(parts)
    run("T2", T2, groups=[[0, 1, 2], [3, 4, 5], [6, 7, 8]])
    # T3: 짧은 절(1~2문장)
    from preprocess.sentences import split
    T3 = []
    for parts in T1:
        p = list(parts); h, ls, tag = p[2]; ss = split(" ".join(ls), "en"); p[2] = (h, [" ".join(ss[:2])], tag); T3.append(p)
    run("T3", T3, short_idx=2)
    # T4: 제목 삭제
    run("T4-T1", T1); run("T4-T2", T2, groups=[[0, 1, 2], [3, 4, 5], [6, 7, 8]])
    # T5: 소설 장 앞부분
    gb, _ = D.load("gutenqa25"); chs = {}
    for d in sorted(gb):
        t = gb[d]; idx = [m.start() for m in re.finditer(r"(?m)^\s*CHAPTER\b", t)]
        for a, b in zip(idx, idx[1:]):
            ls = [l.strip() for l in t[a:b].split("\n") if l.strip()]
            body, tok = [], 0
            for l in ls[1:]:
                body.append(l); tok += len(l.split()) * 1.3
                if tok > 1500: break
            if tok > 800: chs.setdefault(d, []).append((ls[0], body))
    nov = [d for d in chs if chs[d]]; T5 = []
    for _ in range(10):
        T5.append([(h, ls, (d, [])) for d in rng.sample(nov, 5) for h, ls in [rng.choice(chs[d])]])
    run("T5", T5)
    # 표
    L.append("## 1. 트리: 정답 구조를 되찾나\n")
    L.append("| 시험 | 정답 절 수 | 절과 거의 같은 칸(≥0.9) | 정확히 같은 칸(≥0.98) | 절 겹침 평균 | 경계 = 칸 시작 | 경계가 잎 안(섞임) | 윗단계 묶음(논문) ≥0.9 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for nm, lab in (("T1", "T1 서로 다른 논문 6절"), ("T2", "T2 논문 3편 × 3절"), ("T3", "T3 짧은 절 포함"), ("T4-T1", "T4 제목 삭제(T1)"), ("T4-T2", "T4 제목 삭제(T2)"), ("T5", "T5 소설 5장")):
        R = res[nm]; b = np.array(R["best"])
        grp = f"{100 * np.mean(np.array(R['grp']) >= 0.9):.0f}% (평균 {np.mean(R['grp']):.2f})" if R["grp"] else "–"
        L.append(f"| {lab} | {len(b)} | {100 * np.mean(b >= 0.9):.0f}% | {100 * np.mean(b >= 0.98):.0f}% | {b.mean():.2f} | {100 * np.mean(R['start']):.0f}% | {100 * np.mean(R['mixed']):.0f}% | {grp} |")
    sh = np.array(res["T3"]["short"]); L.append(f"\n- T3 짧은 절(1~2문장)이 따로 칸으로 남은 비율(≥0.9): **{100 * np.mean(sh >= 0.9):.0f}%**, 겹침 평균 {sh.mean():.2f}")
    L.append("\n## 2. 검색: 원래 질문으로 정답 절을 찾나\n")
    L.append("| 시험 | 예산 | 질문 수 | 근거 회수 | 예산 중 정답 절 | 예산 중 정답 논문 | 담은 칸 수 |"); L.append("|---|---|---|---|---|---|---|")
    for nm in ("T1", "T2"):
        for B in (1024, 2048):
            X = [r for r in ret[nm] if r["B"] == B]
            if X: L.append(f"| {nm} | {B} | {len(X)} | {100 * np.mean([r['erec'] for r in X]):.1f} | {100 * np.mean([r['sec'] for r in X]):.0f}% | {100 * np.mean([r['pap'] for r in X]):.0f}% | {np.mean([r['n_items'] for r in X]):.1f} |")
    L.append("\n## 3. 예시 트리(각 시험 첫 문서). ★ = 정답 절 시작에서 시작하는 칸, [정답 절 번호]\n")
    for nm in ("T1", "T2", "T3", "T4-T2", "T5"):
        f, text, spans = examples[nm]; L.append(f"\n### {nm}\n")
        heads = [(s + len(text[s:]) - len(text[s:].lstrip()), str(k + 1)) for k, (s, _, _) in enumerate(spans)]
        RT.outline(f, text, heads, L, min_tok=250, max_lines=40)
        L.append("정답 절: " + " / ".join(f"[{k + 1}] {' '.join(text[s:s + 45].split())}…({tag[0][:8]})" for k, (s, _, tag) in enumerate(spans)))
    import json
    summ = {nm: {"near": float(np.mean(np.array(R["best"]) >= 0.9)), "exact": float(np.mean(np.array(R["best"]) >= 0.98)), "start": float(np.mean(R["start"])),
                 "mixed": float(np.mean(R["mixed"])), "grp": float(np.mean(np.array(R["grp"]) >= 0.9)) if R["grp"] else None, "short": float(np.mean(np.array(R["short"]) >= 0.9)) if R["short"] else None} for nm, R in res.items()}
    summ["ret"] = {nm: {str(B): {k: float(np.mean([r[k] for r in X if r["B"] == B])) for k in ("erec", "sec", "pap", "n_items")} for B in (1024, 2048)} for nm, X in ret.items()}
    (HERE / f"out/synth_{mode}.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    print("\n".join(L[:30]))                                   # 11-24 사용자: 보고서 파일은 쓰지 않음(out/synth_<mode>.json만)


if __name__ == "__main__":
    main(*sys.argv[1:])
