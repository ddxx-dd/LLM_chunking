"""문서 5편 실험실(2026-11-20): 알고리즘을 바꿔 가며 실제로 어떻게 잘리는지 눈으로 보기.
- 문서: experiments/hier_tree/sandbox_docs.txt (한 줄에 문서 이름 앞부분, HiCBench 개발용 20편 중에서 고르기)
- 트리: improve.py의 TREES 이름(기본 base). 여러 개 주면 나란히 비교.
- 출력: 화면에 문서별 요약표, 파일 out/sandbox/<트리>/<문서>.txt 에 트리 그림, out/sandbox/hichunk/<문서>.txt 에 HiChunk 조각(참고)
사용: python sandbox.py [트리 이름 ...] [--theta 300]   |   python sandbox.py --list (문서·트리 목록)
"""
import argparse
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree"):
    sys.path.insert(0, str(ROOT / p))
sys.setrecursionlimit(100000)
import cands as K  # noqa: E402
import improve as IM  # noqa: E402
import nohead as N  # noqa: E402
import phase12 as P12  # noqa: E402
import phase2 as P2  # noqa: E402

OUT = HERE / "out/sandbox"


def load():
    from bench import data as D
    docs0, _ = D.load("hicbench")
    texts, _, units = pickle.loads((P2.CACHE / "p2_hicbench_nohead.pkl").read_bytes())
    want = [l.strip() for l in (HERE / "sandbox_docs.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]
    dev = [d for d in sorted(units)[::6][:20] if units[d][0]]
    docs = []
    for w in want:
        m = [d for d in units if d.startswith(w) and units[d][0]]
        if not m:
            print(f"[경고] 문서 '{w}'를 찾지 못함"); continue
        if m[0] not in dev:
            print(f"[주의] {m[0][:40]}는 평가용 문서입니다. 평가 문서를 보며 알고리즘을 고치면 결과가 부풀려집니다.")
        docs.append(m[0])
    return docs0, texts, units, docs


def heads_of(doc0, us):
    _, g = N.strip_heads(doc0); st = {u["main"][0]: i for i, u in enumerate(us)}
    return {st[a]: l for a, _, l in g if a in st}


def first_line(t, n=60):
    s = " ".join(t.strip().split()); return (s[:n] + "…") if len(s) > n else s


def draw(t, us, tk, tn, root, hd):
    cs = np.concatenate([[0], np.cumsum(tk)]); lines = []
    def txt(lo, hi):
        return t[us[lo]["main"][0]:us[hi]["main"][1]]
    def rec(v, pre, last, top):
        nd = tn[v]; lo, hi = nd["lo"], nd["hi"]; size = int(cs[hi + 1] - cs[lo])
        inner = [h for h in hd if lo < h <= hi]
        mark = "✔제목에서 시작 " if lo in hd else ""
        if nd["kids"]:
            info = f"[칸 {size:,}토큰, 잎 {sum(1 for _ in leaves(v))}개] {mark}"
        else:
            info = f"(잎 {size}토큰) {mark}" + (f"⚠절 경계 {len(inner)}개 품음: " + " / ".join(f"L{hd[h]} {first_line(t[us[h]['main'][0]:us[h]['main'][1]], 25)}" for h in inner[:2]) + " | " if inner else "")
        branch = "" if top else ("└─ " if last else "├─ ")
        lines.append(pre + branch + info + "「" + first_line(txt(lo, hi)) + "」")
        kids = nd["kids"]; npre = pre + ("" if top else ("   " if last else "│  "))
        for i, k in enumerate(kids):
            rec(k, npre, i == len(kids) - 1, False)
    def leaves(v):
        if not tn[v]["kids"]:
            yield v; return
        for k in tn[v]["kids"]:
            yield from leaves(k)
    rec(root, "", True, True)
    return lines


def gold_toc(t, us, tk, hd):
    cs = np.concatenate([[0], np.cumsum(tk)]); hs = sorted(hd); out = []
    for i, h in enumerate(hs):
        e = next((x for x in hs[i + 1:] if hd[x] <= hd[h]), len(us))
        out.append(f"{'  ' * (hd[h] - 1)}L{hd[h]} {first_line(t[us[h]['main'][0]:us[h]['main'][1]], 50)}  ({int(cs[e] - cs[h]):,}토큰)")
    return out


def hichunk_view(d, t):
    recs = {json.loads(l)["doc"]: json.loads(l) for l in open(ROOT / "experiments/hichunk/out/splits_hicbench.jsonl")}
    s = [[c, int(l)] for c, l in recs[d]["splits"] if c.strip()]
    return [f"{'  ' * (l - 1)}L{l} [{len(c) // 4}토큰 남짓] 「{first_line(c)}」" for c, l in s], len(s)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("trees", nargs="*", default=["base"]); ap.add_argument("--theta", type=float, default=300); ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        _, _, units = pickle.loads((P2.CACHE / "p2_hicbench_nohead.pkl").read_bytes())
        print("HiCBench 개발용 20편(sandbox_docs.txt에 앞부분을 적어 쓰기):")
        for d in [d for d in sorted(units)[::6][:20] if units[d][0]]:
            print(f"  {d}   ({sum(u['tok'] for u in units[d][0]):,}토큰)")
        print("트리 이름(improve.py TREES):", ", ".join(IM.TREES)); return
    docs0, texts, units, docs = load()
    memo = None
    if any(IM.TREES.get(x, {}).get("ctx") for x in a.trees):
        from common.models import load_embedder, make_encode
        from rag import chunks as C
        memo = C.memo_encode(make_encode(load_embedder()))
    summary = {}
    for name in a.trees:
        if name not in IM.TREES:
            print(f"[오류] 트리 '{name}'가 improve.py TREES에 없습니다."); continue
        opt = IM.TREES[name]; (OUT / name).mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(0)
        for d in docs:
            us = units[d][0]; V0 = units[d][1].astype(np.float64); tk = np.array([u["tok"] for u in us]); t = texts[d]
            S, V, ex = IM.prep_doc(us, V0, tk, opt, memo)
            nodes, root = IM.build_v(S, V, tk, a.theta, opt, ex); lv, inner = K.cut(nodes, root, tk, 0)
            tn, r = IM.to_tree(lv, inner, len(us)); hd = heads_of(docs0[d], us)
            at, ious, lm, sz = IM.proxies(us, tk, lv, inner, P12.gold_info(docs0[d], us), rng)
            mix = np.mean([any(lo < h <= hi for h in hd) for lo, hi in lv])
            summary[(name, d)] = (len(lv), float(np.mean(sz)), 100 * at, 100 * np.mean(np.array(ious) >= 0.8) if ious else float("nan"), 100 * mix, lm)
            L = [f"문서 {d}", f"트리 {name} {opt}, θ {a.theta:.0f}", "", "== 실제 목차(지운 제목) ==", *gold_toc(t, us, tk, hd), "",
                 "== 우리 트리 == (✔ = 실제 제목 줄에서 시작, ⚠ = 잎 안에 다른 절의 제목이 들어 있음)", *draw(t, us, tk, tn, r, hd)]
            (OUT / name / f"{d[:40]}.txt").write_text("\n".join(L), encoding="utf-8")
    (OUT / "hichunk").mkdir(parents=True, exist_ok=True)
    for d in docs:
        v, n = hichunk_view(d, texts[d]); (OUT / "hichunk" / f"{d[:40]}.txt").write_text(f"문서 {d}\nHiChunk(LLM) 조각 {n}개, L = 단계\n\n" + "\n".join(v), encoding="utf-8")
    print("\n| 트리 | 문서 | 잎 수 | 잎 평균 | 제목 줄=잎 시작 | 절 IoU≥0.8 | 절 경계 품은 잎 | 계층 일치 |")
    print("|---|---|---|---|---|---|---|---|")
    for name in a.trees:
        rows = [v for (n, d), v in summary.items() if n == name]
        for (n, d), v in summary.items():
            if n == name:
                print(f"| {n} | {d[:22]} | {v[0]} | {v[1]:.0f} | {v[2]:.0f}% | {v[3]:.0f}% | {v[4]:.0f}% | {v[5]:.1f} |")
        if rows:
            m = np.nanmean(np.array(rows), 0); print(f"| **{name} 평균** | | {m[0]:.0f} | {m[1]:.0f} | **{m[2]:.0f}%** | **{m[3]:.0f}%** | **{m[4]:.0f}%** | {m[5]:.1f} |")
    print(f"\n트리 그림: {OUT}/<트리>/<문서>.txt   HiChunk 참고: {OUT}/hichunk/<문서>.txt")


if __name__ == "__main__":
    main()
