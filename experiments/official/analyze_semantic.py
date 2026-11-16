"""HiCBench에서 우리 최종안이 크기 맞춘 semantic에 지는 이유 분석(tests 전용, 2026-11-16).

1) 질문별 승패(예산 1,024·2,048): final 대 semantic의 ERec 차이 분포, T1/T2, 근거 길이별.
2) 경계: 근거 문장(정규화)이 청크 하나 안에 온전히 들어가는 글자 비율 — semantic / 우리 잎(ours) / struct.
3) 검색: 근거를 온전히 담은 청크 중 가장 높은 순위, 그 앞 청크들의 누적 Llama 토큰(= 그 근거를 담으려면 필요한 예산).
4) 크기 분포: 청크 토큰 중앙값·분위.
결과 experiments/official/out/chunkers/analysis_semantic.md
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "src"))
import hichunk_official as H  # noqa: E402
import official_chunkers as O  # noqa: E402
import official_eval as OE  # noqa: E402

OUTD = O.OUT


def load_ctx(name, B):
    """질문별 ERec(파일 순서 = 질문 순서). HiCBench의 index 필드는 중복(1,200문항에 고유 659)이라 열쇠로 쓰지 않는다."""
    return [r["erec"] for r in map(json.loads, open(OUTD / f"ctx_{name}_HiCBench_{B}.jsonl"))]


def main():
    import torch
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    data = OE.build_data()
    docs, qas = data["HiCBench"]
    L = ["# HiCBench: 우리 최종안 대 크기 맞춤 semantic 분석\n"]
    # 1) 승패
    for B in (1024, 2048, 4096):
        f, s = load_ctx("final", B), load_ctx("semantic", B)
        d = np.array(f) - np.array(s)
        L.append(f"## 예산 {B}: final − semantic 질문별 ERec 차이\n")
        L.append(f"- 평균 {100 * d.mean():+.1f}, final 승 {int((d > 1e-9).sum())}, 같음 {int((abs(d) <= 1e-9).sum())}, semantic 승 {int((d < -1e-9).sum())}")
        evl = np.array([sum(len(e) for e in q["evidences"]) for q in qas]); nev = np.array([len(q["evidences"]) for q in qas])
        for lab, sel in (("근거 총길이 하위 1/3", evl <= np.percentile(evl, 33)), ("중간 1/3", (evl > np.percentile(evl, 33)) & (evl <= np.percentile(evl, 67))),
                         ("상위 1/3", evl > np.percentile(evl, 67)), ("근거 문장 1~2개", nev <= 2), ("근거 문장 3~5개", (nev >= 3) & (nev <= 5)), ("근거 문장 6개 이상", nev >= 6)):
            L.append(f"- {lab}({int(sel.sum())}문항): 차이 {100 * d[sel].mean():+.1f}")
        L.append("")
    # 2)·3) 청크 다시 만들기
    cx = O.Ctx()
    srecs = {d: O.srec_of(t) for d, t in docs.items()}
    sizes = json.loads((OUTD / "sizes.json").read_text())["HiCBench"]
    ch = {"semantic": O.chunk_docs(cx, "semantic", sizes["semantic"][0], docs, srecs),
          "ours": O.chunk_docs(cx, "ours", None, docs, srecs),
          "struct": O.chunk_docs(cx, "struct", sizes["struct"][0], docs, srecs)}
    Q = cx.lmemo([q["input"].lower() for q in qas])
    L.append("## 청크 크기(bge 토큰)\n\n| 청커 | 개수 | 평균 | 중앙값 | 10% | 90% | 최대 |\n|---|---|---|---|---|---|---|")
    for n, c in ch.items():
        t = np.array(cx.count([x["text"] for cs in c.values() for x in cs]))
        L.append(f"| {n} | {len(t):,} | {t.mean():.0f} | {np.median(t):.0f} | {np.percentile(t, 10):.0f} | {np.percentile(t, 90):.0f} | {t.max():,} |")
    L.append("\n## 근거가 청크 하나에 온전히 들어가는지 · 담는 데 필요한 예산\n")
    L.append("| 청커 | 근거 글자 중 한 청크에 온전히 | 그중 1,024 안에 담김 | 2,048 안 | 4,096 안 | 근거별 첫 포함 청크 순위 중앙값 |\n|---|---|---|---|---|---|")
    for n, c in ch.items():
        normc = {d: [H.normalize_answer(x["text"]) for x in cs] for d, cs in c.items()}
        ltok = {d: cx.llama_count([x["text"] for x in cs]) for d, cs in c.items()}
        flat = [(d, i) for d in sorted(c) for i in range(len(c[d]))]
        V = cx.lmemo([c[d][i]["text"].lower() for d, i in flat]); pos = {}
        for k, (d, i) in enumerate(flat):
            pos.setdefault(d, []).append(k)
        tot = fit = 0.0; inb = {1024: 0.0, 2048: 0.0, 4096: 0.0}; ranks = []
        for qi, q in enumerate(qas):
            d = q["_id"]; ks = pos[d]
            order = list(np.argsort(-(V[ks] @ Q[qi]), kind="stable"))
            rank_of = {int(j): r for r, j in enumerate(order)}
            cum = np.cumsum([0] + [ltok[d][int(j)] + 2 for j in order])   # 앞 청크들 토큰(+ '\n\n')
            for e in q["evidences"]:
                ne = H.normalize_answer(e.lstrip('# ').replace('. ', '.'))
                w = len(e); tot += w
                hits = [i for i, t in enumerate(normc[d]) if ne and ne in t]
                if not hits:
                    continue
                fit += w
                r = min(rank_of[i] for i in hits); ranks.append(r + 1)
                need = cum[r] + ltok[d][order[r]]
                for B in inb:
                    inb[B] += w * (need <= B)
        L.append(f"| {n} | {100 * fit / tot:.1f}% | {100 * inb[1024] / tot:.1f}% | {100 * inb[2048] / tot:.1f}% | {100 * inb[4096] / tot:.1f}% | {np.median(ranks):.0f} |")
    (OUTD / "analysis_semantic.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
