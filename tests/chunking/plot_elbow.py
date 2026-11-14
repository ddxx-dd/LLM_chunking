"""제목 트리 Ward의 λ 곡선(팔꿈치) 그림 → results/tree_ward/elbow.png (2026-11-11).

  .venv311/bin/python tests/chunking/plot_elbow.py
윗줄: 데이터셋마다 (청크 수 K, 총 SSE)를 0~1로 정규화한 곡선과 Kneedle 직선, 팔꿈치 점.
아랫줄(격자 결과가 있으면): λ별 개발 질문 근거 재현율@2,048, 팔꿈치 λ 표시. 두 지표는 다른 축이라 따로 그린다(이중 축 금지).
서버에 한글 글꼴이 없어 그림 글자는 영어(전역 글꼴 설치는 서버 환경 변경이라 하지 않음).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TW = ROOT / "tests/chunking/out/tw"
OUT = ROOT / "results/tree_ward"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
S1, S2 = "#2a78d6", "#eb6834"          # 참조 팔레트 1·2번(파랑, 주황)
NAMES = {"vectara": "vectara (paper PDF)", "docx_corpus": "docx", "allganize": "allganize (Korean PDF)"}


def budget_by_lam():
    p = ROOT / "tests/rag/out/budget/tree_ward.json"
    out = {}
    if p.exists():
        for r in json.loads(p.read_text()):
            if not r["header"]:
                t = r["tune"]; out.setdefault(r["dataset"], []).append((r["lam"], (t["evrec_top5"] + t["evrec_2048"] + t["evrec_4096"]) / 3, r["mean"]))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dss = [d for d in NAMES if (TW / f"curve_{d}_t1024.json").exists()]
    dev = budget_by_lam()
    rows = 2 if any(len(dev.get(d, [])) >= 3 for d in dss) else 1
    fig, axes = plt.subplots(rows, len(dss), figsize=(4.4 * len(dss), 3.9 * rows), facecolor=SURF, squeeze=False)
    for c, d in enumerate(dss):
        cur = json.loads((TW / f"curve_{d}_t1024.json").read_text())
        pts, kl = cur["points"], cur["knee_lam"]
        K = np.array([p["K"] for p in pts], float); E = np.array([p["SSE"] for p in pts], float)
        x = (K - K.min()) / (K.max() - K.min()); y = (E - E.min()) / (E.max() - E.min())
        o = np.argsort(x)
        ax = axes[0][c]; ax.set_facecolor(SURF)
        ax.plot([x[o][0], x[o][-1]], [y[o][0], y[o][-1]], color=INK2, lw=1, ls=(0, (4, 3)))
        ax.plot(x[o], y[o], color=S1, lw=2, marker="o", ms=4, zorder=3)
        k = next(i for i, p in enumerate(pts) if p["lam"] == kl)
        ax.scatter([x[k]], [y[k]], s=90, color=S2, edgecolor=SURF, linewidth=2, zorder=4)
        ax.annotate(f"elbow  λ = {kl:.1f}\nmean {pts[k]['mean_tokens']:.0f} tokens, {pts[k]['K']:,} chunks",
                    (x[k], y[k]), xytext=(12, 10), textcoords="offset points", color=INK, fontsize=9)
        ax.set_title(NAMES[d], color=INK, fontsize=11, loc="left")
        ax.set_xlabel("number of chunks K (normalized)", color=INK2, fontsize=9)
        ax.set_ylabel("total within-chunk SSE (normalized)", color=INK2, fontsize=9)
        _style(ax)
        if rows == 2:
            ax2 = axes[1][c]; ax2.set_facecolor(SURF)
            xs = sorted(dev.get(d, []))
            if xs:
                lam = [a for a, _, _ in xs]; v = [b for _, b, _ in xs]
                ax2.plot(lam, v, color=S1, lw=2, marker="o", ms=5, zorder=3)
                ax2.set_xscale("log")
                ax2.axvline(kl, color=S2, lw=1.5, ls=(0, (4, 3)))
                ax2.text(kl, min(v), "  elbow", color=INK2, fontsize=9, va="bottom")
                b = int(np.argmax(v))
                ax2.annotate(f"best dev  λ = {lam[b]:.1f}\n({xs[b][2]:.0f} tokens)", (lam[b], v[b]), xytext=(8, -28),
                             textcoords="offset points", color=INK, fontsize=9)
            ax2.set_xlabel("λ (log scale)", color=INK2, fontsize=9)
            ax2.set_ylabel("dev score: mean of recall@top5, @2048, @4096", color=INK2, fontsize=9)
            _style(ax2)
    fig.suptitle("Tree-Ward chunker: automatic λ by the elbow of the K–SSE curve", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "elbow.png", dpi=150, facecolor=SURF)
    print("저장", OUT / "elbow.png")


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


if __name__ == "__main__":
    main()
