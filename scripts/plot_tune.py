"""λ 튜닝 그림 → results/tree_ward/tune.png (2026-11-12). 윗줄: λ별 개발 질문 근거 MRR@10(제목 트리 Ward)과 struct 값, 고른 λ*.
아랫줄: λ별 평균 청크 크기(다른 단위라 따로, 이중 축 금지). 서버에 한글 글꼴이 없어 그림 글자는 영어.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/tree_ward"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
S1, S2 = "#2a78d6", "#eb6834"
NAMES = {"vectara": "vectara (paper PDF)", "docx_corpus": "docx", "allganize": "allganize (Korean PDF)"}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8); ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_xscale("log")


def main():
    dss = [d for d in NAMES if (OUT / f"tune_{d}.json").exists()]
    fig, axes = plt.subplots(2, len(dss), figsize=(4.6 * len(dss), 7.0), facecolor=SURF, squeeze=False)
    for c, d in enumerate(dss):
        r = json.loads((OUT / f"tune_{d}.json").read_text()); P = r["points"]; best = r["best_lam"]
        lam = [p["lam"] for p in P]; mrr = [p["dev"]["ev_mrr10"] for p in P]
        ax = axes[0][c]; ax.set_facecolor(SURF)
        ax.plot(lam, mrr, color=S1, lw=2, marker="o", ms=4, label="struct + Ward (ours, θ 400)")
        ax.axhline(r["struct_dev"]["ev_mrr10"], color=INK2, lw=1, ls=(0, (2, 2)), label="struct (max 400)")
        ax.axvline(best, color=S2, lw=1.5, ls=(0, (4, 3)))
        bp = next(p for p in P if p["lam"] == best)
        ax.annotate(f"λ* = {best:.1f}\nwins {bp['wins']}/13 vs struct", (best, bp["dev"]["ev_mrr10"]), xytext=(8, -30), textcoords="offset points", color=INK, fontsize=9)
        ax.set_title(f"{NAMES[d]}  (dev {r['struct_dev']['n']} questions)", color=INK, fontsize=11, loc="left")
        ax.set_ylabel("dev evidence MRR@10", color=INK2, fontsize=9); ax.legend(frameon=False, fontsize=8); style(ax)
        ax2 = axes[1][c]; ax2.set_facecolor(SURF)
        ax2.plot(lam, [p["mean"] for p in P], color=S1, lw=2, marker="o", ms=4)
        ax2.axvline(best, color=S2, lw=1.5, ls=(0, (4, 3)))
        ax2.set_xlabel("λ (log scale)", color=INK2, fontsize=9); ax2.set_ylabel("mean chunk tokens", color=INK2, fontsize=9); style(ax2)
    fig.suptitle("Choosing λ on dev questions per dataset (max chunk 400 tokens, same as struct)", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(OUT / "tune.png", dpi=150, facecolor=SURF)
    print("저장", OUT / "tune.png")


if __name__ == "__main__":
    main()
