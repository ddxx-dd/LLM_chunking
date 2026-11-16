"""질문 시점 청커(올라가기) δ·ε 튜닝 그림 → results/climb/tune.png (2026-11-13).
입력 experiments/rag/out/climb/tune_<데이터셋>_<ours|struct>.json(experiments/rag/climb_exp.py tune 결과). 있는 것만 그린다(다시 돌리면 갱신).
칸 = 개발 질문 점수 ×100 = 평균(근거 MRR@10, 예산 재현율 @1k·@2k·@4k). 행 δ, 열 ε, 고른 칸은 테두리, 제목에 정적(올라가기 없음) 점수.
윗줄 = 5번(우리 Ward 잎), 아랫줄 = 6번(struct 잎). 서버에 한글 글꼴이 없어 그림 글자는 영어.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "experiments/rag/out/climb", ROOT / "results/climb"
INK, INK2, SURF, ACC = "#0b0b0b", "#52514e", "#fcfcfb", "#eb6834"
CMAP = LinearSegmentedColormap.from_list("blue", ["#eef4fc", "#9cc3f1", "#2a78d6", "#123f78"])
DS = {"qasper": "Qasper", "docx_corpus": "docx", "vectara": "vectara"}
LEAVES = {"ours": "5: ours (Ward leaves) + climb", "struct": "6: struct leaves + climb"}


def main():
    cols = [d for d in DS if any((SRC / f"tune_{d}_{l}.json").exists() for l in LEAVES)]
    fig, axes = plt.subplots(2, len(cols), figsize=(4.2 * len(cols), 7.4), facecolor=SURF, squeeze=False)
    for c, d in enumerate(cols):
        for r, lv in enumerate(LEAVES):
            ax = axes[r][c]; ax.set_facecolor(SURF)
            p = SRC / f"tune_{d}_{lv}.json"
            if not p.exists():
                ax.axis("off"); ax.text(0.5, 0.5, "running…", ha="center", va="center", color=INK2, transform=ax.transAxes); continue
            t = json.loads(p.read_text())
            ds_ = sorted({g["delta"] for g in t["grid"]}); es = sorted({g["eps"] for g in t["grid"]})
            Z = np.full((len(ds_), len(es)), np.nan)
            for g in t["grid"]:
                Z[ds_.index(g["delta"]), es.index(g["eps"])] = 100 * g["score"]
            im = ax.imshow(Z, cmap=CMAP, aspect="auto", origin="lower")
            mid = (np.nanmin(Z) + np.nanmax(Z)) / 2
            for i in range(len(ds_)):
                for j in range(len(es)):
                    ax.text(j, i, f"{Z[i, j]:.1f}", ha="center", va="center", fontsize=9, color="white" if Z[i, j] > mid else INK)
            bi, bj = ds_.index(t["best"]["delta"]), es.index(t["best"]["eps"])
            ax.add_patch(plt.Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False, ec=ACC, lw=2.5))
            ax.set_xticks(range(len(es)), [f"{e:g}" for e in es]); ax.set_yticks(range(len(ds_)), [f"{x:g}" for x in ds_])
            ax.set_xlabel("ε (must beat next leaf by)", color=INK2, fontsize=9); ax.set_ylabel("δ (allowed drop from leaf)", color=INK2, fontsize=9)
            ax.tick_params(colors=INK2, labelsize=8)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(f"{DS[d]} — {LEAVES[lv]}\nstatic {100 * t['static_score']:.1f} → best {100 * t['best']['score']:.1f} "
                         f"(δ={t['best']['delta']:g}, ε={t['best']['eps']:g})", fontsize=9.5, color=INK, loc="left")
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.outline.set_visible(False); cb.ax.tick_params(colors=INK2, labelsize=7)
    fig.suptitle("Query-time climb tuning on dev questions — score ×100 = mean(evidence MRR@10, recall@1k, @2k, @4k); orange box = chosen",
                 fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "tune.png", dpi=150, facecolor=SURF)
    print(OUT / "tune.png")


if __name__ == "__main__":
    main()
