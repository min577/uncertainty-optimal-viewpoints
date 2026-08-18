"""Compose the lab and greenhouse versions of the method (Fig3) and strategy (Fig4) figures into
single two-cohort figures:
  fig_algorithm_2col : Fig3, lab | greenhouse side-by-side (left/right), tagged (A)/(B).
  fig_strategies_2row: Fig4, lab (top) / greenhouse (bottom), tagged (A)/(B).
Reads the already-rendered PNGs from data/ablation. Run after fig_algorithm(+_greenhouse) and
fig_strategies(+_greenhouse) exist.

Run:  .venv/Scripts/python.exe -m vision.fig_combine_cohorts
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

from vision import figstyle

ABL = Path("data/ablation")
NAVY = figstyle.NAVY


def _tag(fig, x, y, letter, text):
    fig.text(x, y, letter, fontsize=20, fontweight="bold", color="white", va="center", ha="center",
             bbox=dict(boxstyle="circle,pad=0.32", fc=NAVY, ec="white", lw=1.4))
    fig.text(x + 0.028, y, text, fontsize=15, fontweight="bold", color=NAVY, va="center", ha="left")


def strategies_2row():
    # regenerate the two panels WITHOUT their own suptitle/legend, then add one shared set
    from vision import fig_strategies as fs
    fs.build(plant="plant19", pid="3", K=4, out="_strat_lab_bare",
             show_suptitle=False, show_legend=False)
    fs.build(pid="1", K=4, sessdir="data/greenhouse_p5", out="_strat_gh_bare",
             show_suptitle=False, show_legend=False)
    lab = mpimg.imread(str(ABL / "_strat_lab_bare.png"))
    gh = mpimg.imread(str(ABL / "_strat_gh_bare.png"))
    hl, wl = lab.shape[:2]; hg, wg = gh.shape[:2]
    fig = plt.figure(figsize=(11.0, 11.0 * (hl / wl + hg / wg) + 1.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[hl / wl, hg / wg], hspace=0.02,
                          top=0.945, bottom=0.075)
    axA = fig.add_subplot(gs[0]); axA.imshow(lab); axA.axis("off")
    axB = fig.add_subplot(gs[1]); axB.imshow(gh); axB.axis("off")
    fig.suptitle("Which viewpoints each strategy selects, for the same petiole",
                 fontsize=17, fontweight="bold", y=0.985)
    _tag(fig, 0.035, 0.925, "A", "Laboratory (4 of 27 views)")
    _tag(fig, 0.035, 0.475, "B", "Greenhouse (4 of 31 views)")
    from matplotlib.lines import Line2D
    key = [Line2D([0], [0], marker="o", color="w", markerfacecolor="#9aa7b3", markersize=11,
                  label="candidate viewpoint (taught poses)"),
           Line2D([0], [0], color="#4a4a4a", lw=2.4, marker="s", markersize=9,
                  label="selected viewpoint (numbered, in each panel's color)"),
           Line2D([0], [0], color=figstyle.BRICK, lw=3.2, label="petiole (green crown → red junction)"),
           Line2D([0], [0], color="#8a8a8a", lw=1.4, label="CI = 95% length uncertainty (lower = better)")]
    fig.legend(handles=key, loc="lower center", ncol=2, fontsize=12.5, frameon=True,
               framealpha=0.95, bbox_to_anchor=(0.5, 0.008), handlelength=2.0,
               columnspacing=2.2, labelspacing=0.5, borderpad=0.6)
    fig.savefig(str(ABL / "fig_strategies_2row.png"), bbox_inches="tight", dpi=180)
    fig.savefig(str(ABL / "fig_strategies_2row.pdf"), bbox_inches="tight"); plt.close(fig)
    for f in ("_strat_lab_bare", "_strat_gh_bare"):
        for ext in (".png", ".pdf"):
            (ABL / f"{f}{ext}").unlink(missing_ok=True)
    print("wrote fig_strategies_2row.png/.pdf")


def method_2col():
    lab = mpimg.imread(str(ABL / "fig_algorithm.png"))
    gh = mpimg.imread(str(ABL / "fig_algorithm_greenhouse.png"))
    hl, wl = lab.shape[:2]; hg, wg = gh.shape[:2]
    fig = plt.figure(figsize=(14.4, 14.4 / 2 * max(hl / wl, hg / wg) + 0.4))
    gs = fig.add_gridspec(1, 2, wspace=0.03)
    axA = fig.add_subplot(gs[0]); axA.imshow(lab); axA.axis("off")
    axB = fig.add_subplot(gs[1]); axB.imshow(gh); axB.axis("off")
    _tag(fig, 0.03, 0.955, "A", "Laboratory")
    _tag(fig, 0.53, 0.955, "B", "Greenhouse")
    fig.savefig(str(ABL / "fig_algorithm_2col.png"), bbox_inches="tight", dpi=170)
    fig.savefig(str(ABL / "fig_algorithm_2col.pdf"), bbox_inches="tight"); plt.close(fig)
    print("wrote fig_algorithm_2col.png/.pdf")


if __name__ == "__main__":
    method_2col(); strategies_2row()
