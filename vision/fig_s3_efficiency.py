"""Supplementary Fig. S3 - views needed to reach the target, redrawn for five strategies and
both cohorts from _throughput5.csv (the published version covered four strategies, laboratory
only, and predates the target-aware control).

Run:  .venv/Scripts/python.exe -m vision.fig_s3_efficiency
Out:  data/ablation/s3_efficiency.png / .pdf
"""
from __future__ import annotations
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from vision import figstyle

ABL = Path("data/ablation")
STRATS = [
    ("passive", "Passive", "#4d4d4d"),
    ("random", "Random", "#d55e00"),
    ("coverage", "Coverage-NBV", "#009e73"),
    ("parallax", "Max-parallax", "#cc79a7"),
    ("uncertainty", "Uncertainty (ours)", "#0072b2"),
]
COHORTS = [("laboratory", "Laboratory"), ("greenhouse", "Greenhouse")]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figstyle.apply(base=16)

    rows = list(csv.DictReader(open(ABL / "_throughput5.csv", encoding="utf-8-sig")))
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0), sharey=True)
    for ax, (ckey, clab) in zip(axes, COHORTS):
        data = []
        for key, lab, col in STRATS:
            sub = [r for r in rows if r["cohort"] == ckey and r["strategy"] == key
                   and r["reached"] == "True"]
            data.append((lab, col, [int(r["n_views"]) for r in sub],
                         100 * len(sub) / max(1, len([r for r in rows
                                                      if r["cohort"] == ckey
                                                      and r["strategy"] == key]))))
        bp = ax.boxplot([d[2] for d in data], patch_artist=True, widths=0.55,
                        medianprops=dict(color="black", lw=1.8), showfliers=False)
        for patch, (lab, col, vals, pct) in zip(bp["boxes"], data):
            patch.set_facecolor(col); patch.set_alpha(0.55); patch.set_edgecolor("black")
        for i, (lab, col, vals, pct) in enumerate(data, 1):
            ax.scatter(np.random.default_rng(0).normal(i, 0.055, len(vals)), vals,
                       s=13, color=col, edgecolor="black", linewidth=0.35, zorder=4, alpha=0.85)
            ax.annotate(f"{np.mean(vals):.1f}\n({pct:.0f}%)", xy=(i, 0.5),
                        ha="center", va="bottom", fontsize=11.5, fontweight="bold")
        ax.set_xticks(range(1, len(STRATS) + 1))
        ax.set_xticklabels([d[0] for d in data], rotation=22, ha="right", fontsize=12)
        ax.set_title(clab, fontweight="bold")
    axes[0].set_ylabel("Views to reach a 5 mm interval")
    fig.tight_layout(w_pad=1.6)
    for ext in ("png", "pdf"):
        fig.savefig(str(ABL / f"s3_efficiency.{ext}"), bbox_inches="tight", dpi=600)
    plt.close(fig)
    print(f"wrote {ABL/'s3_efficiency.png'} (+ .pdf)")
    print("annotation under each box = mean views (share of petioles reaching the target)")


if __name__ == "__main__":
    main()
