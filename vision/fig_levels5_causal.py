"""Figure 5, CAUSAL re-draw (2026-08-27 audit).

fig_levels5.py's "parallax"/"uncertainty" strategies both scored an unvisited candidate from its
REAL click, i.e. with oracle knowledge of what that candidate would show -- not the causal,
forward-projection-only scoring the manuscript describes. This is the same figure, same style,
same reserved aspect ratio, redrawn from parallax_causal/uncertainty_causal (view_selection.
select_uncertainty_causal, ablation_parallax.select_parallax_causal), which never touch a
candidate's real observation. Passive/random/coverage are untouched baselines (no such leak).

Run:  .venv/Scripts/python.exe -m vision.fig_levels5_causal
Out:  data/ablation/levels5_causal.png / .pdf
"""
from __future__ import annotations
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from vision import figstyle
from vision.fig_ablation_forest import ceiling

ABL = Path("data/ablation")
TAU = 5.0
BUDGETS = (2, 3, 4, 5, 6, 7)

COHORTS = [("Laboratory", ABL / "_ablation_detail_dense5_causal.csv"),
           ("Greenhouse", ABL / "_ablation_detail_greenhouse_dense5_causal.csv")]

BLACK, RED = "#000000", "#ff0000"
STRATS = [
    ("passive",             "Passive (taught order)",      BLACK, "s", (0, (6, 3))),
    ("random",              "Random",                      BLACK, "o", (0, (1.5, 2))),
    ("coverage",            "Coverage-NBV",                BLACK, "^", (0, (6, 2, 1.5, 2))),
    ("parallax_causal",     "Max-parallax (target-aware)", BLACK, "v", "solid"),
    ("uncertainty_causal",  "Uncertainty-optimal (ours)",  RED,   "D", "solid"),
]


def _wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * p, 100 * max(0.0, c - h), 100 * min(1.0, c + h)


def levels(path):
    rec = defaultdict(dict)
    for r in csv.DictReader(open(path, encoding="utf-8")):
        ci = float(r["ci_mm"]) if r["ci_mm"] else None
        ok = r["ok"] == "1" and ci is not None and ci <= TAU
        rec[(int(r["budget"]), r["strategy"])][(r["plant"], r["petiole"])] = ok
    keys = sorted({k for d in rec.values() for k in d})
    N = len(keys)
    out = {}
    for s, *_ in STRATS:
        pts = []
        for K in BUDGETS:
            d = rec.get((K, s))
            if not d:
                continue
            k = sum(1 for x in keys if d.get(x))
            p, lo, hi = _wilson(k, N)
            pts.append((K, p, lo, hi, k))
        out[s] = pts
    return out, N


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figstyle.apply(base=17)
    plt.rcParams["savefig.bbox"] = "standard"
    ceil = ceiling(TAU)

    # the .docx reserves aspect 2.41465 (6404610x2652395 EMU) for Figure 5, verified directly
    # from the drawing XML -- NOT the 2.755 the sibling fig_levels5.py docstring claims
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 13.4 / 2.41465), sharey=True)
    for ax, (cname, path) in zip(axes, COHORTS):
        data, N = levels(path)
        c = ceil[cname]
        ax.axhline(c, color="black", lw=1.1, ls=(0, (7, 4)), zorder=2)
        ax.annotate(f"ceiling using all views: {c:.0f}%", xy=(0.985, c),
                    xycoords=("axes fraction", "data"),
                    xytext=(0, 8), textcoords="offset points", ha="right", va="bottom",
                    fontsize=13, color="black", zorder=8,
                    bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.9))
        for key, label, col, mk, ls in STRATS:
            pts = data.get(key) or []
            if not pts:
                continue
            K = [r[0] for r in pts]; y = [r[1] for r in pts]
            lo = [r[1] - r[2] for r in pts]; hi = [r[3] - r[1] for r in pts]
            ours = key == "uncertainty_causal"
            ax.errorbar(K, y, yerr=[lo, hi], color=col, lw=1.8, ls=ls,
                        marker=mk, markersize=11 if ours else 9.5, capsize=3.5,
                        elinewidth=1.0, capthick=1.0,
                        markerfacecolor="white", markeredgecolor=col, markeredgewidth=1.5,
                        zorder=6 if ours else 3, label=label)
        ax.set_title(f"{cname}  ($N={N}$ petioles)", fontweight="bold")
        ax.set_xlabel("View budget", fontweight="bold")
        ax.set_xticks(list(BUDGETS))
        ax.set_ylim(-3, 100)
    axes[0].set_ylabel(f"Petioles measured with\n95% CI $\\leq$ {TAU:.0f} mm (%)",
                       fontweight="bold", linespacing=1.35)
    fig.tight_layout(w_pad=2.4, rect=(0.042, 0.10, 1.0, 0.93))
    handles, labels = axes[0].get_legend_handles_labels()
    lg = fig.legend(handles, labels, loc="lower center", ncol=len(STRATS), fontsize=12.5,
                    frameon=True, handlelength=2.6, columnspacing=1.6, borderpad=0.45,
                    bbox_to_anchor=(0.5, 0.005))
    fr = lg.get_frame()
    fr.set_facecolor("white"); fr.set_edgecolor("black")
    fr.set_linewidth(0.9); fr.set_boxstyle("square", pad=0.4)
    for ax, letter in zip(axes, "ab"):
        bb = ax.get_position()
        fig.text(max(0.004, bb.x0 - (0.075 if letter == "a" else 0.032)), bb.y1 + 0.045,
                 f"({letter})",
                 fontsize=21, fontweight="bold", va="bottom", ha="left", color="black")
    for ext in ("png", "pdf"):
        fig.savefig(str(ABL / f"levels5_causal.{ext}"), bbox_inches=None, dpi=600)
    plt.close(fig)
    print(f"wrote {ABL/'levels5_causal.png'} (+ .pdf)")


if __name__ == "__main__":
    main()
