"""Fig 1 — GRAPHICAL ABSTRACT / whole-paper pipeline: Problem -> Method -> Result ->
Application, in one banner. Embeds thumbnails of the real result figures.

Run:  .venv/Scripts/python.exe -m vision.fig_abstract
"""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Ellipse
import numpy as np

from vision import figstyle

ABL = Path("data/ablation")


def _panel(fig, x, w, color, tag, title):
    """Rounded panel with a coloured header; returns (body-axes bounds)."""
    ax = fig.add_axes([x, 0.08, w, 0.84]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.96, boxstyle="round,pad=0.02,rounding_size=0.04",
                 facecolor="white", edgecolor=color, lw=1.6, mutation_aspect=0.5))
    ax.add_patch(FancyBboxPatch((0.02, 0.82), 0.96, 0.16, boxstyle="round,pad=0.02,rounding_size=0.04",
                 facecolor=color, edgecolor=color, lw=1, mutation_aspect=0.5))
    ax.text(0.5, 0.895, tag, ha="center", va="center", fontsize=11, color="white", fontweight="bold")
    ax.text(0.5, 0.78, title, ha="center", va="top", fontsize=12.5, color=color, fontweight="bold")
    return ax


def _bullets(ax, lines, y0=0.66, size=11.0):
    for i, t in enumerate(lines):
        ax.text(0.07, y0 - i * 0.12, t, ha="left", va="top", fontsize=size, color="#222")


def _thumb(fig, x, y, w, h, png):
    a = fig.add_axes([x, y, w, h]); a.axis("off")
    try:
        a.imshow(plt.imread(str(ABL / png)))
    except Exception:
        pass
    return a


def build():
    figstyle.apply(base=13)
    NAVY, BRICK, GREEN, OCHRE = figstyle.NAVY, figstyle.BRICK, figstyle.GREEN, figstyle.OCHRE
    fig = plt.figure(figsize=(13.4, 4.5))
    fig.text(0.5, 0.965, "Depth-free active-viewpoint measurement of strawberry petiole length",
             ha="center", fontsize=14.5, fontweight="bold", color=NAVY)

    xs = [0.015, 0.263, 0.511, 0.759]; w = 0.226
    # 1 PROBLEM
    a = _panel(fig, xs[0], w, BRICK, "PROBLEM", "Why it is hard")
    _bullets(a, ["• Petiole length = etiolation marker", "• Manual caliper: slow, contact,",
                 "   hard to track over time", "• Depth sensor dies on thin organs",
                 "• Fixed camera: crown occluded"])
    a.plot([0.15, 0.62], [0.15, 0.15], color=GREEN, lw=3)          # petiole
    a.plot([0.15, 0.15], [0.09, 0.21], color="#888", lw=2); a.plot([0.62, 0.62], [0.09, 0.21], color="#888", lw=2)
    a.text(0.70, 0.15, "?", fontsize=15, color=BRICK, va="center", fontweight="bold")

    # 2 METHOD
    a = _panel(fig, xs[1], w, NAVY, "METHOD", "Active-viewpoint metrology")
    _bullets(a, ["• Robot multi-view RGB (no depth)", "• Ray intersection $\\rightarrow$ 3D $\\rightarrow$ length $L$",
                 "• Propagate length CI", "• Select view minimizing Var[$L$]"], y0=0.66)
    J = (0.5, 0.20)
    for cx, cy in [(0.18, 0.32), (0.5, 0.40), (0.82, 0.30)]:
        a.add_patch(Polygon([[cx-0.04, cy-0.03], [cx+0.04, cy-0.03], [cx, cy+0.05]], closed=True,
                    facecolor="#9aa7b3", edgecolor="white", lw=0.5))
        a.plot([cx, J[0]], [cy, J[1]], ls=(0, (2, 2)), color="#b9c2cb", lw=0.8)
    a.add_patch(Ellipse(J, 0.14, 0.07, facecolor=NAVY, alpha=0.25, edgecolor=NAVY, lw=1))
    a.scatter(*J, s=28, color=BRICK, zorder=5)

    # 3 RESULT
    a = _panel(fig, xs[2], w, GREEN, "RESULT", "Accurate + beats prior")
    a.text(0.07, 0.66, "• Matches caliper: MAE 4.1 mm, r 0.99", fontsize=11, color="#222", va="top")
    a.text(0.07, 0.545, "• Var[$L$] view beats coverage-NBV", fontsize=11, color="#222", va="top")
    a.text(0.11, 0.45, "measurable 90 vs 45% · CI −48%", fontsize=10, color=GREEN, va="top")
    _thumb(fig, xs[2] + 0.028, 0.10, w - 0.056, 0.30, "ablation_paired.png")

    # 4 APPLICATION
    a = _panel(fig, xs[3], w, OCHRE, "APPLICATION", "Etiolation + full autonomy")
    a.text(0.07, 0.66, "• Etiolation readout AUC 0.98", fontsize=11, color="#222", va="top")
    a.text(0.07, 0.545, "• Fully autonomous: 5.7 mm", fontsize=11, color="#222", va="top")
    a.text(0.11, 0.45, "= manual parity, no clicks", fontsize=10, color=OCHRE, va="top")
    _thumb(fig, xs[3] + 0.028, 0.10, w - 0.056, 0.30, "etiolation.png")

    # arrows between panels
    for i in range(3):
        xa = xs[i] + w + 0.004; xb = xs[i + 1] - 0.004
        fig.add_artist(FancyArrowPatch((xa, 0.5), (xb, 0.5), transform=fig.transFigure,
                       arrowstyle="-|>", mutation_scale=16, color="#666", lw=1.6))
    fig.savefig(str(ABL / "fig_abstract.png"), bbox_inches="tight", dpi=200)
    fig.savefig(str(ABL / "fig_abstract.pdf"), bbox_inches="tight"); plt.close(fig)
    print("wrote fig_abstract.png/.pdf")


if __name__ == "__main__":
    build()
