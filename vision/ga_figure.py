# -*- coding: utf-8 -*-
"""GRAPHICAL ABSTRACT (Figure 1) — composite, hybrid layout.
A clean left-to-right 4-stage story (Problem -> Method -> Result -> Application) with colour-
coded header bands, minimal text, and the THREE real-data charts (ga_method / ga_result /
ga_etiol) embedded as the key visuals. Elsevier ratio ~2.5:1, colourblind-safe Okabe-Ito,
Times New Roman. Produces the paper PNG/PDF; a matching editable PPTX is built by ga_pptx.py.

Run:  .venv/Scripts/python.exe -m vision.ga_figure
"""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Ellipse
import matplotlib.image as mpimg

from vision import figstyle

ABL = Path("data/ablation")

# stage accent colours (Okabe-Ito)
C_PROB, C_METH, C_RES, C_APP = figstyle.BRICK, figstyle.NAVY, figstyle.GREEN, figstyle.OCHRE
INK = "#1a1a1a"

STAGES = [
    ("1", "PROBLEM", C_PROB, "Petiole length is a growth cue —\nbut it is occluded and depth fails"),
    ("2", "METHOD", C_METH, "Robot multi-view, depth-free;\npick the view that minimizes Var[L]"),
    ("3", "RESULT", C_RES, "Matches caliper (lab + greenhouse);\nuncertainty views beat coverage-NBV"),
    ("4", "APPLICATION", C_APP, "Tracks etiolation, runs autonomously\n(no clicks, manual parity)"),
]
FOOT = ["depth sensor dies on thin organs", "Var[L] objective, not coverage",
        "35 plants · MAE 2.6–4.1 mm", "AUC 0.97   ·   auto 5.7 mm"]
CHART = [None, "ga_acquire.png", "ga_result.png", "ga_etiol.png"]  # Method = real greenhouse acquisition photo


def _rrect(fig, x, y, w, h, fc, ec="none", lw=0, rad=0.012, z=1, alpha=1.0):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rad}",
                       transform=fig.transFigure, fc=fc, ec=ec, lw=lw, zorder=z, alpha=alpha,
                       mutation_aspect=0.55)
    fig.patches.append(p); return p


def _problem_icon(ax):
    """Small schematic: a petiole whose junction is hidden by a leaf; depth ✗."""
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.plot([0.42, 0.30], [0.16, 0.74], color="#4a7c2f", lw=6, solid_capstyle="round", zorder=2)
    ax.scatter(0.42, 0.16, s=150, color=C_RES, edgecolor="white", lw=1.5, zorder=3)       # crown
    ax.scatter(0.30, 0.74, s=160, color=C_PROB, edgecolor="white", lw=1.5, zorder=3)       # junction
    ax.add_patch(Ellipse((0.36, 0.72), 0.52, 0.34, angle=-18, fc=C_RES, alpha=0.42,
                         ec="#3f6d2a", lw=1.5, zorder=4))                                   # occluding leaf
    ax.text(0.30, 0.735, "?", ha="center", va="center", fontsize=22, fontweight="bold",
            color="white", zorder=5)
    ax.text(0.80, 0.30, "no\ndepth", ha="center", va="center", fontsize=14, fontweight="bold",
            color=C_PROB, zorder=6,
            bbox=dict(boxstyle="round,pad=0.32", fc="white", ec=C_PROB, lw=1.8))
    ax.annotate("occluded\njunction", (0.30, 0.74), xytext=(0.10, 0.30), fontsize=12.5,
                color=INK, ha="center", va="center",
                arrowprops=dict(arrowstyle="-|>", color="#666", lw=1.6))


def build():
    figstyle.apply(base=15)
    fig = plt.figure(figsize=(13.0, 5.2))            # ~2.5:1

    # ---- title band ----
    _rrect(fig, 0.0, 0.90, 1.0, 0.10, "#0b3d63", z=1)
    fig.text(0.5, 0.95, "Depth-free active-viewpoint measurement of strawberry petiole length",
             ha="center", va="center", fontsize=19, fontweight="bold", color="white")

    x0, w, gap = 0.018, 0.234, 0.0067
    body_y, body_h = 0.085, 0.60
    for i, (num, name, col, sub) in enumerate(STAGES):
        x = x0 + i * (w + gap)
        # header strip
        _rrect(fig, x, 0.775, w, 0.105, col, z=2)
        fig.text(x + 0.052, 0.828, name, ha="left", va="center", fontsize=15.5,
                 fontweight="bold", color="white", zorder=4)
        cc = Circle((x + 0.028, 0.828), 0.019, transform=fig.transFigure, fc="white", zorder=4)
        fig.patches.append(cc)
        fig.text(x + 0.028, 0.826, num, ha="center", va="center", fontsize=13,
                 fontweight="bold", color=col, zorder=5)
        # one-line subtitle
        fig.text(x + w / 2, 0.735, sub, ha="center", va="center", fontsize=11.8, color=INK, zorder=3)
        # panel body background
        _rrect(fig, x, body_y - 0.01, w, body_h + 0.075, "#f6f7f9", ec="#e2e5e9", lw=1.0, z=1)
        # chart / icon  (zorder above the panel-background figure patch)
        ax = fig.add_axes([x + 0.006, body_y + 0.045, w - 0.012, body_h - 0.02])
        ax.set_zorder(6); ax.patch.set_alpha(0)
        if CHART[i] is None:
            _problem_icon(ax)
        else:
            ax.imshow(mpimg.imread(str(ABL / CHART[i]))); ax.axis("off")
        # footer key number
        _rrect(fig, x + 0.012, body_y - 0.006, w - 0.024, 0.052, col, z=3, alpha=0.14)
        fig.text(x + w / 2, body_y + 0.020, FOOT[i], ha="center", va="center", fontsize=11.5,
                 fontweight="bold", color=col, zorder=4)
        # chevron arrow to next stage
        if i < 3:
            ax_ar = fig.add_axes([x + w - 0.004, 0.40, gap + 0.008, 0.14]); ax_ar.axis("off")
            ax_ar.set_zorder(7); ax_ar.patch.set_alpha(0)
            ax_ar.set_xlim(0, 1); ax_ar.set_ylim(0, 1)
            ax_ar.add_patch(FancyArrowPatch((0.05, 0.5), (0.95, 0.5), arrowstyle="-|>",
                            mutation_scale=20, lw=2.6, color="#8a929b"))

    fig.savefig(str(ABL / "ga_figure.png"), dpi=300)
    fig.savefig(str(ABL / "ga_figure.pdf"))
    plt.close(fig)
    print("wrote ga_figure.png/.pdf")


if __name__ == "__main__":
    build()
