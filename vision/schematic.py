"""Method-overview schematic for the paper (Fig. 1). Depth-free multi-view petiole
metrology with measurement-uncertainty-optimal active view selection.

Pipeline: drag-teach path + robot multi-view RGB capture → per-view endpoint
(crown/junction) → depth-free triangulation → uncertainty propagation (click+pose+calib
→ length CI) → ★uncertainty-optimal view selection (+ VLM occlusion trigger) → petiole
length L±CI (etiolation marker). Closed loop: selection → next-best view → capture.

Run:  .venv/Scripts/python.exe -m vision.schematic
"""
from __future__ import annotations
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

OUT = Path("data/ablation/method_schematic.png")


def build():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
    from matplotlib import font_manager
    import numpy as np

    from vision import figstyle
    times = "Times New Roman" if any(f.name == "Times New Roman"
                                     for f in font_manager.fontManager.ttflist) else "DejaVu Serif"
    plt.rcParams.update({"font.family": "serif", "font.serif": [times], "mathtext.fontset": "stix"})

    NAVY, ORANGE, GREEN, MAGENTA, GREY = (figstyle.NAVY, figstyle.OCHRE, figstyle.GREEN,
                                          figstyle.BRICK, "#5b6066")
    fig, ax = plt.subplots(figsize=(13.2, 5.4))
    ax.set_xlim(0, 132); ax.set_ylim(0, 54); ax.axis("off")

    stages = [
        ("A", "Robot multi-view\ncapture", "drag-taught path\nRGB, depth-free", NAVY),
        ("B", "Endpoint\nlocalization", "crown + junction\nper view", NAVY),
        ("C", "Depth-free\ntriangulation", "least-squares\nray intersection", GREEN),
        ("D", "Uncertainty\npropagation", "click+pose+calib\n$\\rightarrow$ length CI (MC)", ORANGE),
        ("E", "Uncertainty-optimal\nview selection", r"$\arg\min_{v}\,\mathrm{Var}[L]$"
         "\n+ VLM occlusion", MAGENTA),
        ("F", "Petiole length\n$L \\pm$ CI", "petiole : leaf ratio\netiolation marker", GREY),
    ]
    n = len(stages)
    bw, bh, y0 = 17.5, 15, 30
    gap = (132 - n * bw) / (n + 1)
    xs = [gap + i * (bw + gap) for i in range(n)]

    def box(x, tag, title, sub, color, star=False):
        lw = 2.4 if star else 1.4
        fc = "#f6eaf1" if star else "white"
        ax.add_patch(FancyBboxPatch((x, y0), bw, bh, boxstyle="round,pad=0.5,rounding_size=1.6",
                                    linewidth=lw, edgecolor=color, facecolor=fc, zorder=3))
        ax.text(x + 1.6, y0 + bh - 1.2, tag, fontsize=12, fontweight="bold", color=color,
                va="top", ha="left", zorder=4)
        ax.text(x + bw / 2, y0 + bh - 3.4, title, fontsize=11.5, fontweight="bold", color="#1a1a1a",
                va="top", ha="center", zorder=4)
        ax.text(x + bw / 2, y0 + 3.9, sub, fontsize=9, color="#40454b",
                va="center", ha="center", zorder=4)

    for (tag, title, sub, color), x in zip(stages, xs):
        box(x, tag, title, sub, color, star=(tag == "E"))

    # forward arrows
    for i in range(n - 1):
        x0 = xs[i] + bw; x1 = xs[i + 1]
        ax.add_patch(FancyArrowPatch((x0, y0 + bh / 2), (x1, y0 + bh / 2),
                     arrowstyle="-|>", mutation_scale=16, lw=1.6, color="#333333", zorder=2))

    # closed-loop feedback: E -> A (active viewpoint), routed clearly BELOW the boxes
    xE = xs[4] + bw / 2; xA = xs[0] + bw / 2; yb = 16
    ax.add_patch(FancyArrowPatch((xE, y0), (xE, yb), arrowstyle="-", lw=2.0, color=MAGENTA, zorder=2))
    ax.add_patch(FancyArrowPatch((xE, yb), (xA, yb), arrowstyle="-", lw=2.0, color=MAGENTA, zorder=2))
    ax.add_patch(FancyArrowPatch((xA, yb), (xA, y0), arrowstyle="-|>", mutation_scale=17,
                 lw=2.0, color=MAGENTA, zorder=2))
    ax.text((xE + xA) / 2, yb - 2.6, "Active viewpoint — acquire the next-best (CI-minimizing) view",
            fontsize=10.5, style="italic", color=MAGENTA, ha="center", va="top")

    # ---- mini-sketch: triangulation (under stage C) ----
    cx = xs[2] + bw / 2
    P = (cx, 50.5)
    for dx in (-5.2, -1.7, 3.4):
        cam = (cx + dx, 46.2)
        ax.add_patch(Circle(cam, 0.5, color=GREEN, zorder=5))
        ax.plot([cam[0], P[0]], [cam[1], P[1]], color=GREEN, lw=0.8, alpha=0.75, zorder=4)
    ax.add_patch(Circle(P, 0.9, facecolor="white", edgecolor=GREEN, lw=1.6, zorder=6))
    ax.text(cx + 6.4, 50.4, "endpoint\n3D", fontsize=7.5, color=GREEN, va="center", ha="left")
    ax.text(cx, 44.4, "multi-view rays", fontsize=7.5, color=GREEN, ha="center", va="top")

    # ---- mini-sketch: CI bracket (under stage D) ----
    dx0 = xs[3] + 2.5; dx1 = xs[3] + bw - 2.5; dy = 48.5
    ax.annotate("", (dx1, dy), (dx0, dy),
                arrowprops=dict(arrowstyle="|-|", color=ORANGE, lw=1.6))
    ax.plot([(dx0 + dx1) / 2], [dy], marker="o", color=ORANGE, ms=5, zorder=5)
    ax.text((dx0 + dx1) / 2, dy + 1.6, "L ± CI", fontsize=8.5, color=ORANGE, ha="center", va="bottom")

    # title strip
    ax.text(2, 52.6, "Depth-free multi-view petiole metrology with "
            "measurement-uncertainty-optimal active view selection",
            fontsize=12.5, fontweight="bold", color="#1a1a1a", va="top", ha="left")

    # novelty markers: drawn star (glyph-safe) + "proposed" badge on stage E
    ax.plot([xs[4] + bw - 2.2], [y0 + bh - 2.2], marker="*", ms=15, color=MAGENTA,
            markeredgecolor="white", markeredgewidth=0.6, zorder=6)
    ax.text(xs[4] + bw / 2, y0 - 1.2, "proposed", fontsize=8.5, style="italic",
            color=MAGENTA, ha="center", va="top")

    fig.tight_layout()
    fig.savefig(str(OUT), dpi=400, bbox_inches="tight")
    fig.savefig(str(OUT.with_suffix(".pdf")), bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT} and {OUT.with_suffix('.pdf')}")


if __name__ == "__main__":
    build()
