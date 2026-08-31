"""Elsevier-style graphical abstract: one flowing illustrated scene (photo -> schematic ->
hero numbers), Nature-abstract flavoured (soft radial-gradient blobs, drop shadows, a pale
staged backdrop behind the mechanism panel) rather than a boxed problem/method/result banner.

Requires data/ablation/ga_photo_petiole.png for the left photo panel (optional: pass
photo=None to drop it and let the schematic panel widen to fill the space).

Run:  .venv/Scripts/python.exe -m vision.fig_ga_scene
"""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Circle
import numpy as np

from vision import figstyle

ABL = Path("data/ablation")


# --------------------------------------------------------------------------- soft-render helpers
def _gradient_blob(ax, center, w, h, color, alpha_max=0.55, zorder=3, n=160):
    """Radial-gradient-filled ellipse: dense core fading to nothing at the rim."""
    cx, cy = center
    yy, xx = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]
    r = np.sqrt(xx ** 2 + yy ** 2)
    a = np.clip(1 - r, 0, 1) ** 1.5
    rgb = mcolors.to_rgb(color)
    rgba = np.zeros((n, n, 4))
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = rgb
    rgba[..., 3] = a * alpha_max
    ax.imshow(rgba, extent=(cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2),
              zorder=zorder, interpolation="bilinear")


def _shadow(ax, xy, w, h, dx=0.010, dy=-0.012, alpha=0.16, zorder=1):
    ax.add_patch(Ellipse((xy[0] + dx, xy[1] + dy), w, h, facecolor="#1a1a2e", alpha=alpha,
                          edgecolor="none", zorder=zorder))


def _camera(ax, center, navy, size=0.052, zorder=5):
    """A small, recognisable camera glyph: rounded body + lens + shutter highlight + shadow."""
    cx, cy = center
    _shadow(ax, (cx, cy - size * 0.15), size * 2.0, size * 1.3, alpha=0.14, zorder=zorder - 1)
    body = FancyBboxPatch((cx - size, cy - size * 0.62), size * 2.0, size * 1.25,
                           boxstyle=f"round,pad=0,rounding_size={size * 0.28}",
                           facecolor=navy, edgecolor="white", lw=0.8, zorder=zorder)
    ax.add_patch(body)
    ax.add_patch(FancyBboxPatch((cx - size * 0.42, cy + size * 0.5), size * 0.7, size * 0.32,
                 boxstyle=f"round,pad=0,rounding_size={size * 0.08}",
                 facecolor=navy, edgecolor="white", lw=0.6, zorder=zorder))
    ax.add_patch(Circle((cx, cy - size * 0.02), size * 0.42, facecolor="#123a5c",
                 edgecolor="white", lw=1.0, zorder=zorder + 1))
    ax.add_patch(Circle((cx, cy - size * 0.02), size * 0.24, facecolor="#2f6fa5",
                 edgecolor="none", zorder=zorder + 2))
    ax.add_patch(Circle((cx - size * 0.10, cy + size * 0.10), size * 0.08, facecolor="white",
                 alpha=0.85, edgecolor="none", zorder=zorder + 3))


def _leaf(ax, center, angle_deg, length, width, color, alpha=0.55, zorder=2):
    """A single soft, curved leaf blade (a rotated, tapered ellipse read as a strawberry leaflet)."""
    ax.add_patch(Ellipse(center, length, width, angle=angle_deg, facecolor=color,
                          alpha=alpha, edgecolor=color, lw=1.0, zorder=zorder))


# --------------------------------------------------------------------------------------- build
def build(photo=True):
    figstyle.apply(base=13)
    NAVY, BRICK, GREEN, OCHRE = figstyle.NAVY, figstyle.BRICK, figstyle.GREEN, figstyle.OCHRE

    fig = plt.figure(figsize=(15.0, 6.0))
    fig.patch.set_facecolor("white")
    fig.text(0.5, 0.965, "Uncertainty-minimizing active viewpoint selection for depth-free",
              ha="center", fontsize=15, fontweight="bold", color=NAVY)
    fig.text(0.5, 0.925, "robotic measurement of strawberry petiole length",
              ha="center", fontsize=15, fontweight="bold", color=NAVY)

    left0 = 0.015
    if photo:
        # -------------------------------------------------------------- 1. PROBLEM (real photo)
        ax_p = fig.add_axes([left0, 0.10, 0.225, 0.72]); ax_p.axis("off")
        try:
            ax_p.imshow(plt.imread(str(ABL / "ga_photo_greenhouse.png")))
        except Exception:
            pass
        fig.text(left0 + 0.1125, 0.075, "In-situ greenhouse deployment,\na different robot arm",
                  ha="center", va="top", fontsize=11, color="#333")
        mech_x0 = 0.295
    else:
        mech_x0 = left0

    # -------------------------------------------------------------------- 2. METHOD (schematic)
    mech_right = 0.675  # results panel starts at 0.705 -- keep a clean gap, never overlap it
    mech_w = mech_right - mech_x0
    ax = fig.add_axes([mech_x0, 0.05, mech_w, 0.80]); ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)

    # a pale, softly-shadowed "stage" card behind the whole mechanism -- the Nature-abstract touch
    ax.add_patch(FancyBboxPatch((0.01, 0.02), 0.98, 0.90, boxstyle="round,pad=0,rounding_size=0.035",
                 facecolor="#0072B2", alpha=0.045, edgecolor="none", zorder=0))
    ax.add_patch(FancyBboxPatch((0.01, 0.02), 0.98, 0.90, boxstyle="round,pad=0,rounding_size=0.035",
                 facecolor="none", edgecolor="#c9d6e0", lw=1.1, zorder=0))

    # before / after confidence blob, radial-gradient rendered, along the TOP of the card
    before_c = (0.24, 0.86); after_c = (0.50, 0.86)
    _gradient_blob(ax, before_c, 0.20, 0.15, OCHRE, alpha_max=0.65, zorder=3)
    _gradient_blob(ax, after_c, 0.05, 0.038, NAVY, alpha_max=0.85, zorder=3)
    ax.add_artist(FancyArrowPatch((before_c[0] + 0.105, before_c[1]), (after_c[0] - 0.032, after_c[1]),
                  arrowstyle="-|>", mutation_scale=15, color="#8a97a3", lw=1.5, zorder=3,
                  shrinkA=0, shrinkB=0))
    ax.text(before_c[0], before_c[1] - 0.105, "wide prior", ha="center", fontsize=9, color=OCHRE)
    ax.text(after_c[0], after_c[1] - 0.095, r"after $n$ views", ha="center", fontsize=9, color=NAVY)
    ax.text((before_c[0] + after_c[0]) / 2, before_c[1] + 0.085, r"Var[$L$] shrinks",
            ha="center", fontsize=9, color="#555")

    # target geometry: crown/junction + petiole + a few soft strawberry leaflets for context
    crown = (0.17, 0.14); junction = (0.17, 0.38)
    for ang, ln in [(35, 0.15), (100, 0.14), (155, 0.15)]:
        _leaf(ax, (junction[0] + 0.02 * np.cos(np.radians(ang)),
                   junction[1] + 0.06 + 0.02 * np.sin(np.radians(ang))),
              ang, ln, ln * 0.42, GREEN, alpha=0.30, zorder=1)
    ax.plot([crown[0], junction[0]], [crown[1], junction[1]], color=GREEN, lw=3.2, zorder=4,
            solid_capstyle="round")
    for pt in (crown, junction):
        _shadow(ax, pt, 0.05, 0.035, alpha=0.12, zorder=4)
        ax.add_patch(Circle(pt, 0.016, facecolor=BRICK, edgecolor="white", lw=1.1, zorder=6))
    ax.text(crown[0], crown[1] - 0.07, "crown", ha="center", fontsize=9.5, color=BRICK)
    ax.text(junction[0] - 0.09, junction[1] + 0.10, "junction", ha="center", fontsize=9.5, color=BRICK)

    # camera viewpoints orbiting the target, soft rays converging on both endpoints
    cams = [(0.58, 0.10), (0.86, 0.27), (0.83, 0.55), (0.60, 0.68)]
    for cx, cy in cams:
        ax.plot([cx, crown[0]], [cy, crown[1]], ls=(0, (2.2, 2.2)), color="#c3ccd6", lw=0.9, zorder=2)
        ax.plot([cx, junction[0]], [cy, junction[1]], ls=(0, (2.2, 2.2)), color="#a9b9c6", lw=1.0, zorder=2)
    for c in cams:
        _camera(ax, c, NAVY)

    ax.text(0.56, 0.02, r"next view $\ v^{*} = \arg\min_{v}\ \mathrm{Var}\!\left[L \mid V \cup \{v\}\right]$",
            ha="center", fontsize=11.5, color="#222")

    # ------------------------------------------------------------------ 3. RESULT (hero numbers)
    ax_r = fig.add_axes([0.705, 0.05, 0.28, 0.82]); ax_r.axis("off")
    ax_r.set_xlim(0, 1); ax_r.set_ylim(0, 1)

    def stat(y, big, small, color):
        ax_r.add_patch(Circle((0.025, y - 0.025), 0.014, facecolor=color, edgecolor="none"))
        ax_r.text(0.065, y, big, ha="left", va="top", fontsize=20, fontweight="bold", color=color)
        ax_r.text(0.065, y - 0.115, small, ha="left", va="top", fontsize=10.5, color="#333")

    stat(0.98, "4.07 mm", "MAE vs. digital caliper (r = 0.99),\n20 plants / 92 petioles", NAVY)
    stat(0.66, "8 to 21%", "narrower predicted interval than\na parallax control, from five views", GREEN)
    stat(0.34, "2.65 mm", "independent greenhouse cohort,\na different robot arm", OCHRE)
    stat(0.05, "5.6 mm", "fully autonomous end to end\n(no manual clicks)", BRICK)

    # ------------------------------------------------------------------------------ flow arrows
    arrow_pairs = [(mech_right + 0.007, 0.702)] if not photo else \
        [(left0 + 0.235, mech_x0 - 0.01), (mech_right + 0.007, 0.702)]
    for xa, xb in arrow_pairs:
        fig.add_artist(FancyArrowPatch((xa, 0.46), (xb, 0.46), transform=fig.transFigure,
                        arrowstyle="-|>", mutation_scale=20, color="#8a97a3", lw=1.8))

    fig.savefig(str(ABL / "fig_ga_scene.png"), dpi=300)
    fig.savefig(str(ABL / "fig_ga_scene.pdf")); plt.close(fig)
    print("wrote fig_ga_scene.png/.pdf")


if __name__ == "__main__":
    build()
