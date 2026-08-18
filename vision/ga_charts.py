# -*- coding: utf-8 -*-
"""Mini result charts for the GRAPHICAL ABSTRACT (Figure 1), hybrid PPT + real-data charts.
Each is a small, self-contained, TOC-readable panel (big fonts, few elements, no panel tags)
rendered on a transparent background so it drops cleanly onto a coloured PPT stage.

  ga_method.png   — depth-free multi-view: cameras on an arc, rays converge to the petiole
                    (crown→junction = length L); the chosen view v* shrinks the length CI.
  ga_result.png   — measured vs caliper scatter (identity + fit), r / MAE callout.
  ga_etiol.png    — petiole length Normal vs Etiolated (box + jitter), AUC callout.

Run:  .venv/Scripts/python.exe -m vision.ga_charts
Reads data/ablation/_results.csv (+ etiolation label logic mirrored from vision.etiolation).
"""
from __future__ import annotations
import csv, json
from pathlib import Path
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch

from vision import figstyle

ABL = Path("data/ablation")
NAVY, ETI, GREEN, BRICK, GREY = figstyle.NAVY, figstyle.ETIO, figstyle.GREEN, figstyle.BRICK, figstyle.GREY


def _load():
    rows = [r for r in csv.DictReader(open(ABL / "_results.csv", encoding="utf-8"))
            if r["gt_mm"] and r["L_full_mm"]]
    gt = np.array([float(r["gt_mm"]) for r in rows])
    ms = np.array([float(r["L_full_mm"]) for r in rows])
    eti = np.array([r["etiolated"] == "True" for r in rows])
    plant = np.array([r["plant"] for r in rows])
    return gt, ms, eti, plant


def _labeled_plants():
    keep = set()
    for gtf in ABL.glob("plant*/gt.json"):
        try:
            if "etiolated" in json.loads(gtf.read_text(encoding="utf-8")):
                keep.add(gtf.parent.name)
        except Exception:
            pass
    return keep


def _auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    allv = np.concatenate([pos, neg])
    order = allv.argsort(); ranks = np.empty(len(allv)); ranks[order] = np.arange(1, len(allv) + 1)
    sv = allv[order]; i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = np.mean(np.arange(i, j + 1) + 1)
        i = j + 1
    r_pos = ranks[:len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _finish(fig, name):
    fig.savefig(str(ABL / f"{name}.png"), dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


# ---------------------------------------------------------------- (2) METHOD
def method():
    figstyle.apply(base=17)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.set_xlim(-1.18, 1.18); ax.set_ylim(-0.42, 1.30); ax.axis("off"); ax.set_aspect("equal")

    # petiole: crown (green, base) -> junction (red, target) = the measured length L
    C = np.array([0.02, 0.20]); J = np.array([-0.02, 0.86])
    ax.plot([C[0], J[0]], [C[1], J[1]], color="#4a7c2f", lw=5, solid_capstyle="round", zorder=2)
    ax.scatter(*C, s=150, color=GREEN, edgecolor="white", lw=1.6, zorder=4)
    ax.scatter(*J, s=170, color=BRICK, edgecolor="white", lw=1.6, zorder=5)
    ax.annotate("$L$", (0.5 * (C[0] + J[0]) + 0.11, 0.5 * (C[1] + J[1])), fontsize=20,
                fontweight="bold", color="#333", ha="left", va="center")

    # cameras on a lower arc, ALL rays converge on the junction J (triangulated target)
    angs = np.linspace(212, 328, 5)
    star = 4                                    # the chosen next-best view v*
    for k, a in enumerate(angs):
        rad = np.deg2rad(a)
        p = J + 0.98 * np.array([np.cos(rad), np.sin(rad)])
        chosen = (k == star)
        col = NAVY if chosen else "#B9C2CC"
        ax.plot([p[0], J[0]], [p[1], J[1]], color=col, lw=2.6 if chosen else 1.2,
                zorder=3 if chosen else 1, alpha=1 if chosen else 0.9)
        ax.scatter(*p, s=350 if chosen else 210, marker="s",
                   color=col, edgecolor="white", lw=1.6, zorder=6)
        if chosen:
            ax.annotate("$v^\\star$", p + np.array([0.14, 0.02]), fontsize=18, fontweight="bold",
                        color=NAVY, ha="left", va="center")

    # length-uncertainty ellipse at the junction, shrinking with the chosen view
    ax.add_patch(Ellipse(J, 0.46, 0.22, angle=18, facecolor="none", edgecolor=GREY,
                         lw=1.5, ls=(0, (4, 3)), zorder=3))
    ax.add_patch(Ellipse(J, 0.21, 0.10, angle=18, facecolor=NAVY, alpha=0.22,
                         edgecolor=NAVY, lw=1.6, zorder=4))

    ax.text(0.0, 1.26, "Pick view that minimizes  Var[$L$]", ha="center", va="top",
            fontsize=15.5, fontweight="bold", color="#1a1a1a")
    ax.text(0.0, -0.36, "depth-free ray intersection", ha="center", va="top",
            fontsize=13.5, color=GREY, style="italic")
    _finish(fig, "ga_method")
    print("wrote ga_method.png")


# ---------------------------------------------------------------- (3) RESULT
def result():
    figstyle.apply(base=17)
    gt, ms, eti, _ = _load()
    err = ms - gt; mae = np.mean(np.abs(err)); sl, ic, r, _, _ = stats.linregress(gt, ms)
    fig, a = plt.subplots(figsize=(4.4, 4.2))
    hi = max(gt.max(), ms.max()) * 1.06
    a.plot([0, hi], [0, hi], ls=(0, (4, 3)), color="#9a9a9a", lw=1.5, zorder=1)
    xs = np.linspace(gt.min(), gt.max(), 50)
    a.plot(xs, sl * xs + ic, color=NAVY, lw=2.4, zorder=2)
    a.scatter(gt[~eti], ms[~eti], s=46, facecolor=NAVY, edgecolor="white", lw=0.7, zorder=3)
    a.scatter(gt[eti], ms[eti], s=52, facecolor=ETI, edgecolor="white", lw=0.7, marker="^", zorder=3)
    a.set_xlim(0, hi); a.set_ylim(0, hi); a.set_aspect("equal")
    a.set_xlabel("caliper (mm)"); a.set_ylabel("robot (mm)")
    a.set_xticks([0, 100, 200]); a.set_yticks([0, 100, 200])
    a.text(0.05, 0.96, f"$r$ = {r:.2f}\nMAE {mae:.1f} mm", transform=a.transAxes, va="top", ha="left",
           fontsize=17, fontweight="bold", color="#1a1a1a",
           bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#c9c9c9", lw=0.9, alpha=0.9))
    _finish(fig, "ga_result")
    print(f"wrote ga_result.png | r={r:.3f} MAE={mae:.2f}")


# ---------------------------------------------------------------- (4) APPLICATION
def etiol():
    figstyle.apply(base=17)
    keep = _labeled_plants()
    rows = [r for r in csv.DictReader(open(ABL / "_results.csv", encoding="utf-8"))
            if r["plant"] in keep and r["L_full_mm"] and r["gt_mm"]]
    Le = [float(r["L_full_mm"]) for r in rows if r["etiolated"] == "True"]
    Ln = [float(r["L_full_mm"]) for r in rows if r["etiolated"] != "True"]
    auc = _auc(Le, Ln)
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    groups, cols = [Ln, Le], [NAVY, ETI]
    bp = ax.boxplot(groups, positions=[0, 1], widths=0.56, patch_artist=True, showfliers=False,
                    medianprops=dict(color="#222", lw=1.8), whiskerprops=dict(color="#888", lw=1.3),
                    capprops=dict(color="#888", lw=1.3))
    for patch, c in zip(bp["boxes"], cols):
        patch.set_facecolor(c); patch.set_alpha(0.20); patch.set_edgecolor(c); patch.set_linewidth(1.8)
    rng = np.random.RandomState(3)
    for i, (g, c) in enumerate(zip(groups, cols)):
        jx = i + (rng.rand(len(g)) - 0.5) * 0.26
        ax.scatter(jx, g, s=44, facecolor=c, edgecolor="white", lw=0.7, zorder=3)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Normal", "Etiolated"], fontsize=15)
    ax.set_ylabel("petiole length (mm)")
    ax.text(0.05, 0.96, f"AUC {auc:.2f}", transform=ax.transAxes, va="top", ha="left",
            fontsize=18, fontweight="bold", color=NAVY,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#c9c9c9", lw=0.9, alpha=0.9))
    _finish(fig, "ga_etiol")
    print(f"wrote ga_etiol.png | AUC={auc:.3f}")


if __name__ == "__main__":
    method(); result(); etiol()
