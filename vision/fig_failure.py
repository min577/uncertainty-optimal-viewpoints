"""Failure-case / occlusion figure — WHY the auto pipeline misses ~14% of petioles.
  (a) number of views with a VISIBLE junction, recovered vs missed petioles (missed = few views),
  (b) example frames of a missed petiole where the junction is occluded by overlapping leaves
      (the triangulated junction is projected in; it lands under a leaf).
Ties the automation limit to occlusion → the case active-viewpoint targets.

Run:  .venv/Scripts/python.exe -m vision.fig_failure
"""
from __future__ import annotations
import csv, json
from pathlib import Path
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vision import triangulate as tri, figstyle

ABL = Path("data/ablation")
MISS_PLANT, MISS_PID = "plant11", "2"       # long etiolated, junction visible in few views


def _visible_counts():
    matched = {}
    for r in csv.DictReader(open(ABL / "_auto_validate.csv", encoding="utf-8")):
        matched[(r["plant"], r["pid"])] = (r["matched"] == "True")
    rec, mis = [], []
    for gtf in sorted(ABL.glob("plant*/gt.json")):
        plant = gtf.parent.name
        cf = gtf.parent / "mv_clicks.json"
        if not cf.exists():
            continue
        clicks = json.loads(cf.read_text(encoding="utf-8"))
        for pid, c in clicks.items():
            if (plant, pid) not in matched:
                continue
            nvis = sum(1 for x in c["junction"] if x)
            (rec if matched[(plant, pid)] else mis).append(nvis)
    return rec, mis


def _project(X, R, t, intr):
    R = np.asarray(R, float); t = np.asarray(t, float)
    Xc = R.T @ (np.asarray(X, float) - t)
    if Xc[2] <= 1e-6:
        return None
    u = intr["fx"] * Xc[0] / Xc[2] + intr["ppx"]
    v = intr["fy"] * Xc[1] / Xc[2] + intr["ppy"]
    return np.array([u, v])


def build():
    figstyle.apply(base=13)
    rec, mis = _visible_counts()
    # missed-petiole occluded example frames
    intr, views, imgs = tri.load_views(str(ABL / MISS_PLANT))
    clicks = json.loads((ABL / MISS_PLANT / "mv_clicks.json").read_text(encoding="utf-8"))
    ju = [tuple(x) if x else None for x in clicks[MISS_PID]["junction"]]
    J = tri.triangulate_point(ju, intr, views)
    occ = [i for i, x in enumerate(ju) if x is None]           # frames where junction NOT clicked
    # Candidates: occluded frames in which the junction still projects inside the image.
    cand = []
    for i in occ:
        p = _project(J, views[i][0], views[i][1], intr)
        if p is None:
            continue
        im = cv2.imread(imgs[i])
        h, w = im.shape[:2]
        if 0 <= p[0] < w and 0 <= p[1] < h:
            cand.append((i, im, p))

    # Pick the three that are FURTHEST APART in camera position, by farthest-point sampling.
    # Taking the first three (the previous rule) returned consecutive waypoints, which look like
    # the same shot three times and read as "hidden from one angle" rather than "hidden from
    # every angle we can reach" — the point the figure has to make.
    C = {i: np.asarray(views[i][1], float) for i, _, _ in cand}
    if len(cand) > 3:
        pairs = [(np.linalg.norm(C[a[0]] - C[b[0]]), a[0], b[0])
                 for ai, a in enumerate(cand) for b in cand[ai + 1:]]
        _, i0, i1 = max(pairs)
        chosen = [i0, i1]
        rest = [c[0] for c in cand if c[0] not in chosen]
        chosen.append(max(rest, key=lambda i: min(np.linalg.norm(C[i] - C[j]) for j in chosen)))
        order = {i: k for k, i in enumerate(sorted(chosen))}
        shots = sorted([c for c in cand if c[0] in order], key=lambda c: c[0])
        sep = [np.linalg.norm(C[a] - C[b]) for a in chosen for b in chosen if a < b]
        print(f"  chose views {sorted(chosen)} — camera separation "
              f"{min(sep):.0f}-{max(sep):.0f} mm (of {len(cand)} occluded candidates)")
    else:
        shots = cand[:3]

    fig = plt.figure(figsize=(12.4, 6.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.15], hspace=0.32, wspace=0.08)

    # (a) visible-junction views, recovered vs missed
    # Box + jittered points — the same form used for the two-group comparison in the
    # etiolation figure. The previous version was a bare strip plot with full-width median
    # rules, which is unconventional here and looked different from that figure for no reason.
    axA = fig.add_subplot(gs[0, :])
    rng = np.random.RandomState(0)
    groups = [(rec, figstyle.NAVY, f"recovered (n={len(rec)})"),
              (mis, figstyle.BRICK, f"missed (n={len(mis)})")]
    bp = axA.boxplot([g[0] for g in groups], positions=[0, 1], widths=0.5, patch_artist=True,
                     showfliers=False, medianprops=dict(color="#222", lw=1.8),
                     whiskerprops=dict(color="#888", lw=1.3), capprops=dict(color="#888", lw=1.3))
    for patch, (_, c, _) in zip(bp["boxes"], groups):
        patch.set_facecolor(c); patch.set_alpha(0.20)
        patch.set_edgecolor(c); patch.set_linewidth(1.6)
    for i, (data, c, lab) in enumerate(groups):
        jx = i + (rng.rand(len(data)) - 0.5) * 0.24
        axA.scatter(jx, data, s=34, facecolor=c, edgecolor="white", lw=0.5, alpha=0.9,
                    label=lab, zorder=3)
        axA.annotate(f"median {np.median(data):.0f}", (i + 0.30, np.median(data)),
                     va="center", ha="left", fontsize=11.5, color=c, fontweight="bold")
    axA.set_xticks([0, 1]); axA.set_xlim(-0.55, 1.75)
    axA.set_xticklabels(["recovered\n(auto)", "missed\n(auto)"])
    axA.set_ylabel("Views with a visible junction"); axA.set_ylim(bottom=0)
    axA.set_title("Missed petioles are seen in far fewer views"); figstyle.panel_tag(axA, "a")
    figstyle.legend(axA, loc="upper right")

    # (b) occluded example frames of one missed petiole
    RED = "#ff2d20"
    for j, (i, im, p) in enumerate(shots):
        ax = fig.add_subplot(gs[1, j])
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        cw = 230                                                     # tighter crop → junction is bigger
        x0 = int(np.clip(p[0] - cw, 0, rgb.shape[1] - 2 * cw)); y0 = int(np.clip(p[1] - cw, 0, rgb.shape[0] - 2 * cw))
        ax.imshow(rgb[y0:y0 + 2 * cw, x0:x0 + 2 * cw])
        cx, cy = p[0] - x0, p[1] - y0
        # double-ring marker (white halo under red) so it reads on any leaf colour
        ax.scatter([cx], [cy], s=430, facecolor="none", edgecolor="white", lw=5.0, zorder=4)
        ax.scatter([cx], [cy], s=430, facecolor="none", edgecolor=RED, lw=2.8, zorder=5)
        # Label placed to the SIDE of the junction, with the arrow crossing horizontally. It used
        # to go above/below, where its box overflowed the axes and covered the panel title.
        side = 1 if cx < cw else -1                      # point into the roomier half
        tx = np.clip(cx + side * 190, 95, 2 * cw - 95)
        ty = np.clip(cy, 90, 2 * cw - 60)
        ax.annotate("occluded\njunction", xy=(cx, cy), xytext=(tx, ty),
                    color="white", fontsize=14.5, fontweight="bold",
                    ha="center", va="center", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.34", fc=RED, ec="white", lw=1.6),
                    arrowprops=dict(arrowstyle="-|>", color=RED, lw=3.0,
                                    shrinkA=8, shrinkB=12, mutation_scale=20))
        ax.set_xlim(0, 2 * cw); ax.set_ylim(2 * cw, 0); ax.axis("off")
        # view number as an in-image badge, so it cannot collide with anything outside the axes
        ax.text(0.03, 0.03, f"view {i}", transform=ax.transAxes, fontsize=13,
                fontweight="bold", color="#222", va="top", ha="left", zorder=7,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#b9b9b9", lw=0.9, alpha=0.92))
        if j == 0:
            ax.text(-0.06, 1.04, "(b)", transform=ax.transAxes, fontsize=17,
                    fontweight="bold", va="bottom")
    fig.suptitle(f"Why ~14% are missed: the junction is occluded, visible in too few views "
                 f"({MISS_PLANT}/{MISS_PID} example)", fontsize=13, y=0.99, fontweight="bold")
    fig.savefig(str(ABL / "fig_failure.png"), bbox_inches="tight", dpi=190)
    fig.savefig(str(ABL / "fig_failure.pdf"), bbox_inches="tight"); plt.close(fig)
    print(f"wrote fig_failure.png/.pdf | recovered median {np.median(rec):.0f} vs missed {np.median(mis):.0f} views | shots {len(shots)}")
    _panel_b_only(shots)


def _panel_b_only(shots):
    """Write panel (b) on its own, for pairing with a box chart drawn in Origin.

    The three frames are photographs with the triangulated junction projected into them, so
    Origin has no way to produce them; only panel (a) can be rebuilt there. Emitting (b)
    separately lets the two halves be assembled without redrawing anything.
    """
    RED = "#ff2d20"
    fig = plt.figure(figsize=(12.4, 4.3))
    gs = fig.add_gridspec(1, 3, wspace=0.06)
    for j, (i, im, p) in enumerate(shots):
        ax = fig.add_subplot(gs[0, j])
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        cw = 230
        x0 = int(np.clip(p[0] - cw, 0, rgb.shape[1] - 2 * cw))
        y0 = int(np.clip(p[1] - cw, 0, rgb.shape[0] - 2 * cw))
        ax.imshow(rgb[y0:y0 + 2 * cw, x0:x0 + 2 * cw])
        cx, cy = p[0] - x0, p[1] - y0
        ax.scatter([cx], [cy], s=430, facecolor="none", edgecolor="white", lw=5.0, zorder=4)
        ax.scatter([cx], [cy], s=430, facecolor="none", edgecolor=RED, lw=2.8, zorder=5)
        side = 1 if cx < cw else -1
        tx = np.clip(cx + side * 190, 95, 2 * cw - 95)
        ty = np.clip(cy, 90, 2 * cw - 60)
        ax.annotate("occluded\njunction", xy=(cx, cy), xytext=(tx, ty),
                    color="white", fontsize=14.5, fontweight="bold",
                    ha="center", va="center", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.34", fc=RED, ec="white", lw=1.6),
                    arrowprops=dict(arrowstyle="-|>", color=RED, lw=3.0,
                                    shrinkA=8, shrinkB=12, mutation_scale=20))
        ax.set_xlim(0, 2 * cw); ax.set_ylim(2 * cw, 0); ax.axis("off")
        ax.text(0.03, 0.03, f"view {i}", transform=ax.transAxes, fontsize=13,
                fontweight="bold", color="#222", va="top", ha="left", zorder=7,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#b9b9b9", lw=0.9, alpha=0.92))
    fig.savefig(str(ABL / "fig8b_frames.png"), bbox_inches="tight", dpi=300)
    fig.savefig(str(ABL / "fig8b_frames.pdf"), bbox_inches="tight"); plt.close(fig)
    print(f"wrote fig8b_frames.png/.pdf (panel b alone, {len(shots)} frames)")


if __name__ == "__main__":
    build()
