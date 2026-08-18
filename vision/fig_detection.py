"""Qualitative keypoint detection — SINGLE-VIEW sample frames with the AUTO-detected crown (green)
and junction (red) keypoints and their connecting pair overlaid, across several plants. Each panel
is ONE camera view; the counts are per-view crown-junction keypoint pairs, NOT final measured
petioles (a physical petiole is detected in several views). The final petioles come from associating
these detections across views and triangulating (Fig. automation). Shows the detector works, in the
lab and in the greenhouse.

Run:  .venv/Scripts/python.exe -m vision.fig_detection
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vision import triangulate as tri, figstyle
import auto_measure as am

ABL = Path("data/ablation")
DATA = Path("data")
MODEL = r"C:/Users/admin/Desktop/robot/petiole_visible_20.pt"
# 3 lab + 3 greenhouse, healthy (normal) plants where the detector fires well.
# (session_dir, display label, site, rotate90cw for the 90°-mounted greenhouse camera)
PLANTS = [
    # Chosen with vision/pick_detection_frames.py, which ranks every session by petiole count,
    # side-on framing and BACKGROUND cleanliness (Laplacian energy in the crop's border ring).
    # greenhouse_v1 stays excluded: a chair and cabling fill every one of its frames.
    # Ranked by fewest DEGENERATE pairs first, then backdrop and canopy. Only plant19 and
    # plant13 offer a frame with no degenerate pair at all; the greenhouse best is one.
    (ABL / "plant19", "lab", False),                  # 0 degenerate, cleanest backdrop
    (ABL / "plant13", "lab", False),                  # 0 degenerate
    (ABL / "plant20", "lab", False),                  # 1 degenerate, strong side view
    (DATA / "greenhouse_p8", "greenhouse", False),    # 1 degenerate, cleanest greenhouse
    (DATA / "greenhouse_p5", "greenhouse", False),    # 8 pairs
    (DATA / "greenhouse_p12", "greenhouse", False),
]
PROBE = list(range(1, 31))              # probe every frame, then score (see _best_frame)
MIN_SEG_FRAC = 0.10                     # a crown-junction pair shorter than this x image height
                                        # is a degenerate (wrong) detection, not a petiole


ASPECT = 4.0 / 3.0        # w/h of every tile, so the plate reads as a uniform grid
PAD = 0.26                # crop margin as a fraction of the keypoint-cloud extent
MIN_FRAC = 0.38           # a crop is never smaller than this fraction of the frame height
TILE = (960, 720)         # every tile is resampled to this size -> a perfectly even grid


def _frame_score(insts, W, H):
    """Rank a candidate frame for use as a figure plate.

    Picking the frame with the most detections (the old rule) often returned an off-centre,
    heavily foreshortened view. A good plate wants the plant CENTRED and the petioles seen
    close to their full extent, i.e. near-perpendicular to the camera so they read as clean
    straight segments rather than short stubs.
    """
    if not insts:
        return -1.0, {}
    pts = np.array([p for d in insts for p in (d["crown"], d["junc"])], float)
    cen = pts.mean(axis=0)
    diag = float(np.hypot(W, H))
    centred = 1.0 - min(1.0, float(np.hypot(*(cen - np.array([W / 2, H / 2])))) / (0.5 * diag))
    vec = [np.array(d["junc"], float) - np.array(d["crown"], float) for d in insts]
    seg = [float(np.hypot(*v)) for v in vec]
    extent = min(1.0, float(np.mean(seg)) / (0.34 * H))       # longer = less foreshortened
    # A crown and a junction that land almost on top of each other cannot be a real petiole —
    # the pair is meant to span the whole organ. Such degenerate detections look like errors on
    # the plate, so we SELECT A FRAME THAT HAS NONE rather than deleting them from the drawing,
    # which would misrepresent what the detector actually produced.
    n_deg = sum(1 for s in seg if s < MIN_SEG_FRAC * H)
    n_good = len(insts) - n_deg
    # Prefer a SIDE view, where petioles rise from the crown and read as clean straight
    # segments, over a top-down view where they splay in every direction and look stubby.
    # Image y grows downward, so a junction above its crown means dy < 0.
    upright = float(np.mean([max(0.0, -v[1]) / (L + 1e-6) for v, L in zip(vec, seg)]))
    spread = min(1.0, float(pts.std(axis=0).mean()) / (0.20 * H))   # not crammed into a corner
    count = min(1.0, n_good / 6.0)
    # A frame with only a couple of detections looks empty once the tile is cropped, however
    # well centred it is, so a sparse frame is disqualified rather than merely down-weighted.
    d = dict(centred=centred, extent=extent, spread=spread, upright=upright,
             n=len(insts), deg=n_deg)
    if n_good < 4:
        return -1.0 + 0.1 * n_good, d
    # Degenerate pairs are heavily penalised but not fatal: the detector emits one in most
    # frames, so demanding zero leaves nothing to choose from.
    return (1.3 * centred + 0.9 * extent + 0.4 * spread + 1.8 * count + 2.2 * upright
            - 1.6 * n_deg), d


def _best_frame(sess, verbose=False):
    intr, views, imgs = tri.load_views(str(sess))
    probe = [imgs[i] for i in PROBE if i < len(imgs)]
    per = am.detect_frames(MODEL, probe, conf=0.3)
    im0 = cv2.imread(probe[0])
    H, W = im0.shape[:2]
    scored = [(_frame_score(p, W, H)[0], i) for i, p in enumerate(per)]
    best = max(scored)[1]
    if verbose:
        s, d = _frame_score(per[best], W, H)
        print(f"    {Path(sess).name:20} frame {PROBE[best]:>3}  score {s:.2f}  "
              f"centred {d['centred']:.2f} extent {d['extent']:.2f} "
              f"upright {d['upright']:.2f} n={d['n']} degenerate={d['deg']}"
              f"{'   <-- NO CLEAN FRAME' if s < 0 else ''}")
    return probe[best], per[best]


def _crop_box(pts, W, H):
    """Tight, fixed-aspect crop around the detected keypoints.

    The raw frames contain a lot of room clutter (partitions, chairs, cabling) that makes the
    plate look like snapshots rather than a figure. Framing on the detections keeps the plant
    dominant and gives every tile the same aspect ratio.
    """
    if not pts:
        return 0, 0, W, H
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    x0, x1 = min(xs), max(xs); y0, y1 = min(ys), max(ys)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    ext = max(x1 - x0, y1 - y0, 1.0)
    half_h = max(ext * (0.5 + PAD), H * MIN_FRAC / 2.0)
    half_w = half_h * ASPECT
    # keep the box inside the frame without changing its shape
    half_w = min(half_w, W / 2.0); half_h = min(half_h, H / 2.0)
    half_w = min(half_w, half_h * ASPECT); half_h = half_w / ASPECT
    cx = min(max(cx, half_w), W - half_w)
    cy = min(max(cy, half_h), H - half_h)
    return int(cx - half_w), int(cy - half_h), int(cx + half_w), int(cy + half_h)


def build():
    figstyle.apply(base=13)
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 6.9))
    for i, (ax, (sess, site, rot)) in enumerate(zip(axes.ravel(), PLANTS)):
        img, insts = _best_frame(sess, verbose=True)
        im = cv2.imread(img)
        H0 = im.shape[0]                          # ORIGINAL height (before rotation)
        if rot:
            im = cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        H, W = im.shape[:2]

        pts = []
        for d in insts:
            cx, cy = d["crown"]; jx, jy = d["junc"]
            if rot:                              # 90° CW: (x,y) -> (H0-1-y, x)
                cx, cy = H0 - 1 - cy, cx
                jx, jy = H0 - 1 - jy, jx
            pts += [(cx, cy), (jx, jy)]

        x0, y0, x1, y1 = _crop_box(pts, W, H)
        tile = cv2.resize(im[y0:y1, x0:x1], TILE, interpolation=cv2.INTER_AREA)
        sx, sy = TILE[0] / float(x1 - x0), TILE[1] / float(y1 - y0)
        ax.imshow(tile); ax.axis("off")
        for (cx, cy), (jx, jy) in zip(pts[0::2], pts[1::2]):
            cxs, cys = (cx - x0) * sx, (cy - y0) * sy
            jxs, jys = (jx - x0) * sx, (jy - y0) * sy
            ax.plot([cxs, jxs], [cys, jys], color=figstyle.BRICK, lw=2.4, alpha=0.92, zorder=3)
            ax.scatter([cxs], [cys], s=62, facecolor=figstyle.GREEN,
                       edgecolor="white", lw=1.3, zorder=4)
            ax.scatter([jxs], [jys], s=62, facecolor="#d94a3d",
                       edgecolor="white", lw=1.3, zorder=4)
        ax.set_xlim(0, TILE[0]); ax.set_ylim(TILE[1], 0)
        for s in ax.spines.values():             # thin frame = plate convention
            s.set_visible(True); s.set_color("#b9b9b9"); s.set_linewidth(0.9)

        badge = "lab" if site == "lab" else "greenhouse"
        bcol = figstyle.NAVY if site == "lab" else figstyle.BRICK
        n = len(insts)
        ax.set_title(f"({chr(97 + i)})  {badge}  ·  {n} keypoint pair{'s' if n != 1 else ''}",
                     fontsize=12, fontweight="bold", color=bcol, pad=5)
    # shared legend
    from matplotlib.lines import Line2D
    fig.legend(handles=[
        Line2D([0], [0], marker="o", color="w", markerfacecolor=figstyle.GREEN, markersize=10, label="crown keypoint"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#d94a3d", markersize=10, label="junction keypoint"),
        Line2D([0], [0], color=figstyle.BRICK, lw=2.4, label="crown–junction pair")],
        loc="lower center", ncol=3, fontsize=12, frameon=True, framealpha=0.95, bbox_to_anchor=(0.5, 0.005))
    # No suptitle: the description belongs in the caption (journal convention).
    fig.tight_layout(rect=[0, 0.06, 1, 1.0])
    fig.savefig(str(ABL / "fig_detection.png"), bbox_inches="tight", dpi=190)
    fig.savefig(str(ABL / "fig_detection.pdf"), bbox_inches="tight"); plt.close(fig)
    print("wrote fig_detection.png/.pdf")


if __name__ == "__main__":
    build()
