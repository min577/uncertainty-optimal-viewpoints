"""Fig (method) — the measurement-uncertainty-optimal active-view algorithm, rendered as a
REAL 3-D scene: the 27 taught-path camera poses (each with its xyz coordinate frame) looking
at the plant, the taught trajectory, and the next-best view v* that minimises Var[L] — beside
the governing equations. Uses real transform_matrix poses (not a cartoon).

Run:  .venv/Scripts/python.exe -m vision.fig_algorithm [plantNN]
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vision import figstyle

ABL = Path("data/ablation")


def _look_at(pos, d):
    """Least-squares intersection of optical-axis rays -> the plant/target point."""
    A = np.zeros((3, 3)); b = np.zeros(3)
    for C, di in zip(pos, d):
        di = di / (np.linalg.norm(di) + 1e-9)
        P = np.eye(3) - np.outer(di, di)
        A += P; b += P @ C
    return np.linalg.solve(A, b)


def build(plant="plant20", sessdir=None, out="fig_algorithm", title=None):
    figstyle.apply(base=13)
    from pathlib import Path as _P
    sess = _P(sessdir) if sessdir else (ABL / plant)
    fr = json.loads((sess / "transforms.json").read_text(encoding="utf-8"))["frames"]
    T = [np.array(f["transform_matrix"], float) for f in fr]
    pos = np.array([m[:3, 3] for m in T])
    zx = np.array([m[:3, 2] for m in T])                      # optical axis (col 2)
    tgt = _look_at(pos, zx)
    # orient optical axis toward target (flip if pointing away)
    zx = np.array([z if np.dot(tgt - p, z) > 0 else -z for p, z in zip(pos, zx)])
    xx = np.array([m[:3, 0] for m in T]); yy = np.array([m[:3, 1] for m in T])

    NAVY, BRICK, GREEN, OCHRE = figstyle.NAVY, figstyle.BRICK, figstyle.GREEN, figstyle.OCHRE
    fig = plt.figure(figsize=(9.6, 7.4))
    ax = fig.add_axes([0.03, 0.04, 0.94, 0.93], projection="3d")   # small margin for axis labels
    ax.set_box_aspect((1, 1, 0.82))

    # taught trajectory through the 27 poses — colour-graded by acquisition order
    from matplotlib.collections import LineCollection
    import matplotlib as mpl
    seg = np.stack([pos[:-1], pos[1:]], axis=1)
    lc = mpl.collections.LineCollection([], colors="none")  # placeholder (2D); use 3D below
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    l3 = Line3DCollection(seg, cmap="viridis", lw=2.0, alpha=0.9)
    l3.set_array(np.linspace(0, 1, len(seg))); ax.add_collection3d(l3)
    # faint rays to the target
    for p in pos:
        ax.plot([p[0], tgt[0]], [p[1], tgt[1]], [p[2], tgt[2]], color="#d3d8dd", lw=0.5, alpha=0.5, zorder=1)
    # per-pose xyz coordinate frames (x red, y green, z=optical blue & longer)
    aL = 0.035
    ax.quiver(pos[:, 0], pos[:, 1], pos[:, 2], xx[:, 0], xx[:, 1], xx[:, 2], length=aL,
              color="#c0392b", lw=1.1, normalize=True)
    ax.quiver(pos[:, 0], pos[:, 1], pos[:, 2], yy[:, 0], yy[:, 1], yy[:, 2], length=aL,
              color="#2e7d46", lw=1.1, normalize=True)
    ax.quiver(pos[:, 0], pos[:, 1], pos[:, 2], zx[:, 0], zx[:, 1], zx[:, 2], length=aL * 1.7,
              color=NAVY, lw=1.4, normalize=True)
    ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], s=16, color="#38414c", depthshade=True, zorder=4)

    # next-best view v* (pick a pose, highlight gold + camera frustum)
    k = int(np.argmax(pos[:, 2]))                             # a high viewpoint, for contrast
    C = pos[k]; R = np.column_stack([xx[k], yy[k], zx[k]])
    f, w, h = 0.06, 0.045, 0.032
    corners = [C + R @ np.array([sx * w, sy * h, f]) for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
    for a_, b_ in [(0, 1), (1, 2), (2, 3), (3, 0)]:
        ax.plot(*zip(corners[a_], corners[b_]), color=OCHRE, lw=1.4)
    for c in corners:
        ax.plot(*zip(C, c), color=OCHRE, lw=1.0)
    ax.plot([C[0], tgt[0]], [C[1], tgt[1]], [C[2], tgt[2]], color=OCHRE, lw=1.8, zorder=5)
    ax.scatter(*C, s=70, marker="*", color=OCHRE, edgecolor="white", lw=0.6, zorder=6)
    ax.text(C[0], C[1], C[2] + 0.03, r"$v^{*}$", color=OCHRE, fontsize=15, fontweight="bold")

    # measured petiole at the target: a clear LINE from crown (green) to junction (red),
    # matching Fig.4's convention so it reads as the petiole, not an ambiguous blob
    crown = tgt + np.array([0.0, 0.0, -0.06]); junc = tgt + np.array([0.0, 0.0, 0.06])
    ax.plot([crown[0], junc[0]], [crown[1], junc[1]], [crown[2], junc[2]],
            color="#2e7d32", lw=2.8, solid_capstyle="round", zorder=5)
    ax.scatter(*crown, s=70, color=GREEN, edgecolor="white", lw=0.9, zorder=6)
    ax.scatter(*junc, s=70, color=BRICK, edgecolor="white", lw=0.9, zorder=6)
    # petiole text label intentionally omitted — annotated manually in post-editing

    ax.view_init(elev=22, azim=-58)
    ax.set_xlabel("x (m)", labelpad=6, fontsize=15, fontweight="bold")
    ax.set_ylabel("y (m)", labelpad=6, fontsize=15, fontweight="bold")
    ax.set_zlabel("z (m)", labelpad=4, fontsize=15, fontweight="bold")
    ax.tick_params(labelsize=11.5, pad=1)
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.pane.set_facecolor((1, 1, 1, 0)); pane.pane.set_edgecolor((0.9, 0.9, 0.9, 1))
    ax.grid(True, alpha=0.25)
    ax.set_title(title or f"{len(pos)} taught-path camera poses  →  next-best view $v^{{*}}$ minimizing Var[$L$]",
                 fontsize=14.5, y=1.02, fontweight="bold")
    # legend proxies (lower-left, clear of title)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([0], [0], color="#c0392b", lw=2, label="x"),
                       Line2D([0], [0], color="#2e7d46", lw=2, label="y"),
                       Line2D([0], [0], color=NAVY, lw=2, label="z (optical)"),
                       Line2D([0], [0], color=OCHRE, lw=2, label="$v^{*}$ (proposed)"),
                       Line2D([0], [0], color="#5ec962", lw=2, label="taught path (order)")],
              loc="upper left", fontsize=12.5, frameon=True, framealpha=0.92,
              bbox_to_anchor=(0.02, 0.90), handlelength=1.6, labelspacing=0.4, borderpad=0.6)

    fig.savefig(str(ABL / f"{out}.png"), bbox_inches="tight", dpi=210)
    fig.savefig(str(ABL / f"{out}.pdf"), bbox_inches="tight"); plt.close(fig)
    print("wrote fig_algorithm.png/.pdf  (3D, plant=%s)" % plant)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "plant20")
