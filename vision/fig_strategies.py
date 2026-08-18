"""Strategy comparison — the SAME petiole's 27 taught poses, four panels showing WHICH views
each selection strategy picks (passive / random / coverage-NBV / uncertainty-ours) and the
resulting length CI. Makes the ablation intuitive: coverage spreads to cover the scene,
uncertainty picks the views that shrink Var[L].

Run:  .venv/Scripts/python.exe -m vision.fig_strategies [plantNN pid K]
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vision import triangulate as tri, view_selection as vs
from vision import figstyle

ABL = Path("data/ablation")


def _look_at(pos, d):
    A = np.zeros((3, 3)); b = np.zeros(3)
    for C, di in zip(pos, d):
        di = di / (np.linalg.norm(di) + 1e-9); P = np.eye(3) - np.outer(di, di)
        A += P; b += P @ C
    return np.linalg.solve(A, b)


def _frustum(ax, C, R, color, tgt, f=0.05, w=0.038, h=0.027, lw=1.6):
    """A selected viewpoint, drawn as a SOLID camera cone.

    It used to be a bare wireframe, which disappeared into the 3-D grid lines and was easy to
    confuse with the sight line to the target — readers could not tell which mark meant
    "selected viewpoint". Filling the faces makes it read as one object at a glance.
    """
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    corners = [C + R @ np.array([sx * w, sy * h, f]) for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
    faces = [list(corners)] + [[C, corners[a], corners[b]] for a, b in [(0, 1), (1, 2), (2, 3), (3, 0)]]
    pc = Poly3DCollection(faces, facecolors=color, edgecolors="none", alpha=0.30)
    pc.set_zorder(5)
    ax.add_collection3d(pc)
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 0)]:            # crisp outline over the fill
        ax.plot(*zip(corners[a], corners[b]), color=color, lw=lw, zorder=6)
    for c in corners:
        ax.plot(*zip(C, c), color=color, lw=lw * 0.75, zorder=6)
    # sight line to the measured junction — dashed, so it cannot be mistaken for a frustum edge
    ax.plot([C[0], tgt[0]], [C[1], tgt[1]], [C[2], tgt[2]],
            color=color, lw=1.0, alpha=0.45, ls=(0, (3, 3)), zorder=4)


def _scene(sess, pid):
    """Everything one panel needs about a cohort/petiole: poses, orientations, endpoints."""
    intr, views, _ = tri.load_views(str(sess))
    pos = np.array([np.asarray(t, float) for (R, t) in views])
    xx = np.array([np.asarray(R, float)[:, 0] for (R, t) in views])
    yy = np.array([np.asarray(R, float)[:, 1] for (R, t) in views])
    zx = np.array([np.asarray(R, float)[:, 2] for (R, t) in views])
    tgt0 = _look_at(pos, zx)
    zx = np.array([z if np.dot(tgt0 - p, z) > 0 else -z for p, z in zip(pos, zx)])
    clicks = json.loads((Path(sess) / "mv_clicks.json").read_text(encoding="utf-8"))
    cr = [tuple(x) if x else None for x in clicks[pid]["crown"]]
    ju = [tuple(x) if x else None for x in clicks[pid]["junction"]]
    return dict(intr=intr, views=views, pos=pos, xx=xx, yy=yy, zx=zx,
                scale=float(np.linalg.norm(pos.max(0) - pos.min(0))),
                cr=cr, ju=ju,
                J=tri.triangulate_point(ju, intr, views),
                Cc=tri.triangulate_point(cr, intr, views))


# One colour for every panel. Each strategy already has its own panel with its own title, so a
# per-strategy colour carried no information, and a four-colour key is exactly what stops being
# readable in greyscale. Grey candidate dots against a single dark accent survives printing.
ACCENT = figstyle.NAVY


def _strategies(sc, K):
    return [("Passive (taught order)", ACCENT, vs.select_passive(sc["cr"], sc["ju"], K)),
            ("Random", ACCENT, vs.select_random(sc["cr"], sc["ju"], sc["views"], K, seed=1)),
            ("Coverage-NBV", ACCENT,
             vs.select_coverage(sc["cr"], sc["ju"], sc["intr"], sc["views"], K)),
            ("Uncertainty (ours)", ACCENT,
             vs.select_uncertainty(sc["cr"], sc["ju"], sc["intr"], sc["views"], K, n=200))]


def _place_badges(fig, panels, minsep=36.0, lift=22.0, obs_sep=52.0, cam_sep=30.0, verbose=False):
    """Draw the numbered badges and the "petiole" label so nothing overlaps.

    A badge used to sit at a fixed height above its camera, which collides whenever the
    selected viewpoints are clustered — exactly what the uncertainty policy does, so the most
    important panels were the least readable. Here the cameras are projected to screen
    coordinates, the badges are pushed apart in that 2-D space until they clear each other,
    and a leader line ties each badge back to its camera.

    Must be called after fig.canvas.draw(), so the 3-D projection is valid.
    """
    from mpl_toolkits.mplot3d import proj3d
    fig.canvas.draw()

    def to_px(ax, p):
        x2, y2, _ = proj3d.proj_transform(p[0], p[1], p[2], ax.get_proj())
        return np.array(ax.transData.transform((x2, y2)), float)

    def separate(movers, others, sep, rounds=400):
        """Push `movers` apart from each other and away from the fixed points `others`."""
        for _ in range(rounds):
            moved = False
            for i in range(len(movers)):
                for j in range(i + 1, len(movers)):
                    d = movers[i] - movers[j]
                    L = float(np.hypot(*d))
                    if L < sep:
                        if L < 1e-6:
                            d, L = np.array([1.0, 0.6]), 1.0
                        push = (sep - L) * 0.5 * d / L
                        movers[i] = movers[i] + push
                        movers[j] = movers[j] - push
                        moved = True
                for f, fs in others:
                    d = movers[i] - f
                    L = float(np.hypot(*d))
                    if L < fs:
                        if L < 1e-6:
                            d, L = np.array([0.0, 1.0]), 1.0
                        movers[i] = movers[i] + (fs - L) * d / L
                        moved = True
            if not moved:
                break
        return movers

    for ax, P, col, J in panels:
        anchor = [to_px(ax, p) for p in P]         # camera centres, in pixels
        # 1) badges: separate from one another, and keep clear of every camera marker/cone
        badge = separate([a + np.array([0.0, lift]) for a in anchor],
                         [(a, cam_sep) for a in anchor], minsep)
        # 2) the "petiole" text: placed last, avoiding both the badges and the cameras
        janch = to_px(ax, J)
        pet = separate([janch + np.array([0.0, lift])],
                       [(b, obs_sep) for b in badge] + [(a, cam_sep) for a in anchor], minsep)[0]
        if verbose:
            pb = min((float(np.hypot(*(badge[i] - badge[j])))
                      for i in range(len(badge)) for j in range(i + 1, len(badge))), default=999)
            po = min(float(np.hypot(*(pet - b))) for b in badge)
            pc = min(float(np.hypot(*(pet - a))) for a in anchor)
            ok = pb >= minsep - 1 and po >= obs_sep - 1 and pc >= cam_sep - 1
            print(f"    badge-badge {pb:5.1f} | petiole-badge {po:5.1f} | petiole-camera {pc:5.1f}"
                  f"{'' if ok else '   <-- STILL TIGHT'}")
        inv = ax.transData.inverted()
        for n, (a, b) in enumerate(zip(anchor, badge), 1):
            ax.annotate(str(n), xy=tuple(inv.transform(a)), xytext=tuple(inv.transform(b)),
                        xycoords="data", textcoords="data", color=col, fontsize=13,
                        fontweight="bold", ha="center", va="center", zorder=9,
                        bbox=dict(boxstyle="circle,pad=0.22", fc="white", ec=col, lw=1.2),
                        arrowprops=dict(arrowstyle="-", color=col, lw=0.9, alpha=0.75,
                                        shrinkA=0, shrinkB=7))
        ax.annotate("petiole", xy=tuple(inv.transform(janch)), xytext=tuple(inv.transform(pet)),
                    xycoords="data", textcoords="data", color=figstyle.BRICK, fontsize=12.5,
                    ha="center", va="center", zorder=9,
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85),
                    arrowprops=dict(arrowstyle="-", color=figstyle.BRICK, lw=0.9, alpha=0.7,
                                    shrinkA=0, shrinkB=4))


def _draw(ax, name, col, sel, sc, K, title_size=15):
    """Draws one panel; returns the selected camera positions so the badges can be laid out
    later, once the projection is known."""
    pos, scale, J, Cc = sc["pos"], sc["scale"], sc["J"], sc["Cc"]
    ci = vs.evaluate(sc["cr"], sc["ju"], sc["intr"], sc["views"], set(sel), gt_mm=None, n=300)["p95_mm"]
    ax.set_box_aspect((1, 1, 0.8))
    ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], color="#cfd4da", lw=1.0, alpha=0.7)
    ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], s=16, color="#9aa7b3", alpha=0.85, depthshade=False)
    picked = []
    for n, k in enumerate(sorted(sel), 1):
        R = np.column_stack([sc["xx"][k], sc["yy"][k], sc["zx"][k]])
        _frustum(ax, pos[k], R, col, J, f=scale*0.11, w=scale*0.08, h=scale*0.058)
        ax.scatter(*pos[k], s=52, color=col, edgecolor="white", lw=1.0, zorder=7)
        picked.append(pos[k])
    if Cc is not None and J is not None:
        ax.plot([Cc[0], J[0]], [Cc[1], J[1]], [Cc[2], J[2]], color=figstyle.BRICK, lw=3, zorder=5)
        ax.scatter(*Cc, s=40, color=figstyle.GREEN, edgecolor="white", lw=0.6, zorder=6)
    ax.scatter(*J, s=42, color=figstyle.BRICK, edgecolor="white", lw=0.6, zorder=6)
    # the "petiole" label is placed later by _place_badges, together with the badges, so it
    # cannot land on a camera cone (it used to be pinned at a fixed offset above the junction)
    cis = "not measurable" if (not np.isfinite(ci) or ci > 500) else f"CI = {ci:.0f} mm"
    ax.set_title(f"{name}   ({K} of {len(pos)} views)\n{cis}",
                 fontsize=title_size, fontweight="bold", color=col, pad=-2)
    ax.view_init(elev=22, azim=-58)
    # The Origin-style rcParams turn minor ticks on and make major ticks longer and thicker.
    # That reads well on a 2-D axis but turns a 3-D box into a mesh: ticks on three axes plus a
    # grid line at every one of them. Here the ticks are made small again and thinned out.
    from matplotlib.ticker import MaxNLocator, NullLocator
    ax.tick_params(labelsize=6, pad=-4, length=2, width=0.6)
    ax.tick_params(which='minor', length=0, width=0)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor((1, 1, 1, 0)); a.pane.set_edgecolor((0.92, 0.92, 0.92, 1))
        a.set_minor_locator(NullLocator())
        a.set_major_locator(MaxNLocator(4))
    ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
    ax.grid(True, alpha=0.12, lw=0.5)
    return picked, np.asarray(J, float)


def _key(n_pos, K):
    """Shared glyph key. Every entry must correspond to something actually drawn."""
    from matplotlib.lines import Line2D
    return [Line2D([0], [0], marker="o", color="w", markerfacecolor="#9aa7b3", markersize=11,
                   label="candidate viewpoint (taught pose)"),
            Line2D([0], [0], marker="^", color="w", markerfacecolor="#8f9aa6",
                   markeredgecolor="#4a4a4a", markeredgewidth=1.3, markersize=13,
                   label=f"selected viewpoint: camera cone + numbered badge 1–{K}"),
            Line2D([0], [0], color=figstyle.BRICK, lw=3.2,
                   label="petiole (green crown → red junction)"),
            Line2D([0], [0], color="#8a8a8a", lw=1.2, ls=(0, (3, 3)),
                   label="camera's sight line to the measured junction")]


def build_2row(lab=("plant19", "3"), gh=("greenhouse_p12", "3"), K=4, out="fig_strategies_2row"):
    """Fig. 4 — both cohorts, one row each, four strategies across.

    Laid out 2 rows x 4 columns (not 4x2 stacked) so the figure is WIDE rather than a
    ~1:2.3 portrait: the old stacked version was about 12.7 in tall at 0.85\\linewidth and
    overflowed the page.
    """
    figstyle.apply(base=12)
    rows = [("A", "Laboratory", ABL / lab[0], lab[1]),
            ("B", "Greenhouse", Path("data") / gh[0], gh[1])]
    fig = plt.figure(figsize=(19.6, 10.4))
    # left margin holds the rotated cohort label; putting it above the row collided with the
    # first panel's two-line title.
    gs = fig.add_gridspec(2, 4, top=0.93, bottom=0.115, left=0.048, right=0.99,
                          hspace=0.26, wspace=0.02)
    panels = []
    for r, (tag, cohort, sess, pid) in enumerate(rows):
        sc = _scene(sess, pid)
        for c, (name, col, sel) in enumerate(_strategies(sc, K)):
            ax = fig.add_subplot(gs[r, c], projection="3d")
            picked, J = _draw(ax, name, col, sel, sc, K)
            panels.append((ax, picked, col, J))
        p = gs[r, 0].get_position(fig)
        fig.text(0.016, (p.y0 + p.y1) / 2, f"({tag})  {cohort}",
                 fontsize=18, fontweight="bold", color=figstyle.NAVY,
                 rotation=90, va="center", ha="center")
    fig.legend(handles=_key(None, K), loc="lower center", ncol=4, fontsize=13.5, frameon=True,
               framealpha=0.95, bbox_to_anchor=(0.5, 0.005), handlelength=2.0,
               columnspacing=2.6, labelspacing=0.5, borderpad=0.7)
    _place_badges(fig, panels, verbose=True)
    fig.savefig(str(ABL / f"{out}.png"), bbox_inches="tight", dpi=200)
    fig.savefig(str(ABL / f"{out}.pdf"), bbox_inches="tight"); plt.close(fig)
    print(f"wrote {out}.png/.pdf  (lab {lab[0]}/{lab[1]}, greenhouse {gh[0]}/{gh[1]}, K={K})")


def build(plant="plant19", pid="3", K=4, sessdir=None, out="fig_strategies", title_suffix="",
          show_suptitle=True, show_legend=True):
    figstyle.apply(base=12)
    # poses from load_views so units (mm) match the triangulated crown/junction
    sess = Path(sessdir) if sessdir else (ABL / plant)
    intr, views, _ = tri.load_views(str(sess))
    pos = np.array([np.asarray(t, float) for (R, t) in views])
    xx = np.array([np.asarray(R, float)[:, 0] for (R, t) in views])
    yy = np.array([np.asarray(R, float)[:, 1] for (R, t) in views])
    zx = np.array([np.asarray(R, float)[:, 2] for (R, t) in views])
    tgt0 = _look_at(pos, zx)
    zx = np.array([z if np.dot(tgt0 - p, z) > 0 else -z for p, z in zip(pos, zx)])
    scale = float(np.linalg.norm(pos.max(0) - pos.min(0)))          # scene size for frustum

    clicks = json.loads((sess / "mv_clicks.json").read_text(encoding="utf-8"))
    cr = [tuple(x) if x else None for x in clicks[pid]["crown"]]
    ju = [tuple(x) if x else None for x in clicks[pid]["junction"]]
    J = tri.triangulate_point(ju, intr, views)
    Cc = tri.triangulate_point(cr, intr, views)

    # Same single accent as _strategies(): the panel title already names the strategy, so the
    # colour was redundant, and it is the first thing to fail in a greyscale print.
    strategies = [
        ("Passive (taught order)", ACCENT, vs.select_passive(cr, ju, K)),
        ("Random", ACCENT, vs.select_random(cr, ju, views, K, seed=1)),
        ("Coverage-NBV", ACCENT, vs.select_coverage(cr, ju, intr, views, K)),
        ("Uncertainty (ours)", ACCENT, vs.select_uncertainty(cr, ju, intr, views, K, n=200)),
    ]
    fig = plt.figure(figsize=(10.6, 9.4))
    for i, (name, col, sel) in enumerate(strategies, 1):
        ci = vs.evaluate(cr, ju, intr, views, set(sel), gt_mm=None, n=300)["p95_mm"]
        ax = fig.add_subplot(2, 2, i, projection="3d")
        ax.set_box_aspect((1, 1, 0.8))
        # the full pool of 27 candidate viewpoints (grey) + taught path
        ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], color="#cfd4da", lw=1.0, alpha=0.7)
        ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], s=16, color="#9aa7b3", alpha=0.85, depthshade=False)
        # selected views highlighted + numbered
        for n, k in enumerate(sorted(sel), 1):
            R = np.column_stack([xx[k], yy[k], zx[k]])
            _frustum(ax, pos[k], R, col, J, f=scale*0.11, w=scale*0.08, h=scale*0.058)
            ax.scatter(*pos[k], s=52, color=col, edgecolor="white", lw=1.0, zorder=7)
            ax.text(pos[k][0], pos[k][1], pos[k][2] + scale*0.055, str(n), color=col,
                    fontsize=14, fontweight="bold", ha="center", va="center", zorder=8,
                    bbox=dict(boxstyle="circle,pad=0.22", fc="white", ec=col, lw=1.2))
        # petiole (crown = green, junction = red)
        if Cc is not None and J is not None:
            ax.plot([Cc[0], J[0]], [Cc[1], J[1]], [Cc[2], J[2]], color=figstyle.BRICK, lw=3, zorder=5)
            ax.scatter(*Cc, s=40, color=figstyle.GREEN, edgecolor="white", lw=0.6, zorder=6)
            ax.text(J[0], J[1], J[2] + scale*0.06, "petiole", color=figstyle.BRICK, fontsize=12.5, ha="center")
        ax.scatter(*J, s=42, color=figstyle.BRICK, edgecolor="white", lw=0.6, zorder=6)
        cis = "not measurable" if (not np.isfinite(ci) or ci > 500) else f"CI = {ci:.0f} mm"
        ax.set_title(f"{name}   ({K} of {len(pos)} views)\n{cis}", fontsize=15, fontweight="bold", color=col, pad=-2)
        ax.view_init(elev=22, azim=-58)
        # Same thinning as the two-row variant: the Origin-style rcParams add minor ticks and
        # thicken the major ones, which on a 3-D box becomes a mesh of grid lines and a comb of
        # tick marks along all three edges.
        from matplotlib.ticker import MaxNLocator, NullLocator
        ax.tick_params(labelsize=6, pad=-4, length=2, width=0.6)
        ax.tick_params(which="minor", length=0, width=0)
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.pane.set_facecolor((1, 1, 1, 0)); a.pane.set_edgecolor((0.92, 0.92, 0.92, 1))
            a.set_minor_locator(NullLocator())
            a.set_major_locator(MaxNLocator(4))
        ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
        ax.grid(True, alpha=0.12, lw=0.5)
    if show_suptitle:
        fig.suptitle("Which viewpoints each strategy selects, for the same petiole" + title_suffix,
                     fontsize=16.5, y=0.995, fontweight="bold")
    # shared glyph key (so the figure reads without the caption)
    from matplotlib.lines import Line2D
    # The key glyph for a selected viewpoint must LOOK like the mark used in the panels (a
    # filled camera cone). It used to be a grey square on a line, which resembled nothing in
    # the plot and left readers unable to find the selected viewpoints at all.
    key = [Line2D([0], [0], marker="o", color="w", markerfacecolor="#9aa7b3", markersize=11,
                  label=f"candidate viewpoint ({len(pos)} taught poses)"),
           Line2D([0], [0], marker="^", color="w", markerfacecolor="#8f9aa6",
                  markeredgecolor="#4a4a4a", markeredgewidth=1.3, markersize=13,
                  label=f"selected viewpoint: camera cone + numbered badge 1–{K}"),
           Line2D([0], [0], color=figstyle.BRICK, lw=3.2, label="petiole (green crown → red junction)"),
           Line2D([0], [0], color="#8a8a8a", lw=1.2, ls=(0, (3, 3)),
                  label="camera's sight line to the measured junction")]
    if show_legend:
        fig.legend(handles=key, loc="lower center", ncol=2, fontsize=13.5, frameon=True,
                   framealpha=0.95, bbox_to_anchor=(0.5, -0.015), handlelength=2.0,
                   columnspacing=2.4, labelspacing=0.5, borderpad=0.7)
    fig.tight_layout(rect=[0, 0.10 if show_legend else 0.01, 1, 0.96 if show_suptitle else 0.99])
    fig.savefig(str(ABL / f"{out}.png"), bbox_inches="tight", dpi=200)
    fig.savefig(str(ABL / f"{out}.pdf"), bbox_inches="tight"); plt.close(fig)
    print(f"wrote {out}.png/.pdf ({sess.name}/{pid}, K={K})")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "2row":                       # Fig. 4 as used in the paper
        build_2row()
    else:
        build(a[0] if len(a) > 0 else "plant19", a[1] if len(a) > 1 else "3",
              int(a[2]) if len(a) > 2 else 4)
