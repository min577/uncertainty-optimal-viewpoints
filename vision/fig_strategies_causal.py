"""Figure 3, CAUSAL re-draw (2026-08-27 audit).

fig_strategies.py's "Uncertainty (ours)" panel picks views with view_selection.
select_uncertainty, which scores an unvisited candidate from its REAL click -- oracle
information a robot does not have. This is the same figure (2 rows x 4 strategies, same
example petioles, same K=4), redrawn with select_uncertainty_causal, which scores a candidate
only from the forward projection of the current estimate, never from its own observation.
Passive/random/coverage are untouched (no such leak).

Run:  .venv/Scripts/python.exe -m vision.fig_strategies_causal
Out:  data/ablation/fig_strategies_2row_causal.png / .pdf
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vision import triangulate as tri, view_selection as vs
from vision import figstyle
from vision.fig_strategies import _scene, _draw, _place_badges, _key, ACCENT

ABL = Path("data/ablation")


def _strategies_causal(sc, K):
    return [("Passive (taught order)", ACCENT, vs.select_passive(sc["cr"], sc["ju"], K)),
            ("Random", ACCENT, vs.select_random(sc["cr"], sc["ju"], sc["views"], K, seed=1)),
            ("Coverage-NBV", ACCENT,
             vs.select_coverage(sc["cr"], sc["ju"], sc["intr"], sc["views"], K)),
            ("Uncertainty (ours)", ACCENT,
             vs.select_uncertainty_causal(sc["cr"], sc["ju"], sc["intr"], sc["views"], K, n=200))]


def build_2row(lab=("plant19", "3"), gh=("greenhouse_p9", "2"), K=4,
              out="fig_strategies_2row_causal"):
    figstyle.apply(base=12)
    rows = [("A", "Laboratory", ABL / lab[0], lab[1]),
            ("B", "Greenhouse", Path("data") / gh[0], gh[1])]
    # the .docx reserves aspect 1.61764 (6404610x3959225 EMU) for Figure 3, verified directly
    # from the drawing XML
    fig = plt.figure(figsize=(19.6, 19.6 / 1.61764))
    gs = fig.add_gridspec(2, 4, top=0.93, bottom=0.115, left=0.048, right=0.99,
                          hspace=0.26, wspace=0.02)
    panels = []
    for r, (tag, cohort, sess, pid) in enumerate(rows):
        sc = _scene(sess, pid)
        for c, (name, col, sel) in enumerate(_strategies_causal(sc, K)):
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
    fig.savefig(str(ABL / f"{out}.png"), bbox_inches=None, dpi=600)
    fig.savefig(str(ABL / f"{out}.pdf"), bbox_inches=None); plt.close(fig)
    print(f"wrote {out}.png/.pdf  (lab {lab[0]}/{lab[1]}, greenhouse {gh[0]}/{gh[1]}, K={K})")


if __name__ == "__main__":
    build_2row()
