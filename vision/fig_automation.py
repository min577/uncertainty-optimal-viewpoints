"""Fig 10 — fully-autonomous measurement, a polished 3-panel figure (not a lone scatter):
  (a) automatic vs caliper with OLS fit + 95% band + identity,
  (b) automatic vs manual (isolates the error added by detection alone),
  (c) error distribution.
Large Times New Roman fonts. Reads data/ablation/_auto_validate.csv.

Run:  .venv/Scripts/python.exe -m vision.fig_automation
"""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
from scipy import stats

from vision import figstyle

ABL = Path("data/ablation")


def _scatter_fit(ax, x, y, col, lab_stats, xlabel, ylabel, site=None):
    hi = max(x.max(), y.max()) * 1.06
    ax.plot([0, hi], [0, hi], ls=(0, (4, 3)), color="#9a9a9a", lw=1.4, zorder=1)
    sl, ic, r, _, _ = stats.linregress(x, y)
    xs = np.linspace(x.min(), x.max(), 100); yhat = sl * xs + ic
    n = len(x); sxx = np.sum((x - x.mean()) ** 2); se = np.sqrt(np.sum((y - (sl * x + ic)) ** 2) / (n - 2))
    band = stats.t.ppf(0.975, n - 2) * se * np.sqrt(1 / n + (xs - x.mean()) ** 2 / sxx)
    ax.fill_between(xs, yhat - band, yhat + band, color="#8a8a8a", alpha=0.10, zorder=1)
    ax.plot(xs, yhat, color="#444", lw=2.0, zorder=2)
    if site is None:
        ax.scatter(x, y, s=52, facecolor=col, edgecolor="white", lw=0.8, zorder=3)
    else:
        lab = site == "lab"
        ax.scatter(x[lab], y[lab], s=50, facecolor=figstyle.NAVY, edgecolor="white", lw=0.7,
                   zorder=3, label="lab")
        ax.scatter(x[~lab], y[~lab], s=56, facecolor=figstyle.BRICK, edgecolor="white", lw=0.7,
                   marker="^", zorder=3, label="greenhouse")
    mae = np.mean(np.abs(y - x))
    ax.text(0.04, 0.97, lab_stats.format(n=n, r=r, mae=mae), transform=ax.transAxes, va="top",
            fontsize=14.5, bbox=dict(boxstyle="round,pad=0.45", fc="white", ec="#c9c9c9", lw=0.9))
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_xlim(0, hi); ax.set_ylim(0, hi); ax.set_aspect("equal")


def _load_rows():
    """Combined lab + greenhouse auto-validation rows, each tagged with its site."""
    rows = []
    for fn, site in [("_auto_validate.csv", "lab"), ("_auto_validate_greenhouse.csv", "greenhouse")]:
        p = ABL / fn
        if not p.exists():
            continue
        for r in csv.DictReader(open(p, encoding="utf-8")):
            if r["matched"] == "True" and r["auto_len"] and r["gt"]:
                r["site"] = site
                rows.append(r)
    return rows


def build():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figstyle.apply(base=17)
    NAVY, GREEN, BRICK = figstyle.NAVY, figstyle.GREEN, figstyle.BRICK
    rows = _load_rows()
    gt = np.array([float(r["gt"]) for r in rows]); au = np.array([float(r["auto_len"]) for r in rows])
    man = np.array([float(r["manual_len"]) if r["manual_len"] else np.nan for r in rows])
    site = np.array([r["site"] for r in rows])
    m = np.isfinite(man)
    err = au - gt

    # Two panels. The error histogram that used to sit in (c) said nothing the two scatters and
    # the reported MAE do not already say, and a third panel shrinks the two that carry the
    # comparison.
    fig, ax = plt.subplots(1, 2, figsize=(11.6, 5.4))
    _scatter_fit(ax[0], gt, au, NAVY, "$n$ = {n}\n$r$ = {r:.3f}\nMAE = {mae:.1f} mm",
                 "Caliper reference (mm)", "Automatic measurement (mm)", site=site)
    figstyle.legend(ax[0], loc="lower right", fontsize=12.5)
    figstyle.panel_tag(ax[0], "a", x=-0.16)

    _scatter_fit(ax[1], man[m], au[m], GREEN, "$n$ = {n}\n$r$ = {r:.3f}\nMAE = {mae:.1f} mm",
                 "Manual measurement (mm)", "Automatic measurement (mm)", site=site[m])
    ax[1].set_title("Error added by detection alone", fontsize=15)
    figstyle.panel_tag(ax[1], "b", x=-0.16)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(str(ABL / "fig_automation.png"), bbox_inches="tight", dpi=200)
    fig.savefig(str(ABL / "fig_automation.pdf"), bbox_inches="tight"); plt.close(fig)
    print(f"wrote fig_automation.png/.pdf | auto-vs-caliper MAE {np.mean(np.abs(err)):.1f}")


if __name__ == "__main__":
    build()
