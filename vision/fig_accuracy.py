"""Fig 5 — measurement accuracy, a polished 3-panel figure (not a lone scatter):
  (a) measured vs caliper with OLS fit + 95% band + identity line (normal/etiolated),
  (b) Bland-Altman agreement (bias + limits of agreement),
  (c) error distribution.
Large Times New Roman fonts, restrained palette. Reads data/ablation/_results.csv.

Run:  .venv/Scripts/python.exe -m vision.fig_accuracy
"""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
from scipy import stats

from vision import figstyle

ABL = Path("data/ablation")


def _load():
    rows = [r for r in csv.DictReader(open(ABL / "_results.csv", encoding="utf-8"))
            if r["gt_mm"] and r["L_full_mm"]]
    gt = np.array([float(r["gt_mm"]) for r in rows])
    ms = np.array([float(r["L_full_mm"]) for r in rows])
    eti = np.array([r["etiolated"] == "True" for r in rows])
    return gt, ms, eti


def build():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figstyle.apply(base=17)
    NAVY, ETI, BRICK, GREY = figstyle.NORMAL, figstyle.ETIO, figstyle.BRICK, figstyle.GREY
    gt, ms, eti = _load()
    err = ms - gt
    mae = np.mean(np.abs(err)); rmse = np.sqrt(np.mean(err ** 2)); bias = np.mean(err)
    sd = np.std(err, ddof=1); loa = (bias - 1.96 * sd, bias + 1.96 * sd)
    sl, ic, r, _, _ = stats.linregress(gt, ms)

    fig, ax = plt.subplots(1, 3, figsize=(16.5, 5.4))

    # (a) scatter + fit + band + identity
    a = ax[0]
    hi = max(gt.max(), ms.max()) * 1.06
    a.plot([0, hi], [0, hi], ls=(0, (4, 3)), color="#9a9a9a", lw=1.4, zorder=1, label="identity")
    xs = np.linspace(gt.min(), gt.max(), 100)
    yhat = sl * xs + ic
    # 95% mean-prediction band
    n = len(gt); sxx = np.sum((gt - gt.mean()) ** 2); s_err = np.sqrt(np.sum((ms - (sl * gt + ic)) ** 2) / (n - 2))
    band = stats.t.ppf(0.975, n - 2) * s_err * np.sqrt(1 / n + (xs - gt.mean()) ** 2 / sxx)
    a.fill_between(xs, yhat - band, yhat + band, color=NAVY, alpha=0.13, zorder=1)
    a.plot(xs, yhat, color=NAVY, lw=2.2, zorder=2, label="OLS fit")
    a.scatter(gt[~eti], ms[~eti], s=55, facecolor=NAVY, edgecolor="white", lw=0.8, zorder=3, label="normal")
    a.scatter(gt[eti], ms[eti], s=60, facecolor=ETI, edgecolor="white", lw=0.8, marker="^", zorder=3, label="etiolated")
    a.set_xlabel("Caliper reference (mm)"); a.set_ylabel("Robot measurement (mm)")
    a.set_xlim(0, hi); a.set_ylim(0, hi); a.set_aspect("equal")
    a.text(0.04, 0.97, f"$n$ = {n}\n$r$ = {r:.3f}\nMAE = {mae:.2f} mm\nRMSE = {rmse:.1f} mm",
           transform=a.transAxes, va="top", fontsize=14.5,
           bbox=dict(boxstyle="round,pad=0.45", fc="white", ec="#c9c9c9", lw=0.9))
    figstyle.legend(a, loc="lower right", fontsize=13)
    figstyle.panel_tag(a, "a", x=-0.16)

    # (b) Bland-Altman
    b = ax[1]
    mean_ = (gt + ms) / 2
    b.axhline(bias, color=NAVY, lw=1.8); b.axhline(loa[0], color=BRICK, ls=(0, (5, 3)), lw=1.6)
    b.axhline(loa[1], color=BRICK, ls=(0, (5, 3)), lw=1.6)
    b.scatter(mean_[~eti], err[~eti], s=52, facecolor=NAVY, edgecolor="white", lw=0.8, zorder=3)
    b.scatter(mean_[eti], err[eti], s=58, facecolor=ETI, edgecolor="white", lw=0.8, marker="^", zorder=3)
    xr = b.get_xlim()[1]
    b.text(xr, bias, f" bias {bias:+.1f}", va="center", ha="right", fontsize=13, color=NAVY,
           bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    b.text(xr, loa[1], f" +1.96 SD {loa[1]:+.1f}", va="bottom", ha="right", fontsize=12, color=BRICK)
    b.text(xr, loa[0], f" −1.96 SD {loa[0]:+.1f}", va="top", ha="right", fontsize=12, color=BRICK)
    b.set_xlabel("Mean of caliper and robot (mm)"); b.set_ylabel("Robot − caliper (mm)")
    figstyle.panel_tag(b, "b", x=-0.17)

    # (c) error distribution
    c = ax[2]
    bins = np.linspace(err.min() - 2, err.max() + 2, 18)
    c.hist(err, bins=bins, color=NAVY, alpha=0.72, edgecolor="white")
    c.axvline(bias, color=BRICK, lw=2, ls=(0, (5, 3)))
    xg = np.linspace(err.min() - 2, err.max() + 2, 200)
    scale = len(err) * (bins[1] - bins[0])
    c.plot(xg, scale * stats.norm.pdf(xg, bias, sd), color="#333", lw=1.8)
    c.text(0.96, 0.96, f"bias {bias:+.1f}\nSD {sd:.1f} mm", transform=c.transAxes, va="top", ha="right",
           fontsize=14, bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#c9c9c9", lw=0.9))
    c.set_xlabel("Measurement error (mm)"); c.set_ylabel("Petioles")
    figstyle.panel_tag(c, "c", x=-0.15)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(str(ABL / "fig_accuracy.png"), bbox_inches="tight", dpi=200)
    fig.savefig(str(ABL / "fig_accuracy.pdf"), bbox_inches="tight"); plt.close(fig)
    print(f"wrote fig_accuracy.png/.pdf | MAE {mae:.2f} r {r:.3f} LoA [{loa[0]:.1f},{loa[1]:.1f}]")


if __name__ == "__main__":
    build()
