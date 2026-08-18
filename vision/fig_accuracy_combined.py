"""Fig 5 (combined) — measurement accuracy on lab + greenhouse cohorts, showing the method
generalizes IN-SITU. Reads data/ablation/_results_combined.csv (site = lab | greenhouse).

SPLIT (2026-07-31): the agreement SCATTER is the only panel that has to be seen; the
Bland-Altman and the |error|-vs-length panels carry numbers that read perfectly well as text
(bias, limits of agreement, MAE) and the latter also duplicated a panel of the etiolation
figure. So this writes TWO files:

  fig_accuracy.png       -> MAIN: measured vs caliper, lab + greenhouse, OLS + identity
  fig_accuracy_supp.png  -> SUPPLEMENTARY: (a) Bland-Altman by site, (b) |error| vs length

Run:  .venv/Scripts/python.exe -m vision.fig_accuracy_combined
"""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
from scipy import stats

from vision import figstyle

ABL = Path("data/ablation")
LAB, GH = figstyle.NAVY, figstyle.BRICK          # lab = blue, greenhouse = vermilion


def _load():
    rows = [r for r in csv.DictReader(open(ABL / "_results_combined.csv", encoding="utf-8"))
            if r["gt_mm"] and r["L_full_mm"]]
    gt = np.array([float(r["gt_mm"]) for r in rows])
    ms = np.array([float(r["L_full_mm"]) for r in rows])
    site = np.array([r["site"] for r in rows])
    return gt, ms, site


def _stats(gt, ms):
    err = ms - gt
    return dict(n=len(gt), mae=np.mean(np.abs(err)), rmse=np.sqrt(np.mean(err**2)),
                bias=np.mean(err), r=stats.pearsonr(gt, ms)[0])


def build():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figstyle.apply(base=17)
    gt, ms, site = _load()
    is_gh = site == "greenhouse"
    err = ms - gt
    sd = np.std(err, ddof=1); bias = np.mean(err); loa = (bias - 1.96 * sd, bias + 1.96 * sd)
    sl, ic, r, _, _ = stats.linregress(gt, ms)
    S_lab = _stats(gt[~is_gh], ms[~is_gh]); S_gh = _stats(gt[is_gh], ms[is_gh])

    # ───── MAIN figure: agreement scatter + Bland-Altman, the conventional pairing ─────
    # A correlation scatter alone is not evidence of AGREEMENT — that is Bland & Altman's
    # whole point, and we quote r prominently — so the two belong together in the main text.
    figM, axM = plt.subplots(1, 2, figsize=(12.4, 5.7))
    a, b = axM[0], axM[1]
    hi = max(gt.max(), ms.max()) * 1.06
    a.plot([0, hi], [0, hi], ls=(0, (4, 3)), color="#9a9a9a", lw=1.4, zorder=1, label="identity")
    xs = np.linspace(gt.min(), gt.max(), 100)
    a.plot(xs, sl * xs + ic, color="#444", lw=2.0, zorder=2, label="OLS fit")
    a.scatter(gt[~is_gh], ms[~is_gh], s=48, facecolor=LAB, edgecolor="white", lw=0.7,
              zorder=3, label=f"lab ({S_lab['n']})")
    a.scatter(gt[is_gh], ms[is_gh], s=54, facecolor=GH, edgecolor="white", lw=0.7,
              marker="^", zorder=3, label=f"greenhouse ({S_gh['n']})")
    a.set_xlabel("Caliper reference (mm)"); a.set_ylabel("Robot measurement (mm)")
    a.set_xlim(0, hi); a.set_ylim(0, hi); a.set_aspect("equal")
    a.text(0.04, 0.97,
           f"lab: MAE {S_lab['mae']:.2f}, $r$ {S_lab['r']:.3f}\n"
           f"greenhouse: MAE {S_gh['mae']:.2f}, $r$ {S_gh['r']:.3f}",
           transform=a.transAxes, va="top", fontsize=13.5,
           bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#c9c9c9", lw=0.9))
    figstyle.legend(a, loc="lower right", fontsize=12.5)
    figstyle.panel_tag(a, "a", x=-0.16)

    # (b) Bland-Altman by site
    mean_ = (gt + ms) / 2
    b.axhline(bias, color="#444", lw=1.8); b.axhline(loa[0], color="#8a8a8a", ls=(0, (5, 3)), lw=1.5)
    b.axhline(loa[1], color="#8a8a8a", ls=(0, (5, 3)), lw=1.5)
    b.scatter(mean_[~is_gh], err[~is_gh], s=46, facecolor=LAB, edgecolor="white", lw=0.7, zorder=3)
    b.scatter(mean_[is_gh], err[is_gh], s=52, facecolor=GH, edgecolor="white", lw=0.7, marker="^", zorder=3)
    # Origin's closed box puts a spine on the right, so the labels are inset from it rather than
    # running up to the edge. Axes-fraction x keeps the inset constant whatever the data range.
    lbl = dict(transform=b.get_yaxis_transform(), ha="right", zorder=6,
               bbox=dict(boxstyle="square,pad=0.25", fc="white", ec="none", alpha=0.9))
    b.text(0.985, bias, f"bias {bias:+.1f}", va="center", fontsize=12.5, color="#333", **lbl)
    b.text(0.985, loa[1], f"+1.96 SD {loa[1]:+.1f}", va="bottom", fontsize=11.5, color="#666", **lbl)
    b.text(0.985, loa[0], f"−1.96 SD {loa[0]:+.1f}", va="top", fontsize=11.5, color="#666", **lbl)
    b.set_xlabel("Mean of caliper and robot (mm)"); b.set_ylabel("Robot − caliper (mm)")
    figstyle.panel_tag(b, "b", x=-0.17)

    figM.tight_layout(w_pad=2.4)
    figM.savefig(str(ABL / "fig_accuracy.png"), bbox_inches="tight", dpi=200)
    figM.savefig(str(ABL / "fig_accuracy.pdf"), bbox_inches="tight"); plt.close(figM)

    # ───── SUPPLEMENTARY: |error| vs length (kept out of the main text because Fig. 7b
    # already shows the same relation, split by etiolation class instead of by cohort) ─────
    figS, c = plt.subplots(figsize=(7.0, 5.4))
    c.scatter(gt[~is_gh], np.abs(err[~is_gh]), s=46, facecolor=LAB, edgecolor="white", lw=0.7,
              zorder=3, label="lab")
    c.scatter(gt[is_gh], np.abs(err[is_gh]), s=52, facecolor=GH, edgecolor="white", lw=0.7,
              marker="^", zorder=3, label="greenhouse")
    mae_all = np.mean(np.abs(err))
    c.axhline(mae_all, ls=(0, (4, 3)), color="#8a8a8a", lw=1.4)
    c.text(0.96, 0.96, f"overall MAE {mae_all:.1f} mm\n$n$ = {len(gt)} (35 plants)",
           transform=c.transAxes, va="top", ha="right", fontsize=13.5,
           bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#c9c9c9", lw=0.9))
    c.set_xlabel("Caliper length (mm)"); c.set_ylabel("Absolute error (mm)"); c.set_ylim(bottom=0)
    figstyle.legend(c, loc="upper left", fontsize=12.5)

    figS.tight_layout()
    figS.savefig(str(ABL / "fig_accuracy_supp.png"), bbox_inches="tight", dpi=200)
    figS.savefig(str(ABL / "fig_accuracy_supp.pdf"), bbox_inches="tight"); plt.close(figS)

    print(f"wrote fig_accuracy (MAIN: scatter + Bland-Altman) + fig_accuracy_supp (|err| vs length)")
    print(f"  lab MAE {S_lab['mae']:.2f} r{S_lab['r']:.3f} | gh MAE {S_gh['mae']:.2f} "
          f"r{S_gh['r']:.3f} | all MAE {mae_all:.2f}")
    print(f"  bias {bias:+.2f} mm, LoA [{loa[0]:+.1f}, {loa[1]:+.1f}] mm  "
          f"(for the text — no longer a main-text panel)")


if __name__ == "__main__":
    build()
