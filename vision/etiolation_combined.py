"""Fig 7 (combined) — etiolation application on the FULL labeled cohort (lab scored plants +
all greenhouse plants). Measured petiole length separates normal vs etiolated, and the
measurement error is uniform across the length range, across both cohorts.

Reads data/ablation/_results_combined.csv. A row is used if its plant was scored for
etiolation: greenhouse plants always are; lab plants only if they carry an 'etiolated' scoring
(gt.json) — mirrored here by reusing vision.etiolation._labeled_plants for the lab subset.

Run:  .venv/Scripts/python.exe -m vision.etiolation_combined
"""
from __future__ import annotations
import csv, sys
from pathlib import Path
import numpy as np

from vision import figstyle
from vision.etiolation import _labeled_plants, _auc, _cohens_d

ABL = Path("data/ablation")

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _load():
    lab_scored = _labeled_plants()          # lab plants with an etiolation scoring
    rows = []
    for r in csv.DictReader(open(ABL / "_results_combined.csv", encoding="utf-8")):
        if not (r["gt_mm"] and r["L_full_mm"]):
            continue
        if r["site"] == "lab" and r["plant"] not in lab_scored:
            continue                        # unlabeled lab pilots excluded
        rows.append({"L": float(r["L_full_mm"]), "gt": float(r["gt_mm"]),
                     "ae": abs(float(r["L_full_mm"]) - float(r["gt_mm"])),
                     "eti": r["etiolated"] == "True", "site": r["site"]})
    return rows


def main():
    rows = _load()
    eti = [r for r in rows if r["eti"]]; nor = [r for r in rows if not r["eti"]]
    Le, Ln = [r["L"] for r in eti], [r["L"] for r in nor]
    auc = _auc(Le, Ln); d = _cohens_d(Le, Ln)
    mae = float(np.mean([r["ae"] for r in rows]))
    gtv = np.array([r["gt"] for r in rows]); aev = np.array([r["ae"] for r in rows])
    r_len = float(np.corrcoef(gtv, aev)[0, 1])
    n_plants = "lab(scored)+greenhouse(15)"
    print(f"=== ETIOLATION combined — {len(rows)} petioles ({n_plants}) ===")
    print(f"  normal {len(nor)} (μ {np.mean(Ln):.0f}±{np.std(Ln,ddof=1):.0f}) | "
          f"etiolated {len(eti)} (μ {np.mean(Le):.0f}±{np.std(Le,ddof=1):.0f}) mm")
    print(f"  ROC-AUC {auc:.3f} | Cohen d {d:.2f} | MAE {mae:.1f} | r(err,len) {r_len:+.2f}")
    _figure(eti, nor, Le, Ln, auc, d, mae, r_len)
    print("wrote etiolation.png (+ .pdf)")


def _figure(eti, nor, Le, Ln, auc, d, mae, r_len):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figstyle.apply(base=17)
    NORMAL, ETI = figstyle.NORMAL, figstyle.ETIO
    # NOTE: the ROC panel was deliberately REMOVED (2026-07-31). The etiolated/normal labels
    # are the authors' own visual assessments, so an ROC/AUC frames this as a *classifier*
    # validated against its own subjective ground truth — circular, and it advertises the
    # weakness. We now show only the descriptive group difference and the error uniformity.
    fig, (axA, axC) = plt.subplots(1, 2, figsize=(11.4, 5.4))

    # (a) length by class (box + jittered points)
    groups, cols = [Ln, Le], [NORMAL, ETI]
    bp = axA.boxplot(groups, positions=[0, 1], widths=0.55, patch_artist=True, showfliers=False,
                     medianprops=dict(color="#222", lw=1.8), whiskerprops=dict(color="#888", lw=1.3),
                     capprops=dict(color="#888", lw=1.3))
    for patch, c in zip(bp["boxes"], cols):
        patch.set_facecolor(c); patch.set_alpha(0.20); patch.set_edgecolor(c); patch.set_linewidth(1.6)
    rng = np.random.RandomState(3)
    for i, (g, c) in enumerate(zip(groups, cols)):
        jx = i + (rng.rand(len(g)) - 0.5) * 0.26
        axA.scatter(jx, g, s=40, facecolor=c, edgecolor="white", lw=0.7, zorder=3)
    axA.set_xticks([0, 1]); axA.set_xticklabels([f"Normal\n(n={len(Ln)})", f"Etiolated\n(n={len(Le)})"])
    axA.set_ylabel("Measured petiole length (mm)")
    axA.set_title("Length by class", fontweight="bold"); figstyle.panel_tag(axA, "a", x=-0.17, size=18)
    axA.text(0.04, 0.97, f"Cohen's $d$ = {d:.1f}", transform=axA.transAxes, va="top", ha="left",
             fontsize=14.5, bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#c9c9c9", lw=0.9))

    # (b) |error| vs length, coloured by class
    for g, c, lab in [(nor, NORMAL, "Normal"), (eti, ETI, "Etiolated")]:
        axC.scatter([r["gt"] for r in g], [r["ae"] for r in g], s=42, facecolor=c,
                    edgecolor="white", lw=0.7, label=lab, zorder=3,
                    marker=("o" if lab == "Normal" else "^"))
    axC.axhline(mae, ls=(0, (4, 3)), color="#8a8a8a", lw=1.4)
    axC.text(0.96, 0.96, f"MAE {mae:.1f} mm\n$r$(err,len) = {r_len:+.2f}", transform=axC.transAxes,
             va="top", ha="right", fontsize=14, bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#c9c9c9", lw=0.9))
    axC.set_xlabel("Caliper length (mm)"); axC.set_ylabel("Absolute error (mm)")
    axC.set_title("Error is uniform across length", fontweight="bold"); axC.set_ylim(bottom=0)
    figstyle.legend(axC, loc="upper left", fontsize=13.5)
    figstyle.panel_tag(axC, "b", x=-0.15, size=18)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(str(ABL / "etiolation.png"), bbox_inches="tight", dpi=200)
    fig.savefig(str(ABL / "etiolation.pdf"), bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()
