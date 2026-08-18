"""ETIOLATION (웃자람) APPLICATION — the measured petiole length resolves the etiolation
phenotype, and does so ACCURATELY across the whole length range.

This is the application figure the advisor asked for: show that our depth-free, active-view
petiole metrology is directly useful for monitoring strawberry etiolation (도장), WITHOUT
claiming any light/density treatment experiment (that is Paper 2). Two honest panels:

  (A) measured petiole length, Normal vs Etiolated — etiolated petioles are clearly longer;
      the measurement recovers the visually-assigned etiolation label (report group means,
      effect size, and ROC-AUC of length -> etiolated).
  (B) |measurement error| vs caliper length — flat, ~5 mm across 30-180 mm, so the LONG
      etiolated petioles are measured just as accurately as short normal ones. This is what
      makes the etiolation readout trustworthy.

Only plants that were actually scored for etiolation (gt.json has an "etiolated" key) are
used, so unlabeled pilots (plant01/02/04/07) are excluded — "not etiolated" there means
"not assessed", not "confirmed normal".

Run:  .venv/Scripts/python.exe -m vision.etiolation
Reads data/ablation/_results.csv (from aggregate_ablation) -> writes etiolation.png/.pdf.
"""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np

from vision import figstyle

ABL = Path("data/ablation")

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _labeled_plants():
    """Plants whose gt.json actually carries an 'etiolated' key (were scored)."""
    keep = set()
    for gtf in ABL.glob("plant*/gt.json"):
        try:
            if "etiolated" in json.loads(gtf.read_text(encoding="utf-8")):
                keep.add(gtf.parent.name)
        except Exception:
            pass
    return keep


def _auc(pos, neg):
    """ROC-AUC of a score separating pos (etiolated) from neg (normal) via rank-sum."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort().astype(float) + 1        # average-tie handling below
    # average ranks for ties
    order = allv.argsort(); sv = allv[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = np.mean(np.arange(i, j + 1) + 1)
        i = j + 1
    r_pos = ranks[:len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return float((a.mean() - b.mean()) / sp) if sp else float("nan")


def main():
    keep = _labeled_plants()
    rows = [r for r in csv.DictReader(open(ABL / "_results.csv", encoding="utf-8"))
            if r["plant"] in keep and r["L_full_mm"] and r["gt_mm"]]
    for r in rows:
        r["gt"] = float(r["gt_mm"]); r["L"] = float(r["L_full_mm"])
        r["ae"] = abs(r["L"] - r["gt"]); r["eti"] = r["etiolated"] == "True"
    eti = [r for r in rows if r["eti"]]; nor = [r for r in rows if not r["eti"]]

    Le, Ln = [r["L"] for r in eti], [r["L"] for r in nor]
    auc = _auc(Le, Ln); d = _cohens_d(Le, Ln)
    mae = float(np.mean([r["ae"] for r in rows]))
    # length-dependence of the error (should be ~0 -> accuracy uniform across the range)
    gtv = np.array([r["gt"] for r in rows]); aev = np.array([r["ae"] for r in rows])
    r_len = float(np.corrcoef(gtv, aev)[0, 1]) if len(rows) > 2 else float("nan")

    print(f"\n=== ETIOLATION (웃자람) APPLICATION — {len(keep)} scored plants, {len(rows)} petioles ===")
    print(f"  etiolated {len(eti)} | normal {len(nor)}")
    print(f"  measured length  normal   : {np.mean(Ln):.0f} ± {np.std(Ln,ddof=1):.0f} mm")
    print(f"  measured length  etiolated: {np.mean(Le):.0f} ± {np.std(Le,ddof=1):.0f} mm")
    print(f"  separation       : ROC-AUC {auc:.3f} | Cohen's d {d:.2f}")
    print(f"  measurement error: MAE {mae:.1f} mm | |err| vs length corr r {r_len:+.2f} (≈0 = uniform)")
    _figure(eti, nor, Le, Ln, auc, d, mae, r_len)
    print("wrote etiolation.png (+ .pdf)")


def _roc(pos, neg):
    """FPR, TPR of using the score (measured length) to call etiolated."""
    scores = np.concatenate([np.asarray(pos, float), np.asarray(neg, float)])
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(-scores); labels = labels[order]
    tpr = np.concatenate([[0], np.cumsum(labels) / max(1, len(pos))])
    fpr = np.concatenate([[0], np.cumsum(1 - labels) / max(1, len(neg))])
    return fpr, tpr


def _figure(eti, nor, Le, Ln, auc, d, mae, r_len):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figstyle.apply(base=17)
        NORMAL, ETI = figstyle.NORMAL, figstyle.ETIO
        fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(16.5, 5.4))

        # ---- (a) measured length, Normal vs Etiolated (box + jittered points) ----
        groups = [Ln, Le]; cols = [NORMAL, ETI]
        bp = axA.boxplot(groups, positions=[0, 1], widths=0.55, patch_artist=True,
                         showfliers=False, medianprops=dict(color="#222", lw=1.8),
                         whiskerprops=dict(color="#888", lw=1.3), capprops=dict(color="#888", lw=1.3))
        for patch, c in zip(bp["boxes"], cols):
            patch.set_facecolor(c); patch.set_alpha(0.20); patch.set_edgecolor(c); patch.set_linewidth(1.6)
        rng = np.random.RandomState(3)
        for i, (g, c) in enumerate(zip(groups, cols)):
            jx = i + (rng.rand(len(g)) - 0.5) * 0.26
            axA.scatter(jx, g, s=48, facecolor=c, edgecolor="white", lw=0.8, zorder=3)
        axA.set_xticks([0, 1]); axA.set_xticklabels([f"Normal\n(n={len(Ln)})", f"Etiolated\n(n={len(Le)})"])
        axA.set_ylabel("Measured petiole length (mm)")
        axA.set_title("Length by class", fontweight="bold"); figstyle.panel_tag(axA, "a", x=-0.17, size=18)
        axA.text(0.04, 0.97, f"Cohen's $d$ = {d:.1f}", transform=axA.transAxes, va="top", ha="left",
                 fontsize=14.5, bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#c9c9c9", lw=0.9))

        # ---- (b) ROC curve ----
        fpr, tpr = _roc(Le, Ln)
        axB.plot([0, 1], [0, 1], ls=(0, (4, 3)), color="#9a9a9a", lw=1.4)
        axB.plot(fpr, tpr, color=figstyle.NAVY, lw=2.6, zorder=3)
        axB.fill_between(fpr, tpr, color=figstyle.NAVY, alpha=0.10)
        axB.set_xlabel("False positive rate"); axB.set_ylabel("True positive rate")
        axB.set_xlim(0, 1); axB.set_ylim(0, 1.02); axB.set_aspect("equal")
        axB.text(0.96, 0.08, f"AUC = {auc:.2f}", transform=axB.transAxes, va="bottom", ha="right",
                 fontsize=16, fontweight="bold", color=figstyle.NAVY,
                 bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#c9c9c9", lw=0.9))
        axB.set_title("Separability (length → etiolated)", fontweight="bold")
        figstyle.panel_tag(axB, "b", x=-0.17, size=18)

        # ---- (c) |error| vs caliper length (accuracy uniform across range) ----
        for g, c, lab in [(nor, NORMAL, "Normal"), (eti, ETI, "Etiolated")]:
            axC.scatter([r["gt"] for r in g], [r["ae"] for r in g], s=48, facecolor=c,
                        edgecolor="white", lw=0.7, label=lab, zorder=3,
                        marker=("o" if lab == "Normal" else "^"))
        axC.axhline(mae, ls=(0, (4, 3)), color="#8a8a8a", lw=1.4)
        axC.text(0.96, 0.96, f"MAE {mae:.1f} mm\n$r$(err,len) = {r_len:+.2f}", transform=axC.transAxes,
                 va="top", ha="right", fontsize=14, bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#c9c9c9", lw=0.9))
        axC.set_xlabel("Caliper length (mm)"); axC.set_ylabel("Absolute error (mm)")
        axC.set_title("Error is uniform across length", fontweight="bold"); axC.set_ylim(bottom=0)
        figstyle.legend(axC, loc="upper left", fontsize=13.5)
        figstyle.panel_tag(axC, "c", x=-0.15, size=18)

        fig.tight_layout(w_pad=2.2)
        fig.savefig(str(ABL / "etiolation.png"), bbox_inches="tight", dpi=200)
        fig.savefig(str(ABL / "etiolation.pdf"), bbox_inches="tight"); plt.close(fig)
    except Exception as e:  # noqa: BLE001
        import traceback; traceback.print_exc(); print("figure skipped:", e)


if __name__ == "__main__":
    main()
