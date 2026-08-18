"""PAIRED view-selection comparison — the statistically honest version of the ablation.

The aggregate table (_ablation_agg.csv) compares strategy means over DIFFERENT petiole sets:
at a low budget, coverage-NBV only *succeeds* on the easy petioles, so its mean CI looks good
only because it never attempted the hard ones. That is an apples-to-oranges comparison a
reviewer will (rightly) reject.

This module fixes it by pairing BY PETIOLE (plant, petiole id):
  • SUCCESS  — McNemar exact test on the discordant pairs (who made a petiole measurable that
               the other could not).
  • CI       — Wilcoxon signed-rank on the COMMON set where BOTH strategies succeeded
               (coverage_CI − ours_CI; positive ⇒ ours is tighter). Scale-free, so we also
               report the median RELATIVE CI reduction.
  • |error|  — Wilcoxon signed-rank on the same common set (guards the "no accuracy loss" claim).

Reads data/ablation/_ablation_detail.csv (written by aggregate_ablation). Fast + re-runnable.

Run:  .venv/Scripts/python.exe -m vision.paired_ablation
      .venv/Scripts/python.exe -m vision.paired_ablation --a passive --b uncertainty
"""
from __future__ import annotations
import argparse, csv, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats

from vision import figstyle

ABL = Path("data/ablation")

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _load(detail=ABL / "_ablation_detail.csv"):
    """rows[(budget, strategy)][(plant,petiole)] = {ok, ci, ae, cat, gt}."""
    rows = defaultdict(dict)
    budgets = set()
    for r in csv.DictReader(open(detail, encoding="utf-8")):
        K = int(r["budget"]); budgets.add(K)
        key = (r["plant"], r["petiole"])
        rows[(K, r["strategy"])][key] = {
            "ok": r["ok"] == "1",
            "ci": float(r["ci_mm"]) if r["ci_mm"] else None,
            "ae": float(r["abs_err_mm"]) if r["abs_err_mm"] else None,
            "cat": r["catastrophic"] == "1",
        }
    return rows, sorted(budgets)


def _mcnemar(a, b):
    """Paired success test. a,b are aligned bool arrays. Returns (b_only, a_only, p_exact)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    b_only = int(np.sum(b & ~a))     # b succeeded where a failed
    a_only = int(np.sum(a & ~b))     # a succeeded where b failed
    n = b_only + a_only
    if n == 0:
        return b_only, a_only, 1.0
    # exact McNemar = two-sided binomial(min, n, 0.5)
    p = float(stats.binomtest(min(b_only, a_only), n, 0.5).pvalue)
    return b_only, a_only, p


def _wilcoxon(x, y):
    """Signed-rank of (x − y) over paired finite values. Returns (n, median_diff, p, med_x, med_y)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 3:
        return len(x), float("nan"), float("nan"), float("nan"), float("nan")
    d = x - y
    if np.allclose(d, 0):
        return len(x), 0.0, 1.0, float(np.median(x)), float(np.median(y))
    try:
        p = float(stats.wilcoxon(x, y, zero_method="wilcox").pvalue)
    except ValueError:
        p = float("nan")
    return len(x), float(np.median(d)), p, float(np.median(x)), float(np.median(y))


def _stars(p):
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else "n.s."


def _boot_median_ci(x, n_boot=5000, seed=0):
    """Bootstrap 95% CI of the median of x."""
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 3:
        return float(np.median(x)) if len(x) else float("nan"), float("nan"), float("nan")
    rng = np.random.RandomState(seed)
    meds = np.median(rng.choice(x, size=(n_boot, len(x)), replace=True), axis=1)
    return float(np.median(x)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def report(a="coverage", b="uncertainty", figure=True):
    rows, budgets = _load()
    print(f"\n=== PAIRED VIEW-SELECTION:  {b} (ours)  vs  {a}  ===")
    print("(pairs are the SAME petiole; CI/|err| compared only where BOTH succeeded)\n")
    out = []
    for K in budgets:
        A, B = rows.get((K, a), {}), rows.get((K, b), {})
        keys = [k for k in A if k in B]
        if not keys:
            continue
        okA = [A[k]["ok"] for k in keys]; okB = [B[k]["ok"] for k in keys]
        b_only, a_only, p_mc = _mcnemar(okA, okB)
        sA, sB = 100 * np.mean(okA), 100 * np.mean(okB)

        # common-success set for CI / |err|
        common = [k for k in keys if A[k]["ok"] and B[k]["ok"]]
        ciA = [A[k]["ci"] for k in common]; ciB = [B[k]["ci"] for k in common]
        aeA = [A[k]["ae"] for k in common]; aeB = [B[k]["ae"] for k in common]
        n_ci, dci, p_ci, mciA, mciB = _wilcoxon(ciA, ciB)      # A − B ; >0 ⇒ ours(B) tighter
        n_ae, dae, p_ae, maeA, maeB = _wilcoxon(aeA, aeB)
        # per-petiole RELATIVE CI reduction (scale-free) + bootstrap CI for the forest plot
        relarr = [100.0 * (ca - cb) / ca for ca, cb in zip(ciA, ciB)
                  if np.isfinite(ca) and np.isfinite(cb) and ca > 0]
        rel_med, rel_lo, rel_hi = _boot_median_ci(relarr)

        print(f"── budget = {K} views   (n_pairs={len(keys)}, common-success={len(common)}) ──")
        print(f"  SUCCESS  : {b} {sB:.0f}%  vs  {a} {sA:.0f}%   "
              f"| ours-only {b_only}, {a}-only {a_only}  → McNemar p={p_mc:.2g}"
              f"  {'✓' if (p_mc < 0.05 and b_only > a_only) else ''}")
        print(f"  CI reduction (per-petiole median): {rel_med:+.0f}%  "
              f"[95% CI {rel_lo:+.0f}, {rel_hi:+.0f}]  Wilcoxon p={p_ci:.2g}"
              f"  {'✓' if (np.isfinite(p_ci) and p_ci < 0.05 and dci > 0) else ''}")
        print(f"  |err|(med): {b} {maeB:.1f}  vs  {a} {maeA:.1f} mm   "
              f"| Wilcoxon p={p_ae:.2g}   "
              f"({'no accuracy loss' if not (np.isfinite(p_ae) and p_ae < 0.05 and dae < 0) else 'ACCURACY WORSE'})")
        print()
        out.append({"K": K, "n": len(keys), "common": len(common),
                    "sA": sA, "sB": sB, "b_only": b_only, "a_only": a_only, "p_mc": p_mc,
                    "rel_med": rel_med, "rel_lo": rel_lo, "rel_hi": rel_hi, "p_ci": p_ci,
                    "ci_cov": mciA, "ci_our": mciB, "p_ae": p_ae})
    if figure and out:
        _figure(out, a, b)
        print(f"wrote {ABL/'ablation_paired.png'} (+ .pdf)")
    return out


def _figure(out, a, b):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figstyle.apply(base=17)
        from matplotlib.lines import Line2D
        from matplotlib.patches import FancyArrowPatch
        fig, (axL, axR) = plt.subplots(1, 2, figsize=(13.8, 5.8))
        Ks = [r["K"] for r in out]
        cov_c, our_c = "#9AA3AD", figstyle.NAVY
        yq = np.arange(len(Ks))[::-1]

        def dumbbell(ax, xa, xb, yi, fmt):
            """coverage dot -> ours dot; coverage value BELOW its dot, ours value ABOVE its dot
            (vertical separation avoids collisions even when the two dots nearly coincide)."""
            ax.add_patch(FancyArrowPatch((xa, yi), (xb, yi), arrowstyle="-|>", mutation_scale=22,
                         lw=3.4, color="#C3C8CE", shrinkA=9, shrinkB=12, zorder=1))
            ax.scatter([xa], [yi], s=210, color=cov_c, edgecolor="white", lw=1.5, zorder=3)
            ax.scatter([xb], [yi], s=230, color=our_c, edgecolor="white", lw=1.5, zorder=3)
            ax.annotate(fmt(xa), (xa, yi), textcoords="offset points", xytext=(0, -18), ha="center",
                        va="top", fontsize=13, color="#5f6a75", fontweight="bold")
            ax.annotate(fmt(xb), (xb, yi), textcoords="offset points", xytext=(0, 15), ha="center",
                        va="bottom", fontsize=13.5, color=our_c, fontweight="bold")

        # ---- (a) Measurability: coverage% -> ours% (higher is better) ----
        for yi, r in zip(yq, out):
            dumbbell(axL, r["sA"], r["sB"], yi, lambda v: f"{v:.0f}%")
            axL.text(119, yi, _stars(r["p_mc"]) + (f"\n+{r['b_only']} pp" if r["b_only"] else ""),
                     ha="right", va="center", fontsize=12.5, color="#333", fontweight="bold")
        axL.set_yticks(yq); axL.set_yticklabels([f"{k}\nviews" for k in Ks])
        axL.set_xlabel("Measurable petioles (%)  —  higher is better")
        axL.set_xlim(33, 122); axL.set_ylim(-0.55, len(Ks) - 0.30)
        axL.set_title("Measurability", fontweight="bold"); figstyle.panel_tag(axL, "a", x=-0.14, size=18)

        # ---- (b) Precision: coverage CI -> ours CI in mm (lower is better) ----
        cmax = max(r["ci_cov"] for r in out)
        for yi, r in zip(yq, out):
            dumbbell(axR, r["ci_cov"], r["ci_our"], yi, lambda v: f"{v:.1f}")
            axR.text(cmax * 1.34, yi, f"−{r['rel_med']:.0f}%\n{_stars(r['p_ci'])}",
                     ha="right", va="center", fontsize=12.5, color="#333", fontweight="bold")
        axR.set_yticks(yq); axR.set_yticklabels([f"{k}\nviews" for k in Ks])
        axR.set_xlabel("95% CI of petiole length (mm)  —  lower is better")
        axR.set_xlim(0, cmax * 1.36); axR.set_ylim(-0.55, len(Ks) - 0.30)
        axR.set_title("Precision (common set)", fontweight="bold"); figstyle.panel_tag(axR, "b", x=-0.12, size=18)

        fig.suptitle("Uncertainty-optimal viewpoints vs. Coverage-NBV, paired by petiole",
                     fontsize=15, y=1.04, fontweight="bold")
        fig.legend(handles=[Line2D([0], [0], marker="o", color="w", markerfacecolor=cov_c, markersize=13, label="Coverage-NBV"),
                            Line2D([0], [0], marker="o", color="w", markerfacecolor=our_c, markersize=13, label="Uncertainty (ours)")],
                   loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2, fontsize=13,
                   frameon=False, columnspacing=2.4, handletextpad=0.5)
        fig.tight_layout(w_pad=3.0, rect=[0, 0, 1, 0.92])
        fig.savefig(str(ABL / "ablation_paired.png"), bbox_inches="tight")
        fig.savefig(str(ABL / "ablation_paired.pdf"), bbox_inches="tight"); plt.close(fig)
    except Exception as e:  # noqa: BLE001
        import traceback; traceback.print_exc(); print("figure skipped:", e)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="coverage", help="baseline strategy")
    ap.add_argument("--b", default="uncertainty", help="our strategy")
    args = ap.parse_args()
    report(args.a, args.b)
