"""CI CALIBRATION — is the predicted length-CI trustworthy?

For each of the 30 petioles the MC model predicts a distribution of the length L. A
calibrated interval must CONTAIN the caliper ground truth at its nominal rate: e.g. the
predicted central-95% interval should cover GT ~95% of the time. We check this
NON-PARAMETRICALLY (from the MC draws) across nominal levels -> a reliability curve, plus
the standardized-residual spread z=(L-GT)/sigma (z-std ~1 = the CI matches the true error
scale; >1 = unmodeled systematic error the CI misses, e.g. junction ambiguity/bias).

This turns the predicted CI from "a number" into a VALIDATED uncertainty -> the
uncertainty-optimal view selection minimises a quantity that is actually meaningful.

Run:  .venv/Scripts/python.exe -m vision.ci_calibration [--n 1000]
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

from vision import triangulate as tri
from vision import view_selection as vs

ABL = Path("data/ablation")
LEVELS = [0.50, 0.68, 0.80, 0.90, 0.95]

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def main(n):
    recs = []
    for pdir in sorted(ABL.glob("plant*")):
        if not (pdir / "mv_clicks.json").exists():
            continue
        intr, views, _ = tri.load_views(str(pdir))
        clicks = json.loads((pdir / "mv_clicks.json").read_text(encoding="utf-8"))
        gt = json.loads((pdir / "gt.json").read_text(encoding="utf-8")).get("gt_mm", {})
        for pid in sorted(clicks, key=int):
            if pid not in gt:
                continue
            cr = [tuple(x) if x else None for x in clicks[pid]["crown"]]
            ju = [tuple(x) if x else None for x in clicks[pid]["junction"]]
            pool = vs._obs_pool(cr, ju)
            r = vs.length_ci(cr, ju, intr, views, set(pool), n=n, samples=True)
            if r["L"] is None or "samples" not in r or len(r["samples"]) < 50:
                continue
            recs.append({"plant": pdir.name, "pid": pid, "gt": float(gt[pid]),
                         "L": r["L"], "std": r["std_mm"], "samples": r["samples"]})

    m = len(recs)
    G = np.array([r["gt"] for r in recs])
    L = np.array([r["L"] for r in recs])
    SD = np.array([r["std"] for r in recs])
    z = (L - G) / SD                                          # standardized residual

    # variance-inflation calibration factor (so z/c has unit std) — legitimate output
    # recalibration; the RELATIVE CI used for view selection is invariant to this global scale.
    cfac = float(z.std(ddof=1))

    def coverage(inflate):
        cov = {}
        for p in LEVELS:
            lo_q, hi_q = (1 - p) / 2 * 100, (1 + p) / 2 * 100
            c = 0
            for r in recs:
                s = r["L"] + inflate * (r["samples"] - r["L"])   # inflate spread about the estimate
                lo, hi = np.percentile(s, lo_q), np.percentile(s, hi_q)
                c += (lo <= r["gt"] <= hi)
            cov[p] = c / m
        return cov

    cover = coverage(1.0)             # raw predicted CI
    cover_cal = coverage(cfac)        # after variance inflation

    print(f"\n=== CI CALIBRATION (n={m} petioles, MC={n}) ===")
    print(f"  nominal   empirical coverage")
    for p in LEVELS:
        print(f"   {p*100:4.0f}%          {cover[p]*100:5.0f}%")
    print(f"\n  standardized residual z=(L-GT)/sigma:")
    print(f"    mean z = {z.mean():+.2f}  (bias; 0 = unbiased)")
    print(f"    std  z = {z.std(ddof=1):.2f}   (1.0 = CI matches true error scale)")
    key = cover[0.95]
    verdict = ("well-calibrated" if key >= 0.90 else
               "slightly optimistic (CI a touch tight)" if key >= 0.80 else
               "optimistic — unmodeled systematic error (report honestly)")
    print(f"\n  95% interval covers GT for {key*100:.0f}% of petioles -> {verdict}")
    print(f"  variance-inflation factor c = {cfac:.2f}  ->  recalibrated 95% coverage "
          f"{cover_cal[0.95]*100:.0f}%")

    (ABL / "_ci_calibration.json").write_text(json.dumps(
        {"n": m, "coverage_raw": {f"{int(p*100)}": round(cover[p], 3) for p in LEVELS},
         "coverage_calibrated": {f"{int(p*100)}": round(cover_cal[p], 3) for p in LEVELS},
         "z_mean": round(float(z.mean()), 3), "z_std": round(cfac, 3),
         "inflation_factor": round(cfac, 3), "verdict": verdict}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    _figure(cover, cover_cal, cfac, z, recs)
    print("wrote ci_calibration.png (+ .pdf), _ci_calibration.json")


def _figure(cover, cover_cal, cfac, z, recs):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from vision import figstyle
        # Authored close to the printed page width so the figure is not scaled down: three
        # panels in one row had to shrink to 0.39x on the page, making the text a third the
        # size of Fig. S1's. Two on top, one spanning the bottom, keeps it near 1.0x.
        figstyle.apply(base=12)
        fig = plt.figure(figsize=(6.8, 6.6))
        gs = fig.add_gridspec(2, 2)
        ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
        # (a) reliability curve
        xs = [p * 100 for p in LEVELS]
        ax[0].plot([0, 100], [0, 100], ls=(0, (4, 3)), color="black", lw=1.0, label="ideal")
        ax[0].plot(xs, [cover[p] * 100 for p in LEVELS], "-o", color="black", lw=1.8, ms=9,
                   mfc="none", mec="black", mew=1.4, label="raw predicted CI")
        ax[0].plot(xs, [cover_cal[p] * 100 for p in LEVELS], "-s", color="red", lw=1.8, ms=9,
                   mfc="none", mec="red", mew=1.4, label=f"recalibrated (×{cfac:.1f})")
        ax[0].set_xlabel("Nominal coverage (%)", fontweight="bold")
        ax[0].set_ylabel("Empirical coverage (%)", fontweight="bold")
        ax[0].set_title("(a) CI reliability"); ax[0].set_xlim(45, 100); ax[0].set_ylim(30, 122)
        figstyle.legend(ax[0], loc="upper left")
        # (b) z histogram vs N(0,1)
        ax[1].hist(z, bins=12, density=True, color="white", edgecolor="black", linewidth=1.1)
        xx = np.linspace(-4, 4, 200)
        ax[1].plot(xx, np.exp(-xx**2 / 2) / np.sqrt(2 * np.pi), color="red", lw=1.8,
                   label="$\\mathcal{N}(0,1)$")
        ax[1].axvline(0, color="black", lw=0.9, ls=(0, (3, 3)))
        ax[1].set_xlabel("Standardized residual  $z=(L-\\mathrm{GT})/\\sigma$", fontweight="bold")
        ax[1].set_ylabel("Density", fontweight="bold")
        ax[1].set_title(f"(b) z: mean {z.mean():+.2f}, std {z.std(ddof=1):.2f}")
        figstyle.legend(ax[1], loc="upper right")
        # (c) uncertainty decomposition, read from the stored per-petiole CSV so this panel
        # never re-runs the Monte-Carlo. Keeping it in the same row as (a) and (b) means the
        # figure needs no stacking, which is what made the block widths disagree before.
        import csv as _csv, statistics as _st
        dcsv = ABL / "_ci_decomp.csv"
        if dcsv.exists():
            rows = list(_csv.DictReader(open(dcsv, encoding="utf-8")))
            comps = ["click", "pose_trans", "pose_rot"]
            labs = ["Click\nannotation", "Pose\ntranslation", "Pose\nrotation"]
            vals = [_st.mean(float(r[c]) for r in rows) for c in comps]
            full = _st.mean(float(r["full"]) for r in rows)
            ax[2].bar(range(3), vals, color="white", edgecolor="black", lw=1.3, width=0.62)
            for i, v in enumerate(vals):
                ax[2].annotate(f"{v:.1f}", (i, v), textcoords="offset points", xytext=(0, 3),
                               ha="center", fontsize=10)
            ax[2].axhline(full, color="red", ls=(0, (5, 3)), lw=1.4)
            ax[2].set_xticks(range(3))
            ax[2].set_xticklabels(labs, fontweight="bold")
            ax[2].set_ylabel("Mean length-CI contribution (mm, p95)", fontweight="bold")
            ax[2].set_title("(c) Uncertainty decomposition")
            ax[2].margins(y=0.18)
            ax[2].annotate(f"Full CI {full:.1f} mm", xy=(0.99, full),
                           xycoords=("axes fraction", "data"), xytext=(0, 4),
                           textcoords="offset points", ha="right", va="bottom",
                           color="red", fontsize=11)

        fig.tight_layout()
        fig.savefig(str(ABL / "ci_calibration.png")); fig.savefig(str(ABL / "ci_calibration.pdf"))
        plt.close(fig)
    except Exception as e:  # noqa: BLE001
        import traceback; traceback.print_exc(); print("figure skipped:", e)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()
    main(a.n)
