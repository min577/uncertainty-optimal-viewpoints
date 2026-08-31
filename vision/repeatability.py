"""Split-half REPEATABILITY of the depth-free measurement (no new capture, no new ground truth).

Section 4.4 reports a PREDICTED interval. This asks the empirical question a metrologist asks
instead: measure the same petiole twice from DISJOINT halves of its observation pool and see how
far the two answers fall apart.

The pool is split by alternating views, so the two halves span the same angular range and differ
only in which images they use. Each half is measured by the ordinary estimator, with no knowledge
of the other. Reported per cohort:

  * repeatability coefficient r = 2.77 * s_w  (ISO 5725: 95% of repeat differences fall below r)
  * how r compares with the caliper MAE and with the predicted interval
  * whether the predicted interval RANKS the disagreement (Spearman), which is the property
    Section 4.4 actually claims for it

Run:  .venv/Scripts/python.exe -m vision.repeatability
Out:  data/ablation/_repeatability.csv, _repeatability.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

from vision import triangulate as tri
from vision import view_selection as vs

ABL = Path("data/ablation")
DATA = Path("data")
N_MC = 300
MIN_HALF = 3          # the robust estimator needs three views per measurement

COHORTS = [
    ("Laboratory", sorted(p for p in ABL.glob("plant*") if p.is_dir())),
    ("Greenhouse", sorted(p for p in DATA.glob("greenhouse_*")
                          if p.is_dir() and (p / "mv_clicks.json").exists())),
]

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _load(pdir: Path):
    intr, views, _ = tri.load_views(str(pdir))
    clicks = json.loads((pdir / "mv_clicks.json").read_text(encoding="utf-8"))
    gt = json.loads((pdir / "gt.json").read_text(encoding="utf-8"))
    return intr, views, clicks, {k: float(v) for k, v in gt.get("gt_mm", {}).items()}


def _spearman(a, b):
    if len(a) < 3:
        return float("nan")
    ra = np.argsort(np.argsort(np.asarray(a, float)))
    rb = np.argsort(np.argsort(np.asarray(b, float)))
    ra = ra - ra.mean(); rb = rb - rb.mean()
    d = math.sqrt(float((ra ** 2).sum()) * float((rb ** 2).sum()))
    return float((ra * rb).sum() / d) if d else float("nan")


def main():
    rows = []
    for cohort, dirs in COHORTS:
        for pdir in dirs:
            try:
                intr, views, clicks, gtmm = _load(pdir)
            except Exception as e:                                    # noqa: BLE001
                print(f"  !! {pdir.name}: {e}")
                continue
            for pid in sorted(clicks, key=int):
                cr = [tuple(x) if x else None for x in clicks[pid]["crown"]]
                ju = [tuple(x) if x else None for x in clicks[pid]["junction"]]
                pool = vs._obs_pool(cr, ju)
                if len(pool) < 2 * MIN_HALF:
                    continue
                A, B = sorted(pool)[0::2], sorted(pool)[1::2]         # interleaved halves
                if min(len(A), len(B)) < MIN_HALF:
                    continue
                gt = gtmm.get(pid)
                ra = vs.evaluate(cr, ju, intr, views, set(A), gt_mm=gt, n=N_MC)
                rb = vs.evaluate(cr, ju, intr, views, set(B), gt_mm=gt, n=N_MC)
                if ra["L"] is None or rb["L"] is None:
                    continue
                rows.append({
                    "cohort": cohort, "plant": pdir.name, "petiole": pid,
                    "n_pool": len(pool), "n_a": len(A), "n_b": len(B),
                    "L_a": ra["L"], "L_b": rb["L"], "diff_mm": ra["L"] - rb["L"],
                    "ci_a": ra["p95_mm"], "ci_b": rb["p95_mm"], "gt_mm": gt,
                    "err_a": ra.get("err_mm"), "err_b": rb.get("err_mm"),
                })
        print(f"  {cohort}: {sum(1 for r in rows if r['cohort'] == cohort)} petioles measured twice")

    out = {}
    for cohort, _ in COHORTS:
        sub = [r for r in rows if r["cohort"] == cohort]
        if not sub:
            continue
        d = np.array([r["diff_mm"] for r in sub], float)
        sw = math.sqrt(float((d ** 2).sum()) / (2 * len(d)))          # within-subject SD
        ci = np.array([(r["ci_a"] + r["ci_b"]) / 2 for r in sub], float)
        errs = [abs(e) for r in sub for e in (r["err_a"], r["err_b"]) if e is not None]
        out[cohort] = {
            "n_petioles": len(sub),
            "mean_abs_diff_mm": round(float(np.abs(d).mean()), 2),
            "median_abs_diff_mm": round(float(np.median(np.abs(d))), 2),
            "within_sd_mm": round(sw, 2),
            "repeatability_coefficient_mm": round(2.77 * sw, 2),
            "median_predicted_ci_mm": round(float(np.median(ci)), 2),
            "caliper_mae_mm": round(float(np.mean(errs)), 2) if errs else None,
            "spearman_ci_vs_absdiff": round(_spearman(ci, np.abs(d)), 3),
        }

    ABL.mkdir(parents=True, exist_ok=True)
    import csv
    with open(ABL / "_repeatability.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    (ABL / "_repeatability.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print()
    for c, v in out.items():
        print(f"=== {c}  (n = {v['n_petioles']} petioles, each measured twice from disjoint views)")
        print(f"    mean |difference|        {v['mean_abs_diff_mm']:6.2f} mm   (median {v['median_abs_diff_mm']:.2f})")
        print(f"    within-subject SD s_w    {v['within_sd_mm']:6.2f} mm")
        print(f"    repeatability coeff r    {v['repeatability_coefficient_mm']:6.2f} mm   <- 95% of repeat differences below this")
        print(f"    median predicted CI      {v['median_predicted_ci_mm']:6.2f} mm")
        print(f"    caliper MAE (same halves){v['caliper_mae_mm']:6.2f} mm")
        print(f"    Spearman(CI, |diff|)     {v['spearman_ci_vs_absdiff']:+.3f}   <- does the CI rank the disagreement?")
    print("\nwrote _repeatability.csv / _repeatability.json")


if __name__ == "__main__":
    main()
