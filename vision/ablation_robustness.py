"""Two robustness checks a skeptical reviewer will ask for, on the existing captures.

Neither moves the robot; both re-run the same per-petiole comparison as `ablation_budgets`
with one thing perturbed.

1. NOISE SENSITIVITY (`--mode sigma`).
   The whole contribution rests on a Monte-Carlo uncertainty model whose input sigmas
   (click 1.0 px, translation 3.0 mm, rotation 1.0 deg) are assumed rather than measured.
   If the ranking of the policies depended on those numbers, the result would be an artefact
   of a guess. Here the sigmas are scaled by 0.5x and 2.0x -- the selection AND the scoring
   both use the scaled model, which is the honest version of the test -- and the whole
   ablation is recomputed.

2. DEGRADED CANDIDATE POOL (`--mode pool`).
   Every comparison happens inside a human drag-taught path, so a reviewer can object that
   the operator already solved part of the viewpoint problem. Here the candidate pool is
   randomly thinned to a fraction of its views before any policy runs, several times with
   different seeds. If the margin survives a halved pool, the result is not an artefact of a
   well-taught path.

Run:  .venv/Scripts/python.exe -m vision.ablation_robustness --mode sigma
      .venv/Scripts/python.exe -m vision.ablation_robustness --mode pool
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from vision import triangulate as tri
from vision import view_selection as vs

ABL = Path("data/ablation")
DATA = Path("data")
N_MC = 300
TAU = 5.0
BUDGETS = (3, 4, 5, 6, 7)
STRATS = ("passive", "random", "coverage", "uncertainty")

COHORTS = [
    ("laboratory", sorted(p for p in ABL.glob("plant*") if p.is_dir())),
    ("greenhouse", sorted(p for p in DATA.glob("greenhouse_*")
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


def _thin(cr, ju, frac, seed):
    """Drop a random (1-frac) of the views that see this petiole at all.

    Returns thinned copies of the observation lists; a dropped view becomes None for both
    endpoints, which is exactly how an unobserved view already looks to every policy.
    """
    pool = vs._obs_pool(cr, ju)
    keep_n = max(3, int(round(len(pool) * frac)))
    rng = np.random.RandomState(seed)
    keep = set(rng.choice(pool, size=min(keep_n, len(pool)), replace=False).tolist())
    cr2 = [c if i in keep else None for i, c in enumerate(cr)]
    ju2 = [j if i in keep else None for i, j in enumerate(ju)]
    return cr2, ju2


def _one_petiole(cr, ju, intr, views, gt, budgets, kw):
    """Run every strategy at every budget for one petiole. kw = the noise model."""
    out = []
    pool = vs._obs_pool(cr, ju)
    for K in budgets:
        if K >= len(pool):
            continue
        sel = {
            "passive": vs.select_passive(cr, ju, K),
            "random": vs.select_random(cr, ju, views, K, seed=1),
            "coverage": vs.select_coverage(cr, ju, intr, views, K),
            # the proposed policy selects under the SAME noise model it is scored with
            "uncertainty": vs.select_uncertainty(cr, ju, intr, views, K, n=200, **kw),
        }
        for s, S in sel.items():
            r = vs.evaluate(cr, ju, intr, views, S, gt_mm=gt, n=N_MC, **kw)
            ok = r["L"] is not None
            ci = r["p95_mm"] if ok else None
            ae = abs(r["err_mm"]) if (ok and gt and r.get("err_mm") is not None) else None
            out.append({"budget": K, "strategy": s, "ok": int(ok),
                        "ci_mm": ci, "abs_err_mm": ae,
                        "hit": int(bool(ok and ci is not None and np.isfinite(ci) and ci <= TAU))})
    return out


def sweep(label, kw, budgets=BUDGETS, thin=None, seed=0):
    """Run one condition over both cohorts; return per-(cohort,budget,strategy) hit rates."""
    acc = {}
    t0 = time.time()
    for cname, sessions in COHORTS:
        for pdir in sessions:
            try:
                intr, views, clicks, gtmm = _load(pdir)
            except Exception as e:                            # noqa: BLE001
                print(f"    !! {pdir.name}: {e}")
                continue
            for pid in sorted(clicks, key=int):
                cr = [tuple(x) if x else None for x in clicks[pid]["crown"]]
                ju = [tuple(x) if x else None for x in clicks[pid]["junction"]]
                if thin is not None:
                    cr, ju = _thin(cr, ju, thin, seed + int(pid))
                for rec in _one_petiole(cr, ju, intr, views, gtmm.get(pid), budgets, kw):
                    acc.setdefault((cname, rec["budget"], rec["strategy"]), []).append(rec["hit"])
        print(f"    {label:22} {cname:11} done  {time.time()-t0:6.1f}s", flush=True)
    return {k: (100.0 * float(np.mean(v)), len(v)) for k, v in acc.items()}


def _report(title, conditions, out_json):
    # Persist BEFORE printing. The sweep costs ~50 min; a formatting error in the report must
    # not be able to throw that away (it already did once).
    raw = {lab: {f"{c}|{k}|{s}": v for (c, k, s), v in res.items()}
           for lab, res in conditions.items()}
    Path(str(out_json) + ".raw.json").write_text(json.dumps(raw, indent=1), encoding="utf-8")

    print(f"\n===== {title} =====")
    rows = []
    for cname, _ in COHORTS:
        for K in BUDGETS:
            line = {"cohort": cname, "budget": K}
            print(f"\n  {cname}  {K} views")
            for label, res in conditions.items():
                got = {s: res.get((cname, K, s), (float("nan"), 0))[0] for s in STRATS}
                n = res.get((cname, K, "uncertainty"), (0, 0))[1]
                margin = got["uncertainty"] - got["coverage"]
                line[label] = {**{s: round(got[s], 1) for s in STRATS},
                               "margin_vs_coverage": round(margin, 1), "n": n}
                print(f"    {label:14} passive {got['passive']:5.1f}  random {got['random']:5.1f}"
                      f"  coverage {got['coverage']:5.1f}  OURS {got['uncertainty']:5.1f}"
                      f"   margin {margin:+5.1f}  (n={n})")
            rows.append(line)
    Path(out_json).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"\n  -> {out_json}")
    worst = min(r[l]["margin_vs_coverage"] for r in rows for l in conditions)
    print(f"  WORST margin over every condition/cohort/budget: {worst:+.1f} pp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sigma", "pool"], required=True)
    a = ap.parse_args()

    if a.mode == "sigma":
        conds = {
            "sigma x0.5": dict(click_px=0.5, pose_mm=1.5, pose_deg=0.5),
            "sigma x1 (paper)": dict(click_px=1.0, pose_mm=3.0, pose_deg=1.0),
            "sigma x2": dict(click_px=2.0, pose_mm=6.0, pose_deg=2.0),
        }
        res = {k: sweep(k, kw) for k, kw in conds.items()}
        _report("NOISE-MODEL SENSITIVITY (tau = 5 mm)", res, ABL / "_robust_sigma.json")
    else:
        base = dict(click_px=1.0, pose_mm=3.0, pose_deg=1.0)
        conds = {}
        conds["pool 100%"] = sweep("pool 100%", base)
        for frac, seed in ((0.7, 11), (0.5, 22)):
            conds[f"pool {int(frac*100)}%"] = sweep(f"pool {int(frac*100)}%", base,
                                                    thin=frac, seed=seed)
        _report("DEGRADED CANDIDATE POOL (tau = 5 mm)", conds, ABL / "_robust_pool.json")


if __name__ == "__main__":
    main()
