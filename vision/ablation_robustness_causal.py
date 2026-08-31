"""Causal re-run of ablation_robustness.py (2026-08-27 audit): the two robustness sweeps
(noise-model sensitivity, degraded candidate pool) behind Tables S2-S4, using
view_selection.select_uncertainty_causal instead of select_uncertainty. The oracle-leaky
version ranked an unvisited candidate from its own real click at every step; this version ranks
it only from the forward projection of the current estimate, matching the corrected Tables 4/5.
Passive, random and coverage-NBV are untouched (no such leak).

Run:  .venv/Scripts/python.exe -m vision.ablation_robustness_causal --mode sigma
      .venv/Scripts/python.exe -m vision.ablation_robustness_causal --mode pool
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from vision import triangulate as tri
from vision import view_selection as vs
from vision.ablation_robustness import _load, _thin

ABL = Path("data/ablation")
DATA = Path("data")
N_MC = 300
TAU = 5.0
BUDGETS = (3, 4, 5, 6, 7)
STRATS = ("passive", "random", "coverage", "uncertainty_causal")

COHORTS = [
    ("laboratory", sorted(p for p in ABL.glob("plant*") if p.is_dir())),
    ("greenhouse", sorted(p for p in DATA.glob("greenhouse_*")
                          if p.is_dir() and (p / "mv_clicks.json").exists())),
]

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _one_petiole(cr, ju, intr, views, gt, budgets, kw):
    out = []
    pool = vs._obs_pool(cr, ju)
    for K in budgets:
        if K >= len(pool):
            continue
        sel = {
            "passive": vs.select_passive(cr, ju, K),
            "random": vs.select_random(cr, ju, views, K, seed=1),
            "coverage": vs.select_coverage(cr, ju, intr, views, K),
            # causal: selection uses ONLY the forward-projected prediction, under the SAME
            # noise model it is scored with, never the candidate's own real observation
            "uncertainty_causal": vs.select_uncertainty_causal(cr, ju, intr, views, K, n=200, **kw),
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
                n = res.get((cname, K, "uncertainty_causal"), (0, 0))[1]
                margin = got["uncertainty_causal"] - got["coverage"]
                line[label] = {**{s: round(got[s], 1) for s in STRATS},
                               "margin_vs_coverage": round(margin, 1), "n": n}
                print(f"    {label:14} passive {got['passive']:5.1f}  random {got['random']:5.1f}"
                      f"  coverage {got['coverage']:5.1f}  OURS {got['uncertainty_causal']:5.1f}"
                      f"   margin {margin:+5.1f}  (n={n})")
            rows.append(line)
    Path(out_json).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"\n  -> {out_json}")
    worst = min(r[l]["margin_vs_coverage"] for r in rows for l in conditions)
    best = max(r[l]["margin_vs_coverage"] for r in rows for l in conditions)
    print(f"  WORST margin over every condition/cohort/budget: {worst:+.1f} pp")
    print(f"  BEST margin over every condition/cohort/budget: {best:+.1f} pp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sigma", "pool"], required=True)
    a = ap.parse_args()

    def _checkpointed(conds_spec, out_json, run_one):
        """Run each (label, ...) in conds_spec, persisting to <out_json>.ckpt.json after every
        condition so a kill partway through does not lose already-finished conditions. Each
        condition's result dict {(cohort, budget, strategy): (pct, n)} is stored as a plain list
        of [cohort, budget, strategy, pct, n] records -- no string packing, so no parse bugs."""
        ckpt_path = Path(str(out_json) + ".ckpt.json")
        results = {}
        if ckpt_path.exists():
            raw = json.loads(ckpt_path.read_text(encoding="utf-8"))
            for label, records in raw.items():
                results[label] = {(c, k, s): (pct, n) for c, k, s, pct, n in records}

        for label, kw in conds_spec:
            if label in results:
                print(f"    {label:22} -- restored from checkpoint --", flush=True)
                continue
            results[label] = run_one(label, kw)
            ckpt = {lab: [[c, k, s, pct, n] for (c, k, s), (pct, n) in res.items()]
                    for lab, res in results.items()}
            ckpt_path.write_text(json.dumps(ckpt), encoding="utf-8")
        return results

    if a.mode == "sigma":
        conds = [
            ("sigma x0.5", dict(click_px=0.5, pose_mm=1.5, pose_deg=0.5)),
            ("sigma x1 (paper)", dict(click_px=1.0, pose_mm=3.0, pose_deg=1.0)),
            ("sigma x2", dict(click_px=2.0, pose_mm=6.0, pose_deg=2.0)),
        ]
        out = ABL / "_robust_sigma_causal.json"
        res = _checkpointed(conds, out, lambda label, kw: sweep(label, kw))
        _report("NOISE-MODEL SENSITIVITY, CAUSAL (tau = 5 mm)", res, out)
    else:
        base = dict(click_px=1.0, pose_mm=3.0, pose_deg=1.0)
        conds = [("pool 100%", (base, None, 0)),
                 ("pool 70%", (base, 0.7, 11)),
                 ("pool 50%", (base, 0.5, 22))]
        out = ABL / "_robust_pool_causal.json"
        res = _checkpointed(conds, out,
                            lambda label, spec: sweep(label, spec[0], thin=spec[1], seed=spec[2]))
        _report("DEGRADED CANDIDATE POOL, CAUSAL (tau = 5 mm)", res, out)


if __name__ == "__main__":
    main()
