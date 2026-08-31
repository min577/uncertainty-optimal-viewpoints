# -*- coding: utf-8 -*-
"""Arm travel a view budget actually costs, at PLANT level (the union of poses).

Section 4.3 already reports plant-level cost in poses, because the robot pays for the union of
the poses its petioles ask for, not for each petiole separately. This expresses the same cost in
metres of camera travel, using only poses the arm physically reached during capture: visiting a
selected subset in taught-path order traverses a sub-path of a trajectory already executed.

Cartesian camera-centre path length, NOT joint-space time. The sessions carry no timestamps, so
no seconds can be derived from them.

Run:  .venv/Scripts/python.exe -m vision.travel_cost
Out:  data/ablation/_travel_cost.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from vision import triangulate as tri
from vision import view_selection as vs

ABL, DATA = Path("data/ablation"), Path("data")
K, N_MC = 4, 200
COHORTS = [("Laboratory", sorted(p for p in ABL.glob("plant*") if p.is_dir())),
           ("Greenhouse", sorted(p for p in DATA.glob("greenhouse_*")
                                 if p.is_dir() and (p / "mv_clicks.json").exists()))]

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _travel_m(centres: np.ndarray, idxs) -> float:
    """Path length in METRES through the given poses, visited in taught-path order."""
    idxs = sorted(set(idxs))
    if len(idxs) < 2:
        return 0.0
    return float(sum(np.linalg.norm(centres[b] - centres[a])
                     for a, b in zip(idxs, idxs[1:]))) / 1000.0


def main():
    out = {}
    for cohort, dirs in COHORTS:
        per_plant = []
        for pdir in dirs:
            try:
                intr, views, _ = tri.load_views(str(pdir))
                clicks = json.loads((pdir / "mv_clicks.json").read_text(encoding="utf-8"))
            except Exception:                                        # noqa: BLE001
                continue
            C = np.array([v[1] for v in views], float)
            uni_o, uni_c, n_pet = set(), set(), 0
            for pid in sorted(clicks, key=int):
                cr = [tuple(x) if x else None for x in clicks[pid]["crown"]]
                ju = [tuple(x) if x else None for x in clicks[pid]["junction"]]
                if len(vs._obs_pool(cr, ju)) < K:
                    continue
                uni_o |= set(vs.select_uncertainty(cr, ju, intr, views, K, n=N_MC))
                uni_c |= set(vs.select_coverage(cr, ju, intr, views, K))
                n_pet += 1
            if n_pet == 0:
                continue
            per_plant.append({
                "plant": pdir.name, "petioles": n_pet, "pool": len(C),
                "sweep_m": _travel_m(C, range(len(C))),
                "ours_m": _travel_m(C, uni_o), "cov_m": _travel_m(C, uni_c),
                "ours_poses": len(uni_o), "cov_poses": len(uni_c),
            })
        if not per_plant:
            continue
        g = lambda k: np.array([p[k] for p in per_plant], float)      # noqa: E731
        out[cohort] = {
            "plants": len(per_plant),
            "petioles": int(g("petioles").sum()),
            "mean_sweep_m": round(float(g("sweep_m").mean()), 2),
            "mean_ours_m": round(float(g("ours_m").mean()), 2),
            "mean_coverage_m": round(float(g("cov_m").mean()), 2),
            "ours_pct_of_sweep": round(100 * float(g("ours_m").mean() / g("sweep_m").mean()), 1),
            "coverage_pct_of_sweep": round(100 * float(g("cov_m").mean() / g("sweep_m").mean()), 1),
            "ours_vs_coverage_pct": round(100 * float(g("ours_m").mean() / g("cov_m").mean() - 1), 1),
            "mean_poses_ours": round(float(g("ours_poses").mean()), 1),
            "mean_poses_coverage": round(float(g("cov_poses").mean()), 1),
        }
    (ABL / "_travel_cost.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for c, v in out.items():
        print(f"=== {c}  ({v['plants']} plants, {v['petioles']} petioles, budget {K} views)")
        print(f"    full taught sweep      {v['mean_sweep_m']:5.2f} m")
        print(f"    ours     (union)       {v['mean_ours_m']:5.2f} m  ({v['ours_pct_of_sweep']:4.1f}% of sweep, "
              f"{v['mean_poses_ours']:.1f} poses)")
        print(f"    coverage (union)       {v['mean_coverage_m']:5.2f} m  ({v['coverage_pct_of_sweep']:4.1f}% of sweep, "
              f"{v['mean_poses_coverage']:.1f} poses)")
        print(f"    ours vs coverage       {v['ours_vs_coverage_pct']:+5.1f}%")
    print("\nwrote _travel_cost.json")


if __name__ == "__main__":
    main()
