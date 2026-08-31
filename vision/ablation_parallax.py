"""Target-aware geometric control for the view-selection ablation, plus per-plant pose unions.

WHY THIS EXISTS
---------------
The ablation compares the proposed Var[L] objective against passive, random and coverage-NBV.
All three baselines are *target-agnostic*: passive and random ignore the scene, and coverage-NBV
spreads OPTICAL AXES to blanket it. So the experiment establishes "target-aware beats
scene-aware", which is weaker than the paper's actual claim, namely that the variance of the
measurand is the right objective.

The missing control is a target-aware baseline that uses good triangulation geometry but no
uncertainty model at all: greedily maximise the angular spread of the RAYS TO THE PETIOLE
ENDPOINTS. That is the classical max-parallax / D-optimality heuristic. It needs no Monte-Carlo,
no noise magnitudes and essentially no compute. If Var[L] cannot beat it, the contribution is
"aim at the target", not "optimise the measurand's variance".

It also records WHICH views each strategy selects, which the existing detail CSVs do not, so the
per-plant union of poses (the cost a robot actually pays, since it images a plant and not a
petiole) can be computed.

Run:  .venv/Scripts/python.exe -m vision.ablation_parallax [--budgets 2,3,4,5,6,7]
Out:  data/ablation/_ablation_parallax_<cohort>.csv
"""
from __future__ import annotations
import argparse, csv, json, sys, time
from pathlib import Path

import numpy as np

from vision import triangulate as tri
from vision import view_selection as vs

ABL = Path("data/ablation")
DATA = Path("data")
N_MC = 300
DEFAULT_BUDGETS = (2, 3, 4, 5, 6, 7)

COHORTS = [
    ("laboratory", sorted(p for p in ABL.glob("plant*") if p.is_dir()),
     ABL / "_ablation_parallax_lab.csv"),
    ("greenhouse", sorted(p for p in DATA.glob("greenhouse_*")
                          if p.is_dir() and (p / "mv_clicks.json").exists()),
     ABL / "_ablation_parallax_greenhouse.csv"),
]

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _ray(uv, R, intr):
    """Unit ray direction, in the base frame, from a camera to an observed pixel."""
    d = np.asarray(R, float) @ np.array([(uv[0] - intr["ppx"]) / intr["fx"],
                                         (uv[1] - intr["ppy"]) / intr["fy"], 1.0])
    return d / (np.linalg.norm(d) + 1e-12)


def _max_pair_angle(dirs):
    best = 0.0
    for a in range(len(dirs)):
        for b in range(a + 1, len(dirs)):
            ang = float(np.degrees(np.arccos(np.clip(np.dot(dirs[a], dirs[b]), -1.0, 1.0))))
            best = max(best, ang)
    return best


def _parallax_score(crown_obs, junc_obs, intr, views, S):
    """min over the two endpoints of the widest angle between rays to that endpoint.

    Both endpoints must be triangulable, and the weaker of the two governs the length, so the
    binding quantity is the minimum - not the sum.
    """
    out = []
    for obs in (crown_obs, junc_obs):
        dirs = [_ray(obs[i], views[i][0], intr) for i in S if obs[i] is not None]
        if len(dirs) < 2:
            return -1.0
        out.append(_max_pair_angle(dirs))
    return min(out)


def select_parallax(crown_obs, junc_obs, intr, views, budget):
    """Greedy forward selection maximising endpoint-ray parallax. Same pool and the same
    seed-with-the-best-pair structure as select_coverage, so the only difference from that
    baseline is WHAT the angle is measured between: rays to the organ, not optical axes."""
    pool = vs._obs_pool(crown_obs, junc_obs)
    budget = min(budget, len(pool))
    if budget <= 0 or len(pool) < 2:
        return sorted(pool[:budget])
    best_pair, best = None, -2.0
    for i in range(len(pool)):
        for j in range(i + 1, len(pool)):
            s = _parallax_score(crown_obs, junc_obs, intr, views, {pool[i], pool[j]})
            if s > best:
                best_pair, best = (pool[i], pool[j]), s
    S = set(best_pair) if best_pair else set(pool[:2])
    while len(S) < budget:
        cand, cbest = None, -2.0
        for v in pool:
            if v in S:
                continue
            s = _parallax_score(crown_obs, junc_obs, intr, views, S | {v})
            if s > cbest:
                cand, cbest = v, s
        if cand is None:
            break
        S.add(cand)
    return sorted(S)


def _causal_parallax_score(crown_obs, junc_obs, intr, views, S, v):
    """Causal analogue of _parallax_score: candidate v's ray to each endpoint comes from
    projecting the CURRENT triangulated estimate (built only from the already-visited set S)
    toward v's camera position -- never from v's real click. Falls back to pure camera-axis
    spread (no endpoint information at all, same fallback as select_uncertainty_causal) until
    both endpoints are triangulable from S alone. Higher is better throughout, matching the
    original _parallax_score/select_parallax convention."""
    if not vs._computable(crown_obs, junc_obs, S):
        return vs._axis_spread(views, S | {v})
    Pc, Pj = vs._current_estimate(crown_obs, junc_obs, intr, views, S)
    if Pc is None or Pj is None:
        return vs._axis_spread(views, S | {v})
    cam_pos = np.asarray(views[v][1], float)
    out = []
    for P, obs in ((Pc, crown_obs), (Pj, junc_obs)):
        dirs = [_ray(obs[i], views[i][0], intr) for i in S if obs[i] is not None]
        d = np.asarray(P, float) - cam_pos
        dirs.append(d / (np.linalg.norm(d) + 1e-12))
        if len(dirs) < 2:
            return -1.0
        out.append(_max_pair_angle(dirs))
    return min(out)


def select_parallax_causal(crown_obs, junc_obs, intr, views, budget):
    """CAUSAL max-parallax (2026-08-27 audit): select_parallax's _parallax_score plugs
    candidate v's REAL click into the angle computation, i.e. it knows in advance whether v
    will observe each endpoint -- the same oracle leak found in select_uncertainty. This
    version ranks v only by the causal score above, and grows from empty with no oracle seed
    (the original's best-pair seed also reads real clicks), so it is directly comparable to
    select_uncertainty_causal."""
    pool = vs._obs_pool(crown_obs, junc_obs)
    budget = min(budget, len(pool))
    S: set = set()
    while len(S) < budget:
        remaining = [v for v in pool if v not in S]
        if not remaining:
            break
        cand, cbest = None, None
        for v in remaining:
            s = _causal_parallax_score(crown_obs, junc_obs, intr, views, S, v)
            if cbest is None or s > cbest:
                cand, cbest = v, s
        S.add(cand)
    return sorted(S)


def _load(pdir: Path):
    intr, views, _ = tri.load_views(str(pdir))
    clicks = json.loads((pdir / "mv_clicks.json").read_text(encoding="utf-8"))
    gt = json.loads((pdir / "gt.json").read_text(encoding="utf-8"))
    return intr, views, clicks, {k: float(v) for k, v in gt.get("gt_mm", {}).items()}


def run(sessions, out_path, budgets):
    rows, t0, n_pet = [], time.time(), 0
    for si, pdir in enumerate(sessions, 1):
        try:
            intr, views, clicks, gtmm = _load(pdir)
        except Exception as e:                                # noqa: BLE001
            print(f"  !! {pdir.name}: {e}")
            continue
        for pid in sorted(clicks, key=int):
            cr = [tuple(x) if x else None for x in clicks[pid]["crown"]]
            ju = [tuple(x) if x else None for x in clicks[pid]["junction"]]
            gt = gtmm.get(pid)
            pool = vs._obs_pool(cr, ju)
            n_pet += 1
            for K in budgets:
                if K >= len(pool):
                    continue
                sel = {
                    "parallax": select_parallax(cr, ju, intr, views, K),
                    "coverage": vs.select_coverage(cr, ju, intr, views, K),
                    "uncertainty": vs.select_uncertainty(cr, ju, intr, views, K, n=200),
                }
                for s, S in sel.items():
                    r = vs.evaluate(cr, ju, intr, views, S, gt_mm=gt, n=N_MC)
                    ok = r["L"] is not None
                    ae = abs(r["err_mm"]) if (ok and gt and r.get("err_mm") is not None) else None
                    rows.append({
                        "plant": pdir.name, "petiole": pid, "budget": K, "strategy": s,
                        "gt_mm": gt, "ok": int(ok),
                        "ci_mm": round(r["p95_mm"], 3) if ok else "",
                        "abs_err_mm": round(ae, 3) if ae is not None else "",
                        "catastrophic": int(ae is not None and ae > 20.0),
                        "pool": len(pool),
                        "views": " ".join(str(x) for x in S),      # for the per-plant union
                    })
        print(f"  [{si}/{len(sessions)}] {pdir.name:22} petioles {n_pet:3d} "
              f"rows {len(rows):5d}  {time.time()-t0:6.1f}s", flush=True)

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["plant", "petiole", "budget", "strategy", "gt_mm", "ok",
                                          "ci_mm", "abs_err_mm", "catastrophic", "pool", "views"])
        w.writeheader(); w.writerows(rows)
    print(f"  -> {out_path}  ({len(rows)} rows, {n_pet} petioles, {time.time()-t0:.0f}s)\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", default=",".join(str(b) for b in DEFAULT_BUDGETS))
    a = ap.parse_args()
    budgets = tuple(int(x) for x in a.budgets.split(","))
    print(f"budgets = {budgets}   (MC n={N_MC})")
    for name, sessions, out in COHORTS:
        print(f"\n===== {name}: {len(sessions)} sessions =====")
        run(sessions, out, budgets)


if __name__ == "__main__":
    main()
