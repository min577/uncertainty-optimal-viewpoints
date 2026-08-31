"""Causal re-run of throughput5.py (2026-08-27 audit): views needed to reach the target, for the
proposed policy and the max-parallax control, ranking every unvisited candidate from its
forward-projected prediction alone (view_selection._sel_score_causal /
ablation_parallax._causal_parallax_score), never from its own real click. Passive, random and
coverage-NBV are untouched (throughput5.py's vs.views_to_target already handles them causally --
they never look at a candidate's own observation to choose it).

Run:  .venv/Scripts/python.exe -m vision.throughput5_causal [--tau 5.0]
Out:  data/ablation/_throughput5_causal.csv + printed summary
"""
from __future__ import annotations
import argparse, csv, json, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

from vision import triangulate as tri
from vision import view_selection as vs
from vision.ablation_parallax import _causal_parallax_score

ABL = Path("data/ablation")
DATA = Path("data")
STRATS = ("passive", "random", "coverage", "parallax_causal", "uncertainty_causal")

COHORTS = [
    ("laboratory", sorted(p for p in ABL.glob("plant*") if p.is_dir()), 27),
    ("greenhouse", sorted(p for p in DATA.glob("greenhouse_*")
                          if p.is_dir() and (p / "mv_clicks.json").exists()), 31),
]

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def views_to_target_uncertainty_causal(crown_obs, junc_obs, intr, views, tau, n=200):
    pool = vs._obs_pool(crown_obs, junc_obs)
    S = []
    remaining = set(pool)
    while remaining:
        best_v, best_s = None, None
        for v in remaining:
            s = vs._sel_score_causal(crown_obs, junc_obs, intr, views, set(S), v, n=n)
            if best_s is None or s < best_s:
                best_v, best_s = v, s
        S.append(best_v); remaining.discard(best_v)
        ci = vs._sel_score(crown_obs, junc_obs, intr, views, set(S), n=n)  # S already visited: real data is fine here
        if vs._computable(crown_obs, junc_obs, set(S)) and ci < tau:
            return {"n_views": len(S), "reached": True, "ci_mm": ci, "views": list(S)}
    ci = vs._sel_score(crown_obs, junc_obs, intr, views, set(S), n=n)
    return {"n_views": len(S), "reached": False, "ci_mm": ci, "views": list(S)}


def views_to_target_parallax_causal(crown_obs, junc_obs, intr, views, tau, n=200):
    pool = vs._obs_pool(crown_obs, junc_obs)
    order, remaining = [], list(pool)
    while remaining:
        cand, cbest = None, None
        for v in remaining:
            s = _causal_parallax_score(crown_obs, junc_obs, intr, views, set(order), v)
            if cbest is None or s > cbest:
                cand, cbest = v, s
        order.append(cand); remaining.remove(cand)
    S = []
    for v in order:
        S.append(v)
        ci = vs._sel_score(crown_obs, junc_obs, intr, views, set(S), n=n)
        if vs._computable(crown_obs, junc_obs, set(S)) and ci < tau:
            return {"n_views": len(S), "reached": True, "ci_mm": ci, "views": list(S)}
    ci = vs._sel_score(crown_obs, junc_obs, intr, views, set(S), n=n)
    return {"n_views": len(S), "reached": False, "ci_mm": ci, "views": list(S)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, default=5.0)
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()

    rows, t0 = [], time.time()
    for cname, sessions, sweep in COHORTS:
        print(f"\n===== {cname}: {len(sessions)} sessions =====", flush=True)
        for si, pdir in enumerate(sessions, 1):
            try:
                intr, views, _ = tri.load_views(str(pdir))
                clicks = json.loads((pdir / "mv_clicks.json").read_text(encoding="utf-8"))
            except Exception as e:                             # noqa: BLE001
                print(f"  !! {pdir.name}: {e}"); continue
            for pid in sorted(clicks, key=int):
                cr = [tuple(x) if x else None for x in clicks[pid]["crown"]]
                ju = [tuple(x) if x else None for x in clicks[pid]["junction"]]
                if len(vs._obs_pool(cr, ju)) < 3:
                    continue
                for s in STRATS:
                    if s == "parallax_causal":
                        r = views_to_target_parallax_causal(cr, ju, intr, views, a.tau, n=a.n)
                    elif s == "uncertainty_causal":
                        r = views_to_target_uncertainty_causal(cr, ju, intr, views, a.tau, n=a.n)
                    else:
                        r = vs.views_to_target(cr, ju, intr, views, a.tau, s, n=a.n)
                    rows.append({"cohort": cname, "plant": pdir.name, "pid": pid, "strategy": s,
                                 "n_views": r["n_views"], "reached": bool(r["reached"]),
                                 "ci_mm": round(r["ci_mm"], 2) if r["ci_mm"] < vs._BIG else None,
                                 "views": " ".join(str(x) for x in r.get("views", []))})
            print(f"  [{si}/{len(sessions)}] {pdir.name:22} rows {len(rows):5d} "
                  f"{time.time()-t0:6.1f}s", flush=True)

    out = ABL / "_throughput5_causal.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"\n-> {out}  ({len(rows)} rows, {time.time()-t0:.0f}s)")

    print(f"\n=== views to reach a {a.tau:.0f} mm target ===")
    for cname, _, sweep in COHORTS:
        print(f"\n  {cname}")
        print(f"    {'strategy':<20}{'mean views':>11}{'reached %':>11}{'poses/plant':>13}"
              f"{'% of sweep':>12}")
        for s in STRATS:
            sub = [r for r in rows if r["cohort"] == cname and r["strategy"] == s]
            got = [r for r in sub if r["reached"]]
            mv = np.mean([r["n_views"] for r in got]) if got else float("nan")
            byplant = defaultdict(set)
            for r in sub:
                if r["views"]:
                    byplant[r["plant"]] |= {int(x) for x in r["views"].split()}
            poses = np.mean([len(v) for v in byplant.values()]) if byplant else float("nan")
            print(f"    {s:<20}{mv:>11.1f}{100*len(got)/max(len(sub),1):>11.0f}"
                  f"{poses:>13.1f}{100*poses/sweep:>11.0f}%")


if __name__ == "__main__":
    main()
