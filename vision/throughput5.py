"""Throughput (views needed to reach the target) for all five strategies, both cohorts, plus the
per-plant union of poses those selections imply.

The published Table S2 covers four strategies on the laboratory cohort only, and reports a
per-petiole view count. Two things have to change: the target-aware max-parallax control is now
the baseline that matters, and a robot pays for the union of the poses its petioles ask for, not
for each petiole separately.

Run:  .venv/Scripts/python.exe -m vision.throughput5 [--tau 5.0]
Out:  data/ablation/_throughput5.csv  + printed summary
"""
from __future__ import annotations
import argparse, csv, json, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

from vision import triangulate as tri
from vision import view_selection as vs
from vision.ablation_parallax import _parallax_score

ABL = Path("data/ablation")
DATA = Path("data")
STRATS = ("passive", "random", "coverage", "parallax", "uncertainty")

COHORTS = [
    ("laboratory", sorted(p for p in ABL.glob("plant*") if p.is_dir()), 27),
    ("greenhouse", sorted(p for p in DATA.glob("greenhouse_*")
                          if p.is_dir() and (p / "mv_clicks.json").exists()), 31),
]

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _parallax_order(crown_obs, junc_obs, intr, views, pool):
    """Acquisition ORDER for the geometric control: seed with the best pair, then greedily add
    whichever remaining view most widens the endpoint parallax."""
    if len(pool) < 2:
        return list(pool)
    best, bs = None, -2.0
    for i in range(len(pool)):
        for j in range(i + 1, len(pool)):
            s = _parallax_score(crown_obs, junc_obs, intr, views, {pool[i], pool[j]})
            if s > bs:
                best, bs = (pool[i], pool[j]), s
    order = list(best)
    while len(order) < len(pool):
        cand, cs = None, -2.0
        for v in pool:
            if v in order:
                continue
            s = _parallax_score(crown_obs, junc_obs, intr, views, set(order) | {v})
            if s > cs:
                cand, cs = v, s
        if cand is None:
            break
        order.append(cand)
    return order


def views_to_target_parallax(crown_obs, junc_obs, intr, views, tau, n=200):
    """Same stopping rule as vs.views_to_target, driven by the parallax order."""
    pool = vs._obs_pool(crown_obs, junc_obs)
    order = _parallax_order(crown_obs, junc_obs, intr, views, pool)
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
                    if s == "parallax":
                        r = views_to_target_parallax(cr, ju, intr, views, a.tau, n=a.n)
                    else:
                        r = vs.views_to_target(cr, ju, intr, views, a.tau, s, n=a.n)
                    rows.append({"cohort": cname, "plant": pdir.name, "pid": pid, "strategy": s,
                                 "n_views": r["n_views"], "reached": bool(r["reached"]),
                                 "ci_mm": round(r["ci_mm"], 2) if r["ci_mm"] < vs._BIG else None,
                                 "views": " ".join(str(x) for x in r.get("views", []))})
            print(f"  [{si}/{len(sessions)}] {pdir.name:22} rows {len(rows):5d} "
                  f"{time.time()-t0:6.1f}s", flush=True)

    out = ABL / "_throughput5.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"\n-> {out}  ({len(rows)} rows, {time.time()-t0:.0f}s)")

    print(f"\n=== views to reach a {a.tau:.0f} mm target ===")
    for cname, _, sweep in COHORTS:
        print(f"\n  {cname}")
        print(f"    {'strategy':<14}{'mean views':>11}{'reached %':>11}{'poses/plant':>13}"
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
            print(f"    {s:<14}{mv:>11.1f}{100*len(got)/max(len(sub),1):>11.0f}"
                  f"{poses:>13.1f}{100*poses/sweep:>11.0f}%")


if __name__ == "__main__":
    main()
