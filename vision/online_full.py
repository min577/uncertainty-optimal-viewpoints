"""Closed-loop (causal) viewpoint selection over the FULL cohort, not a 30-petiole sample.

WHY THIS EXISTS
---------------
Tables 4 and 5 are an offline SUBSET-selection ablation: every candidate view had already been
captured, and the policy is allowed to look at the real observation of a candidate when scoring
it. That is the right design for comparing objectives, but it is not what a robot does, and the
manuscript's active-robot framing needs an experiment where the choice is causal.

Here the loop is causal in the sense that matters: the next viewpoint is chosen from a
PREDICTED CI computed by forward-projecting the current 3-D endpoint estimate into the candidate
pose (vision.view_selection.predicted_ci), so the candidate's real pixels are revealed only AFTER
it has been selected. What is still replayed rather than executed is the arm motion; the images
come from the taught sweep instead of a fresh capture at the chosen pose.

It records, per petiole: how many views the loop actually acquires to reach the target, the CI it
achieves, and - the point of the experiment - how well the PREDICTION made before "moving" matches
the CI actually obtained after the view is revealed. A policy that plans on a prediction is only
usable if that prediction is honest.

Run:  .venv/Scripts/python.exe -m vision.online_full [--tau 5.0] [--budget 8]
Out:  data/ablation/_online_full.csv  +  a printed summary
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


def run_one(cr, ju, intr, views, tau, budget):
    """Replay the causal loop step by step, logging prediction vs outcome at each acquisition."""
    pool = vs._obs_pool(cr, ju)
    if len(pool) < 2:
        return None
    order = vs.select_online(cr, ju, intr, views, tau=tau, budget=budget, n=150, guard=True)
    steps = []
    S = []
    for v in order:
        pred = (vs.predicted_ci(cr, ju, intr, views, S, v, n=150) if len(S) >= 2 else None)
        S = S + [v]
        got = vs.length_ci(cr, ju, intr, views, set(S), n=N_MC)
        steps.append({"k": len(S), "view": v,
                      "pred_ci": None if pred is None or pred >= vs._BIG else round(pred, 3),
                      "ci": None if got["p95_mm"] >= vs._BIG else round(got["p95_mm"], 3),
                      "L": got["L"]})
    return {"pool": len(pool), "order": order, "steps": steps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, default=5.0)
    ap.add_argument("--budget", type=int, default=8)
    a = ap.parse_args()

    rows, t0 = [], time.time()
    for cname, sessions in COHORTS:
        print(f"\n===== {cname}: {len(sessions)} sessions =====", flush=True)
        for si, pdir in enumerate(sessions, 1):
            try:
                intr, views, clicks, gtmm = _load(pdir)
            except Exception as e:                            # noqa: BLE001
                print(f"  !! {pdir.name}: {e}"); continue
            for pid in sorted(clicks, key=int):
                cr = [tuple(x) if x else None for x in clicks[pid]["crown"]]
                ju = [tuple(x) if x else None for x in clicks[pid]["junction"]]
                out = run_one(cr, ju, intr, views, a.tau, a.budget)
                if out is None:
                    continue
                gt = gtmm.get(pid)
                fin = out["steps"][-1]
                reached = next((s["k"] for s in out["steps"]
                                if s["ci"] is not None and s["ci"] <= a.tau), None)
                for s in out["steps"]:
                    rows.append({"cohort": cname, "plant": pdir.name, "petiole": pid,
                                 "pool": out["pool"], "k": s["k"], "view": s["view"],
                                 "pred_ci_mm": s["pred_ci"], "ci_mm": s["ci"],
                                 "L_mm": round(s["L"], 3) if s["L"] else "",
                                 "gt_mm": gt if gt else "",
                                 "views_to_tau": reached if reached else "",
                                 "final_ci_mm": fin["ci"], "final_k": fin["k"]})
            print(f"  [{si}/{len(sessions)}] {pdir.name:22} rows {len(rows):5d} "
                  f"{time.time()-t0:6.1f}s", flush=True)

    out = ABL / "_online_full.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"\n-> {out}  ({len(rows)} rows, {time.time()-t0:.0f}s)")

    # ---- summary
    pet = {}
    for r in rows:
        pet.setdefault((r["cohort"], r["plant"], r["petiole"]), r)
    print("\n=== closed-loop summary ===")
    for cname, _ in COHORTS:
        sub = [v for k, v in pet.items() if k[0] == cname]
        got = [v for v in sub if v["views_to_tau"] != ""]
        ks = [int(v["views_to_tau"]) for v in got]
        print(f"  {cname:<11} petioles {len(sub):3d} | reached tau {len(got):3d} "
              f"({100*len(got)/max(len(sub),1):.0f}%) | median views to tau "
              f"{np.median(ks) if ks else float('nan'):.1f} | mean {np.mean(ks) if ks else float('nan'):.2f}")
    pr = [(r["pred_ci_mm"], r["ci_mm"]) for r in rows
          if r["pred_ci_mm"] not in (None, "") and r["ci_mm"] not in (None, "")]
    if pr:
        p = np.array([x for x, _ in pr]); q = np.array([y for _, y in pr])
        print(f"\n  prediction vs achieved CI over {len(pr)} acquisitions:")
        print(f"    Pearson r {np.corrcoef(p, q)[0,1]:.3f} | median |pred-achieved| "
              f"{np.median(np.abs(p-q)):.2f} mm | median ratio pred/achieved {np.median(p/q):.2f}")


if __name__ == "__main__":
    main()
