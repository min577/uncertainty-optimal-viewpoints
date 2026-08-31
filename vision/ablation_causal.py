"""CAUSAL re-run of the view-selection ablation (2026-08-27 audit).

select_uncertainty (Table 4/5's "Uncertainty (ours)") and select_parallax (the max-parallax
control) both rank an unvisited candidate v using v's REAL click -- i.e. they know in advance
whether v will actually observe the crown/junction before "visiting" it. That is oracle
information a robot does not have; it is NOT the same causal, forward-projected-only scoring
the manuscript describes for the offline ablation (Section 3.5, para 55) and DOES implement for
the online/closed-loop variant (select_online / predicted_ci).

This script re-runs the SAME real petiole data (all lab + greenhouse plants, budgets 2-7)
through the two CAUSAL replacements (view_selection.select_uncertainty_causal and
ablation_parallax.select_parallax_causal), which never touch an unvisited candidate's real
click -- only its forward-projected prediction, or pure camera-axis spread before any 3-D
estimate exists. Coverage-NBV is untouched (it was already causal: pure optical-axis geometry,
no reference to any endpoint observation).

Writes data/ablation/_ablation_causal_{lab,greenhouse}.csv, same row shape as
_ablation_parallax_{lab,greenhouse}.csv so the two can be joined directly on
(plant, petiole, budget) to compare oracle-leaky vs causal for the same strategies.

Run:  .venv/Scripts/python.exe -m vision.ablation_causal [--budgets 2,3,4,5,6,7]
"""
from __future__ import annotations
import argparse, csv, json, sys, time
from pathlib import Path

from vision import triangulate as tri
from vision import view_selection as vs
from vision.ablation_parallax import select_parallax_causal

ABL = Path("data/ablation")
DATA = Path("data")
N_MC = 300
DEFAULT_BUDGETS = (2, 3, 4, 5, 6, 7)

COHORTS = [
    ("laboratory", sorted(p for p in ABL.glob("plant*") if p.is_dir()),
     ABL / "_ablation_causal_lab.csv"),
    ("greenhouse", sorted(p for p in DATA.glob("greenhouse_*")
                          if p.is_dir() and (p / "mv_clicks.json").exists()),
     ABL / "_ablation_causal_greenhouse.csv"),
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
                    "parallax_causal": select_parallax_causal(cr, ju, intr, views, K),
                    "uncertainty_causal": vs.select_uncertainty_causal(cr, ju, intr, views, K, n=200),
                }
                for s, S in sel.items():
                    r = vs.evaluate(cr, ju, intr, views, S, gt_mm=gt, n=N_MC)
                    ok = r["L"] is not None and r["p95_mm"] < vs._BIG
                    ae = abs(r["err_mm"]) if (ok and gt and r.get("err_mm") is not None) else None
                    rows.append({
                        "plant": pdir.name, "petiole": pid, "budget": K, "strategy": s,
                        "gt_mm": gt, "ok": int(ok),
                        "ci_mm": round(r["p95_mm"], 3) if ok else "",
                        "abs_err_mm": round(ae, 3) if ae is not None else "",
                        "catastrophic": int(ae is not None and ae > 20.0),
                        "pool": len(pool),
                        "views": " ".join(str(x) for x in S),
                    })
            if n_pet % 10 == 0:
                print(f"  ...{n_pet} petioles, {len(rows)} rows, {time.time()-t0:.0f}s", flush=True)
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
    print(f"CAUSAL re-run, budgets = {budgets}   (MC n={N_MC})")
    for name, sessions, out in COHORTS:
        print(f"\n===== {name}: {len(sessions)} sessions =====")
        run(sessions, out, budgets)


if __name__ == "__main__":
    main()
