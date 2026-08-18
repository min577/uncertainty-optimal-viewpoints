"""Dense-budget view-selection ablation, for BOTH cohorts.

`aggregate_ablation` only evaluates budgets (3, 4, 6), which makes the ablation figure a
two-segment kink rather than a curve and hides where the strategies saturate. This runs the
same per-petiole comparison over a dense range of budgets and writes the per-petiole detail
that `fig_ablation_forest` consumes.

It also restores the missing GREENHOUSE runner: `aggregate_ablation` only ever walked
`data/ablation/plant*`, and whatever produced `_ablation_detail_greenhouse.csv` was lost.

Outputs (in data/ablation/):
  _ablation_detail_dense.csv              laboratory  (plant01..plant20)
  _ablation_detail_greenhouse_dense.csv   greenhouse  (greenhouse_v1, greenhouse_p2..p15)

Run:  .venv/Scripts/python.exe -m vision.ablation_budgets [--budgets 2,3,4,5,6,7,8,10]
"""
from __future__ import annotations
import argparse, csv, json, sys, time
from pathlib import Path

from vision import triangulate as tri
from vision import view_selection as vs

ABL = Path("data/ablation")
DATA = Path("data")
N_MC = 300
DEFAULT_BUDGETS = (2, 3, 4, 5, 6, 7, 8, 10)

COHORTS = [
    ("laboratory", sorted(p for p in ABL.glob("plant*") if p.is_dir()),
     ABL / "_ablation_detail_dense.csv"),
    ("greenhouse", sorted(p for p in DATA.glob("greenhouse_*")
                          if p.is_dir() and (p / "mv_clicks.json").exists()),
     ABL / "_ablation_detail_greenhouse_dense.csv"),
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
                    "passive": vs.select_passive(cr, ju, K),
                    "random": vs.select_random(cr, ju, views, K, seed=1),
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
                    })
        print(f"  [{si}/{len(sessions)}] {pdir.name:22} petioles so far {n_pet:3d} "
              f"rows {len(rows):5d}  {time.time()-t0:6.1f}s", flush=True)

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["plant", "petiole", "budget", "strategy", "gt_mm",
                                          "ok", "ci_mm", "abs_err_mm", "catastrophic"])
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
