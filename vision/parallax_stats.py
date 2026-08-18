"""Full paired statistics for the proposed policy against the TARGET-AWARE parallax control,
using exactly the machinery already applied to coverage-NBV (McNemar exact, cluster bootstrap
over plants, cluster permutation over plants).

Produces the numbers that go into the revised Tables 4 and 5, and a merged per-petiole detail
file so the ablation figure can plot five strategies on one axis.

Run:  .venv/Scripts/python.exe -m vision.parallax_stats
"""
from __future__ import annotations
import csv, json
from collections import defaultdict
from pathlib import Path

import numpy as np

from vision.fig_ablation_forest import _mcnemar, _boot_diff_cluster, _perm_cluster

ABL = Path("data/ablation")
TAU = 5.0
BUDGETS = (2, 3, 4, 5, 6, 7)
STRATS = ("passive", "random", "coverage", "parallax", "uncertainty")

SOURCES = {
    "Laboratory": (ABL / "_ablation_detail_dense.csv", ABL / "_ablation_parallax_lab.csv"),
    "Greenhouse": (ABL / "_ablation_detail_greenhouse_dense.csv",
                   ABL / "_ablation_parallax_greenhouse.csv"),
}
MERGED = {"Laboratory": ABL / "_ablation_detail_dense5.csv",
          "Greenhouse": ABL / "_ablation_detail_greenhouse_dense5.csv"}


def _read(path, keep=None):
    out = defaultdict(dict)
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if keep and r["strategy"] not in keep:
            continue
        out[(int(r["budget"]), r["strategy"])][(r["plant"], r["petiole"])] = {
            "ok": r["ok"] == "1",
            "ci": float(r["ci_mm"]) if r["ci_mm"] else None,
            "ae": float(r["abs_err_mm"]) if r["abs_err_mm"] else None,
        }
    return out


def _hit(rec, tau=TAU):
    return bool(rec["ok"]) and rec["ci"] is not None and np.isfinite(rec["ci"]) and rec["ci"] <= tau


def main():
    summary = {}
    for cohort, (dense, par) in SOURCES.items():
        A = _read(dense)                       # passive/random/coverage/uncertainty
        B = _read(par, keep={"parallax"})      # the new control
        A.update(B)
        keys = sorted({k for (K, s), d in A.items() for k in d})
        N = len(keys)
        print(f"\n{'='*92}\n{cohort}  (N = {N} petioles)\n{'='*92}")

        # ---- levels (Table 4)
        print("  levels, k/N (%)")
        print(f"   {'K':>2} " + " ".join(f"{s:>16}" for s in STRATS))
        levels = {}
        for K in BUDGETS:
            row = {}
            for s in STRATS:
                d = A.get((K, s))
                row[s] = sum(1 for k in keys if k in d and _hit(d[k])) if d else None
            levels[K] = row
            print(f"   {K:>2} " + " ".join(
                f"{row[s]:>7}/{N:<3}({100*row[s]/N:>3.0f}%)" if row[s] is not None else f"{'-':>16}"
                for s in STRATS))

        # ---- paired vs parallax (Table 5)
        print("\n  paired: proposed vs parallax control")
        print(f"   {'K':>2} {'ours':>7} {'par':>7} {'D(pp)':>7} {'95% CI (cluster)':>20} "
              f"{'disc o/p':>10} {'McNemar':>10} {'perm':>10}")
        rows = []
        for K in BUDGETS:
            da, db = A.get((K, "parallax")), A.get((K, "uncertainty"))
            if not da or not db:
                continue
            ks = [k for k in keys if k in da and k in db]
            ha = [_hit(da[k]) for k in ks]; hb = [_hit(db[k]) for k in ks]
            plants = [k[0] for k in ks]
            b_only, a_only, p_mc = _mcnemar(ha, hb)
            diff, clo, chi = _boot_diff_cluster(plants, ha, hb)
            p_perm = _perm_cluster(plants, ha, hb)
            rows.append({"K": K, "N": len(ks), "ours": int(np.sum(hb)), "par": int(np.sum(ha)),
                         "delta_pp": round(diff, 1), "ci_lo": round(clo, 1), "ci_hi": round(chi, 1),
                         "disc_ours": b_only, "disc_par": a_only,
                         "mcnemar": p_mc, "perm": p_perm})
            print(f"   {K:>2} {int(np.sum(hb)):>7} {int(np.sum(ha)):>7} {diff:>+7.0f} "
                  f"{f'[{clo:+.0f}, {chi:+.0f}]':>20} {f'{b_only}/{a_only}':>10} "
                  f"{p_mc:>10.2g} {p_perm:>10.2g}")
        summary[cohort] = {"N": N, "levels": levels, "paired_vs_parallax": rows}

        # ---- merged detail for the figure
        with open(MERGED[cohort], "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["plant", "petiole", "budget", "strategy",
                                              "ok", "ci_mm", "abs_err_mm"])
            w.writeheader()
            for (K, s), d in sorted(A.items()):
                for (pl, pid), v in sorted(d.items()):
                    w.writerow({"plant": pl, "petiole": pid, "budget": K, "strategy": s,
                                "ok": int(v["ok"]),
                                "ci_mm": "" if v["ci"] is None else round(v["ci"], 3),
                                "abs_err_mm": "" if v["ae"] is None else round(v["ae"], 3)})
        print(f"\n  -> {MERGED[cohort]}")

    (ABL / "_parallax_stats.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"\n-> {ABL / '_parallax_stats.json'}")


if __name__ == "__main__":
    main()
