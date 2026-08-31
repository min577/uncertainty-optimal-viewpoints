# -*- coding: utf-8 -*-
"""Failure decomposition of the causal view-selection policy (Section 4.3).

For each budget K, the petioles the causal uncertainty policy fails to bring to
the 5 mm raw-interval target are attributed to one of three causes by
re-scoring with a hindsight oracle, which is the SAME greedy selection over the
SAME candidate pool but allowed to score each candidate with its real
observation instead of the forward projection (this is exactly the pre-fix
'uncertainty' strategy retained in the detail CSVs, re-used here as an upper
bound and never as a policy result):

  A  beyond-pool    : even the full observation pool leaves the raw CI > 5 mm
                      (endpoint visibility / triangulation geometry);
  B  budget-limited : the full pool attains 5 mm but the greedy oracle cannot
                      within K views (an upper bound on true budget limitation,
                      since greedy need not find the best subset);
  C  information    : the oracle attains 5 mm within K views but causal scoring
                      does not (a lower bound on the information-limited share).

Reads : data/ablation/_ablation_detail_dense5_causal.csv
        data/ablation/_ablation_detail_greenhouse_dense5_causal.csv
        data/ablation/_results_combined.csv         (full-pool CI per petiole)
        data/ablation/_cohort_gap.json              (lab per-endpoint visibility)
Writes: data/ablation/_failure_decomposition.json

NOTE plant-name mapping: _results_combined.csv names greenhouse plants
'gh_p1'..'gh_p15'; the detail CSVs use 'greenhouse_p2'..'greenhouse_p15' plus
'greenhouse_v1' which IS gh_p1.
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent.parent
DATA = HERE / "data" / "ablation"
TAU = 5.0


def _key(d: pd.DataFrame) -> pd.Series:
    return d["plant"].astype(str) + "|" + d["petiole"].astype(str)


def main() -> None:
    lab = pd.read_csv(DATA / "_ablation_detail_dense5_causal.csv")
    gh = pd.read_csv(DATA / "_ablation_detail_greenhouse_dense5_causal.csv")
    rc = pd.read_csv(DATA / "_results_combined.csv")
    rc["plant2"] = (rc["plant"].str.replace("gh_p1$", "greenhouse_v1", regex=True)
                                .str.replace("gh_", "greenhouse_", regex=False))
    rc["k"] = rc["plant2"] + "|" + rc["petiole"].astype(str)
    full_ok = dict(zip(rc["k"], rc["ci_full_mm"] <= TAU))
    assert len(full_ok) == 147 and all(k in full_ok for k in rc["k"])

    out = {"tau_mm": TAU, "decomposition": [], "oracle_levels": [],
           "visibility_beyond_pool": {}}

    for cname, df, n in [("laboratory", lab, 92), ("greenhouse", gh, 55)]:
        for K in range(2, 8):
            cz = df[(df["budget"] == K) & (df["strategy"] == "uncertainty_causal")]
            oz = df[(df["budget"] == K) & (df["strategy"] == "uncertainty")]
            cz = cz.set_index(_key(cz))
            oz = oz.set_index(_key(oz))
            s = a = b = c = 0
            for k in cz.index:
                c_ok = pd.notna(cz.loc[k, "ci_mm"]) and cz.loc[k, "ci_mm"] <= TAU
                o_ok = (k in oz.index and pd.notna(oz.loc[k, "ci_mm"])
                        and oz.loc[k, "ci_mm"] <= TAU)
                if k not in full_ok:
                    raise KeyError(f"unmapped petiole {k}")
                if c_ok:
                    s += 1
                elif not full_ok[k]:
                    a += 1
                elif not o_ok:
                    b += 1
                else:
                    c += 1
            assert s + a + b + c == n
            out["decomposition"].append({
                "cohort": cname, "K": K, "N": n, "success": s,
                "beyond_pool": a, "budget_limited": b, "information_limited": c})
            out["oracle_levels"].append({
                "cohort": cname, "K": K,
                "oracle": int(((oz["ci_mm"].notna()) & (oz["ci_mm"] <= TAU)).sum())})

    cg = pd.DataFrame(json.loads((DATA / "_cohort_gap.json").read_text()))
    cg["k"] = cg["plant"].astype(str) + "|" + cg["petiole"].astype(str)
    cg["scarce"] = cg[["n_crown", "n_junc"]].min(axis=1)
    lab_fail = [k for k, v in full_ok.items() if k.startswith("plant") and not v]
    lab_okk = [k for k, v in full_ok.items() if k.startswith("plant") and v]
    out["visibility_beyond_pool"] = {
        "laboratory_beyond_pool_n": len(lab_fail),
        "scarce_endpoint_median_views_beyond_pool":
            float(cg[cg["k"].isin(lab_fail)]["scarce"].median()),
        "scarce_endpoint_median_views_attainable":
            float(cg[cg["k"].isin(lab_okk)]["scarce"].median()),
        "total_views": 27,
    }

    (DATA / "_failure_decomposition.json").write_text(json.dumps(out, indent=1))
    for r in out["decomposition"]:
        if r["K"] >= 4:
            print(r)
    print(out["visibility_beyond_pool"])
    ol = {(r["cohort"], r["K"]): r["oracle"] for r in out["oracle_levels"]}
    print("oracle@7:", ol[("laboratory", 7)], "/62 lab;",
          ol[("greenhouse", 7)], "/46 gh")


if __name__ == "__main__":
    main()
