# -*- coding: utf-8 -*-
"""Single pooled width test per cohort (Section 4.3 / Section 3.8).

For every petiole measured by both target-aware policies at a budget of five,
six or seven views, the per-petiole width difference (max-parallax CI minus
uncertainty-policy CI, mm) is averaged over those budgets. Each cohort then
gets ONE test: the Wilcoxon signed-rank statistic of these pooled differences,
assessed under the plant-level sign-flip cluster permutation of Section 3.8
(whole plants flipped together, 100,000 permutations, two-sided), so the
multiplicity of the six per-budget tests never arises and within-plant
dependence is respected.

Reads : data/ablation/_ablation_detail_dense5_causal.csv
        data/ablation/_ablation_detail_greenhouse_dense5_causal.csv
Writes: data/ablation/_width_pooled_test.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
DATA = HERE / "data" / "ablation"
BUDGETS = (5, 6, 7)
N_PERM = 100_000
SEED = 0


def _key(d: pd.DataFrame) -> pd.Series:
    return d["plant"].astype(str) + "|" + d["petiole"].astype(str)


def _signed_rank(d: np.ndarray) -> float:
    nz = d[d != 0]
    if len(nz) == 0:
        return 0.0
    r = pd.Series(np.abs(nz)).rank().to_numpy()
    return float(np.sum(np.sign(nz) * r))


def main() -> None:
    out = {"budgets": list(BUDGETS), "n_permutations": N_PERM,
           "statistic": "Wilcoxon signed-rank of per-petiole mean width "
                        "difference (parallax minus ours, mm), plant-level "
                        "sign-flip permutation, two-sided", "cohorts": []}
    for cname, fn in [("laboratory", "_ablation_detail_dense5_causal.csv"),
                      ("greenhouse", "_ablation_detail_greenhouse_dense5_causal.csv")]:
        df = pd.read_csv(DATA / fn)
        recs = {}
        for K in BUDGETS:
            a = df[(df["budget"] == K) & (df["strategy"] == "uncertainty_causal")
                   & df["ci_mm"].notna()]
            b = df[(df["budget"] == K) & (df["strategy"] == "parallax_causal")
                   & df["ci_mm"].notna()]
            a = a.set_index(_key(a))
            b = b.set_index(_key(b))
            for k in a.index.intersection(b.index):
                recs.setdefault(k, []).append(b.loc[k, "ci_mm"] - a.loc[k, "ci_mm"])
        ks = sorted(recs)
        d = np.array([np.mean(recs[k]) for k in ks])
        plants = np.array([k.split("|")[0] for k in ks])
        uplants = np.unique(plants)
        pi = np.searchsorted(uplants, plants)
        obs = _signed_rank(d)
        rng = np.random.default_rng(SEED)
        cnt = 0
        for _ in range(N_PERM):
            s = rng.choice([-1.0, 1.0], size=len(uplants))
            if abs(_signed_rank(d * s[pi])) >= abs(obs):
                cnt += 1
        p = (cnt + 1) / (N_PERM + 1)
        out["cohorts"].append({
            "cohort": cname, "n_petioles": int(len(d)), "n_plants": int(len(uplants)),
            "signed_rank_obs": obs,
            "median_diff_mm": round(float(np.median(d)), 3),
            "share_favoring_ours": round(float(np.mean(d > 0)), 3),
            "p_two_sided": round(p, 5)})
        print(out["cohorts"][-1])
    (DATA / "_width_pooled_test.json").write_text(json.dumps(out, indent=1))
    print("wrote", DATA / "_width_pooled_test.json")


if __name__ == "__main__":
    main()
