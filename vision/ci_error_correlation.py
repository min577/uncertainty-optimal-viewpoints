# -*- coding: utf-8 -*-
"""CI-vs-|error| analysis for the causal view-selection ablation (Section 4.3/4.4).

Produces every number quoted in the manuscript for:
  - Spearman(CI, |err|) per cohort x budget x strategy, with a plant-cluster
    bootstrap 95% interval (the interval's diagnostic validity);
  - effect-size decomposition of the "median interval 8-21% narrower" claim
    (paired % reduction quartiles, Hodges-Lehmann paired difference,
    matched-pairs rank-biserial correlation, identical-selection pair counts);
  - paired Spearman(dCI, dErr) ours vs max-parallax (does a narrower predicted
    interval buy a lower realized error on the same petiole);
  - large-error (>10 mm) counts per policy on the common measured set.

Reads : data/ablation/_ablation_detail_dense5_causal.csv
        data/ablation/_ablation_detail_greenhouse_dense5_causal.csv
Writes: data/ablation/_ci_error_corr.json
        data/ablation/_ci_error_fig.csv   (tidy per-petiole export for figures)

Only the *_causal strategy columns are used for the target-aware policies; the
plain 'uncertainty' strategy in the same CSVs is the pre-fix hindsight variant
and must never be quoted as a policy result.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

HERE = Path(__file__).resolve().parent.parent
DATA = HERE / "data" / "ablation"

STRATS = ["uncertainty_causal", "parallax_causal", "coverage"]
RNG = np.random.default_rng(0)
N_BOOT = 2000


def _key(d: pd.DataFrame) -> pd.Series:
    return d["plant"].astype(str) + "|" + d["petiole"].astype(str)


def _cluster_boot_spearman(sub: pd.DataFrame, n_boot: int = N_BOOT):
    arrs = [(g["ci_mm"].to_numpy(), g["abs_err_mm"].to_numpy())
            for _, g in sub.groupby("plant")]
    m = len(arrs)
    vals = []
    for _ in range(n_boot):
        idx = RNG.integers(0, m, m)
        ci = np.concatenate([arrs[i][0] for i in idx])
        er = np.concatenate([arrs[i][1] for i in idx])
        if len(np.unique(ci)) < 3:
            continue
        vals.append(spearmanr(ci, er).statistic)
    if not vals:
        return None, None
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main() -> None:
    lab = pd.read_csv(DATA / "_ablation_detail_dense5_causal.csv")
    gh = pd.read_csv(DATA / "_ablation_detail_greenhouse_dense5_causal.csv")
    out = {"correlation": [], "pooled_K4_7": [], "effect_size": [], "paired_dci_derr": []}
    fig_rows = []

    for cname, df in [("laboratory", lab), ("greenhouse", gh)]:
        # 1) within-policy Spearman(CI, |err|), measured petioles at each budget
        for K in range(2, 8):
            for s in STRATS:
                sub = df[(df["budget"] == K) & (df["strategy"] == s)
                         & df["ci_mm"].notna() & df["abs_err_mm"].notna()]
                if len(sub) < 8:
                    continue
                sp = spearmanr(sub["ci_mm"], sub["abs_err_mm"])
                lo, hi = _cluster_boot_spearman(sub)
                out["correlation"].append({
                    "cohort": cname, "K": K, "strategy": s, "n": int(len(sub)),
                    "spearman": round(float(sp.statistic), 3),
                    "p": float(sp.pvalue),
                    "cluster_lo": None if lo is None else round(lo, 3),
                    "cluster_hi": None if hi is None else round(hi, 3),
                })
        for s in STRATS:
            sub = df[(df["budget"].between(4, 7)) & (df["strategy"] == s)
                     & df["ci_mm"].notna() & df["abs_err_mm"].notna()]
            sp = spearmanr(sub["ci_mm"], sub["abs_err_mm"])
            out["pooled_K4_7"].append({
                "cohort": cname, "strategy": s, "n": int(len(sub)),
                "spearman": round(float(sp.statistic), 3), "p": float(sp.pvalue)})

        # 2) + 3) paired ours vs parallax on the common measured set
        for K in range(3, 8):
            a = df[(df["budget"] == K) & (df["strategy"] == "uncertainty_causal")
                   & df["ci_mm"].notna() & df["abs_err_mm"].notna()]
            b = df[(df["budget"] == K) & (df["strategy"] == "parallax_causal")
                   & df["ci_mm"].notna() & df["abs_err_mm"].notna()]
            a = a.set_index(_key(a))
            b = b.set_index(_key(b))
            com = a.index.intersection(b.index)
            n = len(com)
            if n < 10:
                continue
            ao, bo = a.loc[com], b.loc[com]
            dci = bo["ci_mm"].to_numpy() - ao["ci_mm"].to_numpy()
            derr = bo["abs_err_mm"].to_numpy() - ao["abs_err_mm"].to_numpy()
            pct = 100 * dci / bo["ci_mm"].to_numpy()
            walsh = (dci[:, None] + dci[None, :]) / 2
            hl = float(np.median(walsh[np.triu_indices(n)]))
            w = wilcoxon(ao["ci_mm"], bo["ci_mm"])
            nz = dci[dci != 0]
            ranks = pd.Series(np.abs(nz)).rank().to_numpy()
            rp, rm = ranks[nz > 0].sum(), ranks[nz < 0].sum()
            rbc = float((rp - rm) / (rp + rm)) if rp + rm > 0 else None
            sp = spearmanr(dci, derr)
            out["effect_size"].append({
                "cohort": cname, "K": K, "n_common": n,
                "n_identical_ci": int((np.abs(dci) < 1e-9).sum()),
                "median_ratio_pct": round(float(
                    100 * (bo["ci_mm"].median() - ao["ci_mm"].median())
                    / bo["ci_mm"].median()), 1),
                "paired_pct_p25": round(float(np.percentile(pct, 25)), 1),
                "paired_pct_median": round(float(np.median(pct)), 1),
                "paired_pct_p75": round(float(np.percentile(pct, 75)), 1),
                "hodges_lehmann_mm": round(hl, 2),
                "median_parallax_ci_mm": round(float(bo["ci_mm"].median()), 2),
                "wilcoxon_p": float(w.pvalue),
                "rank_biserial": None if rbc is None else round(rbc, 2),
            })
            out["paired_dci_derr"].append({
                "cohort": cname, "K": K, "n": n,
                "spearman": round(float(sp.statistic), 3), "p": float(sp.pvalue),
                "median_derr_mm": round(float(np.median(derr)), 2),
                "mean_derr_mm": round(float(np.mean(derr)), 2),
                "n_err_gt10_ours": int((ao["abs_err_mm"] > 10).sum()),
                "n_err_gt10_parallax": int((bo["abs_err_mm"] > 10).sum()),
            })
            for k_ in com:
                fig_rows.append({
                    "cohort": cname, "K": K, "petiole": k_,
                    "ci_ours_mm": ao.loc[k_, "ci_mm"],
                    "ci_parallax_mm": bo.loc[k_, "ci_mm"],
                    "abs_err_ours_mm": ao.loc[k_, "abs_err_mm"],
                    "abs_err_parallax_mm": bo.loc[k_, "abs_err_mm"],
                })

    (DATA / "_ci_error_corr.json").write_text(json.dumps(out, indent=1))
    pd.DataFrame(fig_rows).to_csv(DATA / "_ci_error_fig.csv", index=False)
    print(f"wrote {DATA / '_ci_error_corr.json'} and _ci_error_fig.csv "
          f"({len(fig_rows)} paired rows)")


if __name__ == "__main__":
    main()
