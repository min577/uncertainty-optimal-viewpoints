"""Export the exact numbers plotted in Figure 5, so the figure can be redrawn in Origin.

One row per (cohort, strategy, view budget) with the plotted point, its Wilson 95% interval as
both bounds and as the +/- error-bar lengths Origin expects, and the counts behind it. The
ceiling line for each cohort is written to a second file.

Run:  .venv/Scripts/python.exe -m vision.export_fig5_csv
Out:  data/ablation/fig5_data.csv, data/ablation/fig5_ceiling.csv
"""
from __future__ import annotations
import csv
from pathlib import Path

from vision.fig_levels5_causal import levels, COHORTS, STRATS, TAU
from vision.fig_ablation_forest import ceiling

ABL = Path("data/ablation")

LABEL = {k: lab for k, lab, *_ in STRATS}
COLOR = {k: col for k, _, col, *_ in STRATS}


def main():
    out = ABL / "fig5_data.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cohort", "N_petioles", "strategy", "strategy_label", "hex_color",
                    "marker", "line_style",
                    "view_budget", "k_reaching_outcome", "percent",
                    "wilson_lo_percent", "wilson_hi_percent",
                    "errbar_minus", "errbar_plus"])
        for cname, path in COHORTS:
            data, N = levels(path)
            for key, lab, col, mk, ls in STRATS:
                # dash pattern as an Origin-readable "on,off,..." point list, "solid" for a full line
                dash = ls if isinstance(ls, str) else ",".join(str(v) for v in ls[1])
                for K, p, lo, hi, k in data.get(key, []):
                    w.writerow([cname, N, key, lab, col, mk, dash, K, k,
                                round(p, 2), round(lo, 2), round(hi, 2),
                                round(p - lo, 2), round(hi - p, 2)])
    print(f"wrote {out}")

    ceil = ceiling(TAU)
    out2 = ABL / "fig5_ceiling.csv"
    with open(out2, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cohort", "ceiling_percent", "meaning"])
        for cname, _ in COHORTS:
            w.writerow([cname, round(ceil[cname], 1),
                        "share of petioles reaching the outcome when every acquired view is used"])
    print(f"wrote {out2}")

    print("\nplot recipe: y = percent vs x = view_budget, one series per strategy, "
          "asymmetric y error bars from errbar_minus / errbar_plus, "
          "plus a horizontal dashed line at ceiling_percent per panel.")


if __name__ == "__main__":
    main()
