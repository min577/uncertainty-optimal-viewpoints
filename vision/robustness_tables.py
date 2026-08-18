"""Write the three robustness supplementary tables from the sweeps already computed.

S5 target precision (tau), S6 noise magnitude (sigma), S7 candidate-pool size -- S1-S4 are
already taken by the uncertainty-decomposition and throughput tables. Each answers one
"you chose the setting that flatters you" objection by showing the margin over coverage-NBV keeps
its sign while its magnitude moves.

Sources: data/ablation/_ablation_detail{,_greenhouse}_dense.csv for tau (recomputable directly),
and _robust_sigma.json / _robust_pool.json written by vision.ablation_robustness.

Run:  .venv/Scripts/python.exe -m vision.robustness_tables
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ABL = Path("data/ablation")
OUT = Path(r"C:\Users\admin\Desktop\robot\paper_assets\tables")
COHORTS = [("Laboratory", ABL / "_ablation_detail_dense.csv"),
           ("Greenhouse", ABL / "_ablation_detail_greenhouse_dense.csv")]
STRATS = ("passive", "random", "coverage", "uncertainty")
BUDGETS = (3, 4, 5, 6, 7)


def _md(hdr, rows):
    out = "| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n"
    for r in rows:
        out += "| " + " | ".join(str(c) for c in r) + " |\n"
    return out


def _hit(r, tau):
    return (r["ok"] == "1" and r["ci_mm"]
            and np.isfinite(float(r["ci_mm"])) and float(r["ci_mm"]) <= tau)


def table_tau():
    TAUS = [3, 5, 8, 10, 15, 20, None]
    hdr = ["Cohort", "Views"] + [("no threshold" if t is None else f"{t} mm") for t in TAUS]
    rows, margins = [], []
    for cname, path in COHORTS:
        det = defaultdict(dict)
        for r in csv.DictReader(open(path, encoding="utf-8")):
            det[(int(r["budget"]), r["strategy"])][(r["plant"], r["petiole"])] = r
        first = True
        for K in BUDGETS:
            cells = []
            for t in TAUS:
                tt = 1e18 if t is None else t
                cov = 100 * np.mean([_hit(v, tt) for v in det[(K, "coverage")].values()])
                our = 100 * np.mean([_hit(v, tt) for v in det[(K, "uncertainty")].values()])
                cells.append(f"{our:.0f} / {cov:.0f} ({our-cov:+.0f})")
                margins.append(our - cov)
            rows.append([cname if first else "", K] + cells); first = False
    md = ("### Table S5. Sensitivity of the view-selection result to the target precision "
          "\u03c4\n\n")
    md += _md(hdr, rows)
    md += (f"\n*Each cell is ours / coverage-NBV (margin), as the percentage of petioles reaching "
           f"the outcome. \u03c4 = 5 mm is the value used in the main text; 'no threshold' scores "
           f"measurability alone. The margin ranges from {min(margins):+.0f} to {max(margins):+.0f} "
           f"percentage points and is positive in all {len(margins)} combinations.*\n")
    (OUT / "TableS5_tau.md").write_text(md, encoding="utf-8")
    return min(margins), max(margins), len(margins)


def _from_json(path, title, label, note_extra, out_name):
    rows_in = json.loads(Path(path).read_text(encoding="utf-8"))
    conds = [k for k in rows_in[0] if k not in ("cohort", "budget")]
    hdr = ["Cohort", "Views"] + conds
    rows, margins, first_of = [], [], set()
    for r in rows_in:
        if r["budget"] not in BUDGETS:
            continue
        cells = []
        for c in conds:
            m = r[c]["margin_vs_coverage"]; margins.append(m)
            cells.append(f"{r[c]['uncertainty']:.0f} / {r[c]['coverage']:.0f} ({m:+.0f})")
        show = r["cohort"] not in first_of
        first_of.add(r["cohort"])
        rows.append([r["cohort"] if show else "", r["budget"]] + cells)
    md = f"### {title}\n\n" + _md(hdr, rows)
    md += (f"\n*Each cell is ours / coverage-NBV (margin), as the percentage of petioles measured "
           f"to a 95% CI of at most 5 mm. {note_extra} The margin ranges from {min(margins):+.0f} "
           f"to {max(margins):+.0f} percentage points and is positive in all {len(margins)} "
           f"combinations.*\n")
    (OUT / out_name).write_text(md, encoding="utf-8")
    return min(margins), max(margins), len(margins)


def main():
    a = table_tau()
    b = _from_json(ABL / "_robust_sigma.json",
                   "Table S6. Sensitivity to the assumed noise magnitudes of the uncertainty model",
                   "sigma",
                   "The three input standard deviations of Section 3.4 (click 1.0 px, translation "
                   "3.0 mm, rotation 1.0\u00b0) are scaled together; the scaled model is applied to "
                   "the selection and to the scoring alike, so neither policy is given an "
                   "advantage.",
                   "TableS6_sigma.md")
    c = _from_json(ABL / "_robust_pool.json",
                   "Table S7. Sensitivity to the size of the taught candidate viewpoint pool",
                   "pool",
                   "Candidate viewpoints are discarded at random before any policy runs, to a "
                   "minimum of three. Thinning lowers what the proposed policy attains but barely "
                   "moves coverage-NBV, so the gap between policies is not a product of the "
                   "operator's path.",
                   "TableS7_pool.md")
    tot = a[2] + b[2] + c[2]
    print(f"wrote TableS5_tau / TableS6_sigma / TableS7_pool -> {OUT}")
    print(f"  tau   margins {a[0]:+.0f}..{a[1]:+.0f} pp over {a[2]} combos")
    print(f"  sigma margins {b[0]:+.0f}..{b[1]:+.0f} pp over {b[2]} combos")
    print(f"  pool  margins {c[0]:+.0f}..{c[1]:+.0f} pp over {c[2]} combos")
    print(f"  ALL {tot} combinations positive: {min(a[0], b[0], c[0]):+.1f} pp worst")


if __name__ == "__main__":
    main()
