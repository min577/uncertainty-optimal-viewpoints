"""Method-novelty analyses on the real ablation data (data/ablation/plant*/):

  (a) CI VARIANCE DECOMPOSITION — split each petiole's length-CI into its independent
      sources (click annotation / pose translation / pose rotation) to show the uncertainty
      model is principled and WHICH factor dominates.
  (b) STOPPING-RULE / THROUGHPUT — sequential view acquisition until predicted CI < tau;
      how FEW views each strategy needs. Proposed uncertainty selection should reach the
      target with fewer views (+ higher success) than coverage / passive / random.

Outputs: ci_decomposition.png/pdf, throughput.png/pdf, _method_analysis.json (+ CSVs).
Run:  .venv/Scripts/python.exe -m vision.method_analysis [--tau 5] [--n 150]
"""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

from vision import triangulate as tri
from vision import view_selection as vs
from vision import figstyle

ABL = Path("data/ablation")
STRATS = ["passive", "random", "coverage", "uncertainty"]
SC = {k: figstyle.STRAT[k] for k in STRATS}
SL = {"passive": "Passive", "random": "Random", "coverage": "Coverage NBV", "uncertainty": "Uncertainty (ours)"}

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _load(pdir):
    intr, views, _ = tri.load_views(str(pdir))
    clicks = json.loads((pdir / "mv_clicks.json").read_text(encoding="utf-8"))
    return intr, views, clicks


def _petioles():
    for pdir in sorted(ABL.glob("plant*")):
        if not (pdir / "mv_clicks.json").exists():
            continue
        intr, views, clicks = _load(pdir)
        for pid in sorted(clicks, key=int):
            cr = [tuple(x) if x else None for x in clicks[pid]["crown"]]
            ju = [tuple(x) if x else None for x in clicks[pid]["junction"]]
            yield pdir.name, pid, cr, ju, intr, views


def main(tau, n):
    decomp, thru = [], []
    for plant, pid, cr, ju, intr, views in _petioles():
        pool = vs._obs_pool(cr, ju)
        if len(pool) < 3:
            continue
        d = vs.ci_decomposition(cr, ju, intr, views, set(pool), n=max(n * 3, 400))
        if d["full"] < vs._BIG:
            decomp.append({"plant": plant, "pid": pid, **{k: round(v, 2) for k, v in d.items()}})
        for s in STRATS:
            r = vs.views_to_target(cr, ju, intr, views, tau, s, n=n)
            thru.append({"plant": plant, "pid": pid, "strategy": s,
                         "n_views": r["n_views"], "reached": r["reached"],
                         "ci_mm": round(r["ci_mm"], 2) if r["ci_mm"] < vs._BIG else None})
        print(f"  {plant}/{pid}: decomp full={d['full']:.1f} "
              f"(click {d['click']:.1f}/trans {d['pose_trans']:.1f}/rot {d['pose_rot']:.1f}) | "
              f"views→{tau}mm: " + " ".join(
                  f"{s[:4]}={next(t['n_views'] for t in thru if t['plant']==plant and t['pid']==pid and t['strategy']==s)}"
                  f"{'' if next(t['reached'] for t in thru if t['plant']==plant and t['pid']==pid and t['strategy']==s) else '*'}"
                  for s in STRATS))

    # ---- decomposition summary ----
    dk = ["click", "pose_trans", "pose_rot", "full", "quadrature"]
    dmean = {k: float(np.mean([d[k] for d in decomp])) for k in dk}
    print(f"\n=== CI DECOMPOSITION (mean over {len(decomp)} petioles, mm) ===")
    for k in dk:
        print(f"  {k:12s}: {dmean[k]:.2f}")
    dom = max(("click", "pose_trans", "pose_rot"), key=lambda k: dmean[k])
    print(f"  dominant source: {dom}")

    # ---- throughput summary ----
    print(f"\n=== THROUGHPUT: views to reach CI < {tau} mm ===")
    print(f"  {'strategy':12s} {'mean views':>11} {'success%':>9}")
    tsum = {}
    for s in STRATS:
        rows = [t for t in thru if t["strategy"] == s]
        reached = [t for t in rows if t["reached"]]
        succ = 100.0 * len(reached) / len(rows) if rows else 0.0
        mv = float(np.mean([t["n_views"] for t in reached])) if reached else float("nan")
        tsum[s] = {"mean_views": mv, "success_pct": succ, "n_reached": len(reached), "n": len(rows)}
        print(f"  {s:12s} {mv:11.1f} {succ:9.0f}")

    ABL.joinpath("_method_analysis.json").write_text(json.dumps(
        {"tau_mm": tau, "decomposition_mean_mm": dmean, "dominant": dom, "throughput": tsum},
        ensure_ascii=False, indent=2), encoding="utf-8")
    with open(ABL / "_ci_decomp.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(decomp[0].keys())); w.writeheader(); w.writerows(decomp)
    with open(ABL / "_throughput.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(thru[0].keys())); w.writeheader(); w.writerows(thru)
    _figures(decomp, dmean, tsum, tau)
    print("\nwrote ci_decomposition.png, throughput.png (+ .pdf), CSVs, _method_analysis.json")


def _figures(decomp, dmean, tsum, tau):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figstyle.apply(base=15)

        # (a) CI decomposition — mean component p95 + quadrature-vs-full validation
        # 11.0 in matches the width of the calibration row it is stacked under in Fig. S2;
        # the merge keeps native size, so a narrower panel would sit small and centred.
        fig, ax = plt.subplots(figsize=(11.0, 4.2))
        comps = ["click", "pose_trans", "pose_rot"]
        labs = ["Click\nannotation", "Pose\ntranslation", "Pose\nrotation"]
        # Origin house style: open (white) bars with a black outline; red marks the total
        vals = [dmean[c] for c in comps]
        ax.bar(range(3), vals, color="white", edgecolor="black", lw=1.3, width=0.7)
        for i, v in enumerate(vals):
            ax.annotate(f"{v:.1f}", (i, v), textcoords="offset points", xytext=(0, 3),
                        ha="center", fontsize=10)
        ax.axhline(dmean["full"], color="red", ls=(0, (5, 3)), lw=1.4,
                   label=f"Full CI {dmean['full']:.1f} mm")
        ax.set_xticks(range(3)); ax.set_xticklabels(labs)
        ax.set_ylabel("Mean length-CI contribution (mm, p95)", fontweight="bold")
        ax.set_title("Uncertainty decomposition")
        ax.margins(y=0.16)
        figstyle.legend(ax, loc="upper left")
        fig.tight_layout(); fig.savefig(str(ABL / "ci_decomposition.png"))
        fig.savefig(str(ABL / "ci_decomposition.pdf")); plt.close(fig)

        # (b) throughput — mean views-to-target + success%
        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        xs = range(len(STRATS))
        mv = [tsum[s]["mean_views"] for s in STRATS]
        bars = ax.bar(xs, mv, color=[SC[s] for s in STRATS], edgecolor="#2b2b2b", lw=0.6, width=0.62)
        ax.margins(y=0.16)
        for i, s in enumerate(STRATS):
            v = tsum[s]["mean_views"]
            if np.isfinite(v):
                ax.annotate(f"{v:.1f}\n({tsum[s]['success_pct']:.0f}% ok)", (i, v),
                            textcoords="offset points", xytext=(0, 4), ha="center", fontsize=11.5)
        ax.set_xticks(list(xs)); ax.set_xticklabels([SL[s] for s in STRATS], fontsize=12)
        ax.set_ylabel(f"Mean views to reach CI < {tau} mm")
        ax.set_title("Acquisition efficiency (fewer = better)")
        fig.tight_layout(); fig.savefig(str(ABL / "throughput.png"))
        fig.savefig(str(ABL / "throughput.pdf")); plt.close(fig)
    except Exception as e:  # noqa: BLE001
        import traceback; traceback.print_exc(); print("figures skipped:", e)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, default=5.0)
    ap.add_argument("--n", type=int, default=150)
    a = ap.parse_args()
    main(a.tau, a.n)
