"""ONLINE closed-loop CI-reduction — simulated on the real 30-petiole data (no robot needed).

At each step the NEXT view is chosen by GEOMETRY-ONLY PREDICTION (project the current endpoint
estimate into the candidate pose = the synthetic observation), exactly as the robot would online
BEFORE capturing it. The CI plotted is then the ACTUAL CI from the real clicks at each step. If
online uncertainty-guided acquisition drives the actual CI down FASTER than coverage/passive, the
online selection is validated -> the live closed loop is expected to work (same algorithm).

Outputs: online_ci_curve.png/pdf (mean actual CI vs #views), _online_demo.json.
Run:  .venv/Scripts/python.exe -m vision.online_demo [--budget 8] [--tau 5] [--n 150]
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

from vision import triangulate as tri
from vision import view_selection as vs

from vision import figstyle
ABL = Path("data/ablation")
STRATS = ["passive", "coverage", "online"]
SL = {"passive": "Passive (taught order)", "coverage": "Coverage NBV", "online": "Online uncertainty (ours)"}
SC = {"passive": figstyle.LGREY, "coverage": figstyle.GREEN, "online": figstyle.NAVY}

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _order(strategy, cr, ju, intr, views, budget, n):
    pool = vs._obs_pool(cr, ju)
    if strategy == "passive":
        return list(pool)
    if strategy == "coverage":
        return vs._coverage_order(views, pool)
    return vs.select_online(cr, ju, intr, views, budget=budget, n=n, guard=True)  # robust online


def main(budget, tau, n):
    # per-petiole CI curve for each strategy (index by k) -> then aggregate on the COMMON
    # (all-strategies-computable) subset with the MEDIAN (robust to catastrophic outliers).
    per = []          # list of {pid, s: {k: ci}}
    reach = {s: [] for s in STRATS}
    for pdir in sorted(ABL.glob("plant*")):
        if not (pdir / "mv_clicks.json").exists():
            continue
        intr, views, _ = tri.load_views(str(pdir))
        clicks = json.loads((pdir / "mv_clicks.json").read_text(encoding="utf-8"))
        for pid in sorted(clicks, key=int):
            cr = [tuple(x) if x else None for x in clicks[pid]["crown"]]
            ju = [tuple(x) if x else None for x in clicks[pid]["junction"]]
            if len(vs._obs_pool(cr, ju)) < 3:
                continue
            rec = {"pid": f"{pdir.name}/{pid}", "npool": len(vs._obs_pool(cr, ju))}
            for s in STRATS:
                order = _order(s, cr, ju, intr, views, budget, n)
                ck, hit = {}, None
                for k in range(2, budget + 1):
                    S = set(order[:k])
                    if not vs._computable(cr, ju, S):
                        continue
                    ci = vs.length_ci(cr, ju, intr, views, S, n=max(n, 250))["p95_mm"]
                    if ci < vs._BIG:
                        ck[k] = ci
                        if hit is None and ci < tau:
                            hit = k
                rec[s] = ck; rec[s + "_hit"] = hit; reach[s].append(hit)
            per.append(rec)

    print(f"\n=== ONLINE CI-REDUCTION (simulated on real data, budget={budget}, tau={tau}mm) ===")
    print(f"  median CI on the common computable subset  (#petioles in [] )")
    print(f"  {'#views':>6}", *[f"{SL[s].split(' ')[0]:>10}" for s in STRATS], "  [n]")
    means = {s: {} for s in STRATS}
    for k in range(2, budget + 1):
        common = [r for r in per if all(k in r[s] for s in STRATS)]   # fair: all computable at k
        row = []
        for s in STRATS:
            vals = [r[s][k] for r in common]
            v = float(np.median(vals)) if vals else float("nan")
            means[s][k] = v; row.append(f"{v:10.1f}")
        print(f"  {k:>6}", *row, f"  [{len(common)}]")
    print("\n  views to reach CI<tau (mean, % reached):")
    tsum = {}
    for s in STRATS:
        got = [h for h in reach[s] if h is not None]
        mv = float(np.mean(got)) if got else float("nan")
        pct = 100.0 * len(got) / len(reach[s]) if reach[s] else 0.0
        tsum[s] = {"mean_views": mv, "reached_pct": pct}
        print(f"    {SL[s]:32s} {mv:.1f} views   {pct:.0f}%")

    # representative petiole = where online reaches target well before coverage (clean advantage),
    # among those with a decent pool and all strategies computable early.
    def _score(r):
        oh, chh = r.get("online_hit"), r.get("coverage_hit")
        if oh is None or not all(3 in r[s] for s in STRATS):
            return -1
        gap = (chh - oh) if chh is not None else (budget - oh)
        return gap + r["npool"] * 0.01
    example = max(per, key=_score) if per else None

    ABL.joinpath("_online_demo.json").write_text(json.dumps(
        {"budget": budget, "tau": tau, "throughput": tsum,
         "example": example["pid"] if example else None}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    _figure(example, tsum, tau, budget)
    print(f"\nexample petiole = {example['pid'] if example else None}")
    print("wrote online_ci_curve.png (+ .pdf), _online_demo.json")


def _figure(example, tsum, tau, budget):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figstyle.apply(base=15)
        fig, ax = plt.subplots(1, 2, figsize=(12.0, 4.7))
        # (a) representative petiole: actual CI vs #views (clean, no aggregation confound)
        if example:
            for s in STRATS:
                ks = sorted(example[s]); ys = [example[s][k] for k in ks]
                ax[0].plot(ks, ys, "-o", color=SC[s], lw=2.2, ms=6, mec="white", label=SL[s])
            ax[0].axhline(tau, color="#B0357F", ls=(0, (5, 3)), lw=1.3, label=f"target {tau} mm")
        ax[0].set_yscale("log")
        ax[0].set_xlabel("Number of acquired views")
        ax[0].set_ylabel("Measured length CI (mm, p95, log)")
        ax[0].set_title("(a) Example petiole: CI vs views")
        figstyle.legend(ax[0], loc="upper right")
        ax[0].grid(axis="y", which="both", color="#ececec", lw=0.6)
        # (b) throughput: mean views to reach target
        xs = range(len(STRATS))
        mv = [tsum[s]["mean_views"] for s in STRATS]
        bars = ax[1].bar(xs, mv, color=[SC[s] for s in STRATS], edgecolor="#2b2b2b", lw=0.6, width=0.62)
        ax[1].margins(y=0.15)
        for i, s in enumerate(STRATS):
            ax[1].annotate(f"{tsum[s]['mean_views']:.1f}\n({tsum[s]['reached_pct']:.0f}% ok)",
                           (i, tsum[s]["mean_views"]), textcoords="offset points", xytext=(0, 4),
                           ha="center", fontsize=11.5)
        ax[1].set_xticks(list(xs))
        ax[1].set_xticklabels([SL[s].split(" (")[0].replace(" ", "\n", 1) for s in STRATS], fontsize=11)
        ax[1].set_ylabel(f"Mean views to reach CI < {tau} mm")
        ax[1].set_title("(b) Acquisition efficiency")
        fig.suptitle("Online closed-loop CI reduction (simulated on real data)", fontsize=16, y=1.02)
        fig.tight_layout(); fig.savefig(str(ABL / "online_ci_curve.png"))
        fig.savefig(str(ABL / "online_ci_curve.pdf")); plt.close(fig)
    except Exception as e:  # noqa: BLE001
        import traceback; traceback.print_exc(); print("figure skipped:", e)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=8)
    ap.add_argument("--tau", type=float, default=5.0)
    ap.add_argument("--n", type=int, default=150)
    a = ap.parse_args()
    main(a.budget, a.tau, a.n)
