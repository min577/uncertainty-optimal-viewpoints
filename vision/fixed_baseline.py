"""Fixed-camera vs active-viewpoint baseline (paper necessity figure).

Emulates FIXED camera configurations from each petiole's captured pool and compares them
to the proposed active multi-view, on the real 30-petiole data:

  Monocular (1 view)      : depth-free metric length is IMPOSSIBLE (needs >=2 disparate
                            views) — reported as structurally 0% (commodity depth is dead on
                            thin organs, shown separately).
  Overhead stereo (fixed) : the 2 most top-down pool views (a ceiling/gantry-mounted rig) —
                            small parallax + crown occluded from above -> fails / high CI.
  Side stereo (narrow)    : the 2 most-horizontal, closest-azimuth views (a fixed compact
                            side rig) — limited parallax.
  Active multi-view (ours): uncertainty-selected views (budget 6) — wide spread, low CI.

Reports success rate / mean |err| vs caliper / mean CI per config, and a grouped-bar figure.
Run:  .venv/Scripts/python.exe -m vision.fixed_baseline [--budget 6] [--n 300]
"""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

from vision import triangulate as tri
from vision import view_selection as vs

ABL = Path("data/ablation")
from vision import figstyle
CONFIGS = ["monocular", "overhead_stereo", "side_stereo", "active"]
CLABEL = {"monocular": "Monocular\n(1 fixed view)", "overhead_stereo": "Overhead stereo\n(best fixed pair)",
          "side_stereo": "Side stereo\n(best fixed pair)", "active": "Active multi-view\n(ours)"}
CCOL = {"monocular": figstyle.LGREY, "overhead_stereo": figstyle.OCHRE,
        "side_stereo": figstyle.GREEN, "active": figstyle.NAVY}

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _axis_z(views, i):
    return float(np.asarray(views[i][0], float)[:, 2][2])   # optical-axis z (neg = looks down)


def _azimuth(views, i):
    a = np.asarray(views[i][0], float)[:, 2]
    return float(np.degrees(np.arctan2(a[1], a[0])))


def _best_pair(band, cr, ju, intr, views, n):
    """FAIREST fixed stereo: the CI-MINIMISING computable 2-view pair within a vantage band —
    i.e. the best a rigid stereo rig pointed at that vantage could achieve (not a strawman)."""
    best, bci = [], vs._BIG
    for a in range(len(band)):
        for b in range(a + 1, len(band)):
            S = {band[a], band[b]}
            if not vs._computable(cr, ju, S):
                continue
            ci = vs.length_ci(cr, ju, intr, views, S, n=n)["p95_mm"]
            if ci < bci:
                best, bci = [band[a], band[b]], ci
    return best


def _select_fixed(cfg, pool, views, cr, ju, intr, n):
    if not pool:
        return []
    if cfg == "monocular":
        return [min(pool, key=lambda i: _axis_z(views, i))][:1]      # 1 view (structurally fails)
    order = sorted(pool, key=lambda i: _axis_z(views, i))            # most top-down first
    half = max(2, len(order) // 2)
    if cfg == "overhead_stereo":
        band = order[:half]                                          # top-down (overhead) band
    elif cfg == "side_stereo":
        band = order[-half:]                                         # near-horizontal (side) band
    else:
        return []
    return _best_pair(band, cr, ju, intr, views, n)


def main(budget, n):
    rows = []
    for pdir in sorted(ABL.glob("plant*")):
        if not (pdir / "mv_clicks.json").exists():
            continue
        intr, views, _ = tri.load_views(str(pdir))
        clicks = json.loads((pdir / "mv_clicks.json").read_text(encoding="utf-8"))
        gt = json.loads((pdir / "gt.json").read_text(encoding="utf-8")).get("gt_mm", {})
        for pid in sorted(clicks, key=int):
            cr = [tuple(x) if x else None for x in clicks[pid]["crown"]]
            ju = [tuple(x) if x else None for x in clicks[pid]["junction"]]
            g = float(gt[pid]) if pid in gt else None
            pool = vs._obs_pool(cr, ju)
            for cfg in CONFIGS:
                S = (vs.select_uncertainty(cr, ju, intr, views, budget, n=min(n, 200))
                     if cfg == "active" else _select_fixed(cfg, pool, views, cr, ju, intr, min(n, 150)))
                comp = vs._computable(cr, ju, set(S))
                r = vs.length_ci(cr, ju, intr, views, set(S), n=n) if comp else {"L": None, "p95_mm": None}
                err = (r["L"] - g) if (comp and r["L"] is not None and g) else None
                rows.append({"plant": pdir.name, "pid": pid, "config": cfg,
                             "n_views": len(S), "computable": comp,
                             "L": r["L"], "err_mm": err, "ci_mm": r["p95_mm"] if comp else None})

    # ---- summary ----
    npet = len({(r["plant"], r["pid"]) for r in rows})
    print(f"\n=== FIXED-CAMERA vs ACTIVE (n={npet} petioles) ===")
    print(f"  {'config':16s} {'success%':>9} {'mean|err|':>10} {'meanCI':>8}")
    summ = {}
    for cfg in CONFIGS:
        rr = [r for r in rows if r["config"] == cfg]
        ok = [r for r in rr if r["computable"] and r["L"] is not None]
        succ = 100.0 * len(ok) / len(rr) if rr else 0.0
        aerr = [abs(r["err_mm"]) for r in ok if r["err_mm"] is not None]
        cis = [r["ci_mm"] for r in ok if r["ci_mm"] is not None and r["ci_mm"] < vs._BIG]
        me = float(np.mean(aerr)) if aerr else float("nan")
        mc = float(np.mean(cis)) if cis else float("nan")
        summ[cfg] = {"success_pct": succ, "mean_abs_err_mm": me, "mean_ci_mm": mc, "n": len(rr)}
        print(f"  {cfg:16s} {succ:9.0f} {me:10.1f} {mc:8.1f}")

    ABL.joinpath("_fixed_baseline.json").write_text(
        json.dumps({"n_petioles": npet, "summary": summ}, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(ABL / "_fixed_baseline.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    _figure(summ)
    print("wrote fixed_baseline.png (+ .pdf), _fixed_baseline.csv/json")


def _figure(summ):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figstyle.apply(base=15)
        fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.6))
        x = range(len(CONFIGS)); cols = [CCOL[c] for c in CONFIGS]
        for a, key, ylab, ttl, fmt in [
            (ax[0], "success_pct", "Measurable petioles (%)", "(a) Success rate", "{:.0f}"),
            (ax[1], "mean_abs_err_mm", "Mean |error| (mm)", "(b) Accuracy", "{:.1f}"),
            (ax[2], "mean_ci_mm", "Mean CI (mm)", "(c) Uncertainty", "{:.1f}")]:
            vals = [summ[c][key] for c in CONFIGS]
            bars = a.bar(x, vals, color=cols, edgecolor="#2b2b2b", lw=0.6, width=0.62)
            a.margins(y=0.15)
            for i, v in enumerate(vals):
                a.annotate("n/a" if (v != v) else fmt.format(v), (i, 0 if v != v else v),
                           textcoords="offset points", xytext=(0, 4), ha="center", fontsize=11.5)
            a.set_ylabel(ylab); a.set_title(ttl)
            a.set_xticks(list(x)); a.set_xticklabels([CLABEL[c] for c in CONFIGS], fontsize=10.5)
            if key == "success_pct":
                a.set_ylim(0, 112)
        fig.tight_layout()
        fig.savefig(str(ABL / "fixed_baseline.png")); fig.savefig(str(ABL / "fixed_baseline.pdf"))
        plt.close(fig)
    except Exception as e:  # noqa: BLE001
        import traceback; traceback.print_exc(); print("figure skipped:", e)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=6)
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    main(a.budget, a.n)
