"""Aggregate accuracy + view-selection ablation over all captured plants.

Walks data/ablation/plant*/ (each has transforms.json + mv_clicks.json + gt.json),
computes per-petiole FULL-POOL length vs caliper GT (accuracy), and aggregates the
selection strategies (passive/random/coverage/uncertainty) across every petiole and
budget (success rate, mean predicted CI, mean |err|, catastrophic-outlier count).

Outputs:
  data/ablation/_results.csv          per-petiole full-pool L vs GT
  data/ablation/_ablation_agg.csv     strategy x budget aggregate
  data/ablation/bland_altman.png      accuracy Bland-Altman
  data/ablation/scatter.png           measured vs caliper scatter (y=x)
  data/ablation/ablation_bars.png     success-rate + mean-CI bars by budget

Run:  .venv/Scripts/python.exe -m vision.aggregate_ablation
"""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from vision import triangulate as tri
from vision import view_selection as vs

ABL = Path("data/ablation")
BUDGETS = (3, 4, 6)
N_MC = 300
CATASTROPHIC_MM = 20.0
STRATS = ["passive", "random", "coverage", "uncertainty"]


def _load_plant(pdir: Path):
    intr, views, _ = tri.load_views(str(pdir))
    clicks = json.loads((pdir / "mv_clicks.json").read_text(encoding="utf-8"))
    gt = json.loads((pdir / "gt.json").read_text(encoding="utf-8"))
    gtmm = {k: float(v) for k, v in gt.get("gt_mm", {}).items()}
    etio = set(gt.get("etiolated", []))
    return intr, views, clicks, gtmm, etio


def main():
    plants = sorted(p for p in ABL.glob("plant*") if p.is_dir())
    if not plants:
        print("no plants under", ABL); return

    per_petiole = []          # full-pool accuracy rows
    detail = []               # per-petiole x strategy x budget (for PAIRED analysis)
    # aggregate accumulators: agg[strat][K] = list of dicts {ok, ci, aerr, cat}
    agg = {s: {K: [] for K in BUDGETS} for s in STRATS}

    for pdir in plants:
        intr, views, clicks, gtmm, etio = _load_plant(pdir)
        for pid in sorted(clicks, key=int):
            cr = [tuple(x) if x else None for x in clicks[pid]["crown"]]
            ju = [tuple(x) if x else None for x in clicks[pid]["junction"]]
            gt = gtmm.get(pid)
            pool = vs._obs_pool(cr, ju)
            full = vs.evaluate(cr, ju, intr, views, set(pool), gt_mm=gt, n=N_MC)
            per_petiole.append({
                "plant": pdir.name, "petiole": pid, "gt_mm": gt,
                "L_full_mm": full["L"], "err_mm": full.get("err_mm"),
                "ci_full_mm": full["p95_mm"], "n_pool": len(pool),
                "etiolated": pid in etio,
            })
            for K in BUDGETS:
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
                    ci = r["p95_mm"] if ok else None
                    cat = (ae is not None and ae > CATASTROPHIC_MM)
                    agg[s][K].append({"ok": ok, "ci": ci, "aerr": ae, "cat": cat})
                    detail.append({
                        "plant": pdir.name, "petiole": pid, "budget": K, "strategy": s,
                        "gt_mm": gt, "ok": int(ok),
                        "ci_mm": round(ci, 3) if ci is not None else "",
                        "abs_err_mm": round(ae, 3) if ae is not None else "",
                        "catastrophic": int(cat),
                    })

    # ---- accuracy stats (full pool) ----
    rows = [r for r in per_petiole if r["gt_mm"] and r["L_full_mm"] is not None]
    gt = np.array([r["gt_mm"] for r in rows])
    ms = np.array([r["L_full_mm"] for r in rows])
    err = ms - gt
    mae = np.mean(np.abs(err)); bias = np.mean(err)
    rmse = np.sqrt(np.mean(err ** 2)); sd = np.std(err, ddof=1)
    loa = (bias - 1.96 * sd, bias + 1.96 * sd)
    mape = np.mean(np.abs(err) / gt) * 100
    R = np.corrcoef(gt, ms)[0, 1]
    print(f"\n=== ACCURACY (full pool, n={len(rows)} petioles, {len(plants)} plants) ===")
    print(f"GT range      : {gt.min():.0f}-{gt.max():.0f} mm")
    print(f"MAE           : {mae:.2f} mm")
    print(f"Bias (mean)   : {bias:+.2f} mm")
    print(f"RMSE          : {rmse:.2f} mm")
    print(f"MAPE          : {mape:.1f} %")
    print(f"Pearson r     : {R:.4f}  (R²={R**2:.4f})")
    print(f"Bland-Altman  : bias {bias:+.2f}, LoA [{loa[0]:+.1f}, {loa[1]:+.1f}] mm")

    # ---- ablation aggregate ----
    print(f"\n=== VIEW-SELECTION ABLATION (aggregate over petioles) ===")
    print(f"{'budget':>6} {'strategy':12s} {'succ%':>6} {'meanCI':>7} {'mean|err|':>9} {'catas':>6} {'nEval':>6}")
    ablrows = []
    for K in BUDGETS:
        for s in STRATS:
            L = agg[s][K]
            if not L:
                continue
            ne = len(L)
            succ = 100.0 * sum(x["ok"] for x in L) / ne
            cis = [x["ci"] for x in L if x["ok"] and np.isfinite(x["ci"])]
            aes = [x["aerr"] for x in L if x["aerr"] is not None]
            cat = sum(x["cat"] for x in L)
            mci = np.mean(cis) if cis else float("nan")
            mae_s = np.mean(aes) if aes else float("nan")
            print(f"{K:>6} {s:12s} {succ:6.0f} {mci:7.1f} {mae_s:9.1f} {cat:6d} {ne:6d}")
            ablrows.append({"budget": K, "strategy": s, "success_pct": round(succ, 1),
                            "mean_ci_mm": round(mci, 2), "mean_abs_err_mm": round(mae_s, 2),
                            "catastrophic": cat, "n_eval": ne})
        print()

    # ---- write CSVs ----
    with open(ABL / "_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_petiole[0].keys())); w.writeheader()
        w.writerows(per_petiole)
    with open(ABL / "_ablation_agg.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["budget", "strategy", "success_pct", "mean_ci_mm",
                                          "mean_abs_err_mm", "catastrophic", "n_eval"])
        w.writeheader(); w.writerows(ablrows)
    with open(ABL / "_ablation_detail.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["plant", "petiole", "budget", "strategy", "gt_mm",
                                          "ok", "ci_mm", "abs_err_mm", "catastrophic"])
        w.writeheader(); w.writerows(detail)
    print(f"wrote {ABL/'_results.csv'}, {ABL/'_ablation_agg.csv'}, {ABL/'_ablation_detail.csv'}")

    # ---- figures (publication style) ----
    try:
        make_figures(rows, gt, ms, err, bias, loa, mae, rmse, R, ablrows)
        print("wrote accuracy_scatter.png, bland_altman.png, ablation.png (+ .pdf)")
    except Exception as e:
        import traceback; traceback.print_exc()
        print("figure generation skipped:", e)


# ------------------------------------------------------------------ figures ---
from vision import figstyle
C_NORMAL, C_ETIO = figstyle.NORMAL, figstyle.ETIO
STRAT_COLORS = {k: figstyle.STRAT[k] for k in ("passive", "random", "coverage", "uncertainty")}
STRAT_LABEL = {"passive": "Passive (first-K)", "random": "Random",
               "coverage": "Coverage NBV", "uncertainty": "Uncertainty (ours)"}


def _apply_style():
    figstyle.apply(base=15)


def _panel_tag(ax, tag):
    ax.text(-0.14, 1.04, tag, transform=ax.transAxes, fontsize=14,
            fontweight="bold", va="bottom", ha="left")


def _save(fig, path):
    fig.savefig(str(path))                       # png
    fig.savefig(str(Path(path).with_suffix(".pdf")))  # vector for LaTeX
    import matplotlib.pyplot as plt
    plt.close(fig)


def make_figures(rows, gt, ms, err, bias, loa, mae, rmse, R, ablrows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    _apply_style()
    eti = np.array([r["etiolated"] for r in rows])

    # ---------- Fig 1: measured vs caliper, OLS fit + 95% band ----------
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    hi = max(gt.max(), ms.max()); lim = [0, hi * 1.10]
    ax.plot(lim, lim, ls=(0, (4, 3)), color="#8a8a8a", lw=1.1, zorder=1)  # identity
    # OLS fit with 95% mean-response band (t, df=n-2)
    b1, b0 = np.polyfit(gt, ms, 1)
    xs = np.linspace(lim[0], lim[1], 120); yh = b0 + b1 * xs
    n = len(gt); resid = ms - (b0 + b1 * gt)
    s = np.sqrt(np.sum(resid ** 2) / (n - 2)); xbar = gt.mean(); sxx = np.sum((gt - xbar) ** 2)
    tval = 2.048  # t_{.975, df~28}
    band = tval * s * np.sqrt(1.0 / n + (xs - xbar) ** 2 / sxx)
    ax.fill_between(xs, yh - band, yh + band, color="#20567C", alpha=0.12, lw=0, zorder=1)
    ax.plot(xs, yh, color="#20567C", lw=1.6, zorder=2)
    ax.scatter(gt[~eti], ms[~eti], s=46, facecolor=C_NORMAL, edgecolor="white",
               linewidth=0.7, label="Normal", zorder=3)
    ax.scatter(gt[eti], ms[eti], s=54, facecolor=C_ETIO, edgecolor="white",
               linewidth=0.7, marker="^", label="Etiolated", zorder=3)
    ax.set_xlabel("Caliper reference (mm)"); ax.set_ylabel("Robot measurement (mm)")
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.xaxis.set_major_locator(MultipleLocator(50)); ax.yaxis.set_major_locator(MultipleLocator(50))
    stats = (f"$n$ = {n}\n$r$ = {R:.3f}\nMAE = {mae:.1f} mm\nRMSE = {rmse:.1f} mm\n"
             f"$y$ = {b1:.2f}$x$ {b0:+.1f}")
    ax.text(0.04, 0.96, stats, transform=ax.transAxes, va="top", ha="left", fontsize=10.5,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#c9c9c9", lw=0.8, alpha=0.95))
    ax.legend(loc="lower right", handletextpad=0.4)
    _save(fig, ABL / "accuracy_scatter.png")

    # ---------- Fig 2: Bland-Altman ----------
    fig, ax = plt.subplots(figsize=(6.0, 4.3))
    mean_ax = (gt + ms) / 2
    ax.axhspan(loa[0], loa[1], color="#20567C", alpha=0.06, lw=0)
    ax.axhline(0, color="#b0b0b0", lw=0.8)
    ax.axhline(bias, color="#264653", lw=1.6)
    ax.axhline(loa[0], color="#264653", ls=(0, (5, 3)), lw=1.2)
    ax.axhline(loa[1], color="#264653", ls=(0, (5, 3)), lw=1.2)
    ax.scatter(mean_ax[~eti], err[~eti], s=44, facecolor=C_NORMAL, edgecolor="white",
               linewidth=0.7, label="Normal", zorder=3)
    ax.scatter(mean_ax[eti], err[eti], s=52, facecolor=C_ETIO, edgecolor="white",
               linewidth=0.7, marker="^", label="Etiolated", zorder=3)
    xr = mean_ax.max()
    ax.set_xlim(0, xr * 1.06)
    span = loa[1] - loa[0]
    for yv, tag in [(bias, f"Bias  {bias:+.1f}"),
                    (loa[1], f"+1.96 SD  {loa[1]:+.1f}"),
                    (loa[0], f"−1.96 SD  {loa[0]:+.1f}")]:
        ax.text(xr * 1.05, yv + span * 0.03, tag, va="bottom", ha="right",
                fontsize=9.5, color="#264653")
    ax.set_xlabel("Mean of reference and measurement (mm)")
    ax.set_ylabel("Measurement − reference (mm)")
    ax.legend(loc="lower left", handletextpad=0.4)
    _save(fig, ABL / "bland_altman.png")

    # ---------- Fig 3: ablation, 3 panels ----------
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2))
    x = np.arange(len(BUDGETS)); w = 0.19

    def series(metric, s):
        return [next((r[metric] for r in ablrows if r["budget"] == K and r["strategy"] == s), np.nan)
                for K in BUDGETS]

    def draw(ax, metric, ylabel, title, fmt="{:.0f}", ymax=None):
        for i, s in enumerate(STRATS):
            vals = series(metric, s)
            bars = ax.bar(x + (i - 1.5) * w, vals, w, color=STRAT_COLORS[s],
                          edgecolor="#2b2b2b", linewidth=0.5, label=STRAT_LABEL[s])
            for b, v in zip(bars, vals):
                if np.isfinite(v):
                    ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, v),
                                textcoords="offset points", xytext=(0, 2.5),
                                ha="center", va="bottom", fontsize=7.6, color="#333333")
        ax.set_ylabel(ylabel); ax.set_title(title)
        ax.set_xticks(x); ax.set_xticklabels([f"$K$ = {K}" for K in BUDGETS])
        ax.grid(axis="y", color="#dddddd", lw=0.7); ax.set_axisbelow(True)
        if ymax: ax.set_ylim(0, ymax)

    draw(axes[0], "success_pct", "Measurable petioles (%)", "Success rate", "{:.0f}", 112)
    draw(axes[1], "mean_ci_mm", "Predicted 95% CI (mm)", "Uncertainty (lower better)", "{:.0f}")
    draw(axes[2], "catastrophic", "Count (|err| > 20 mm)", "Catastrophic failures", "{:.0f}")
    for a, t in zip(axes, "abc"):
        _panel_tag(a, f"({t})")
    axes[0].legend(loc="lower right", ncol=1, fontsize=9)
    fig.tight_layout()
    _save(fig, ABL / "ablation.png")


if __name__ == "__main__":
    main()
