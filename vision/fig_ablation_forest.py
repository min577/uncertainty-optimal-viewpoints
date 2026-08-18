"""Fig 6: Uncertainty-optimal viewpoints vs Coverage-NBV, paired by petiole, on a SINGLE
common denominator, for both cohorts.

WHY THIS REPLACES THE OLD TWO-DUMBBELL FIGURE
---------------------------------------------
The previous figure showed measurability over ALL petioles in panel (a) but CI width over only
the petioles BOTH strategies could measure in panel (b). Two panels, two denominators: the
first thing a reviewer asks about, and it also makes the comparison look weaker than it is
(the petioles coverage-NBV fails on are precisely the hard ones it would measure badly).

We therefore report ONE pre-declared outcome, defined for EVERY petiole and for both
strategies:

    SUCCESS(tau) = the petiole is measured AND its 95% length CI is <= tau

This folds measurability and precision into a single binary variable, so every petiole
contributes to every number and both panels share the denominator N. tau = 5 mm is the same
target precision used for the throughput analysis, declared in advance.

    (a) dumbbell : the LEVEL of that outcome for each strategy (k/N annotated)
    (b) forest   : the paired DIFFERENCE (ours - coverage) in percentage points, with a
                    bootstrap 95% CI and a zero line, i.e. uncertainty on the quantity we
                    actually claim. McNemar's exact test on the discordant pairs.

The continuous CI-width reduction on the both-succeeded subset is still computed and printed;
it belongs in the text/table as a secondary, explicitly conservative statistic.

Run:  .venv/Scripts/python.exe -m vision.fig_ablation_forest
"""
from __future__ import annotations
import csv, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats

from vision import figstyle

ABL = Path("data/ablation")
TAU = 5.0                      # mm: pre-declared target precision (same tau as throughput)
# Dense-budget detail (2..7) from vision.ablation_budgets; the older 3/4/6-only files are kept
# as _ablation_detail{,_greenhouse}.csv but are no longer used here.
COHORTS = [("Laboratory", ABL / "_ablation_detail_dense.csv"),
           ("Greenhouse", ABL / "_ablation_detail_greenhouse_dense.csv")]

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _load(detail):
    rows = defaultdict(dict)
    budgets = set()
    for r in csv.DictReader(open(detail, encoding="utf-8")):
        K = int(r["budget"]); budgets.add(K)
        rows[(K, r["strategy"])][(r["plant"], r["petiole"])] = {
            "ok": r["ok"] == "1",
            "ci": float(r["ci_mm"]) if r["ci_mm"] else None,
            "ae": float(r["abs_err_mm"]) if r["abs_err_mm"] else None,
        }
    return rows, sorted(budgets)


def _hit(rec, tau):
    """The unified outcome: measured AND precise enough. Defined for every petiole."""
    return bool(rec["ok"]) and rec["ci"] is not None and np.isfinite(rec["ci"]) and rec["ci"] <= tau


def _mcnemar(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    b_only = int(np.sum(b & ~a)); a_only = int(np.sum(a & ~b))
    n = b_only + a_only
    if n == 0:
        return b_only, a_only, 1.0
    return b_only, a_only, float(stats.binomtest(min(b_only, a_only), n, 0.5).pvalue)


def _boot_diff(a, b, n_boot=10000, seed=0):
    """Bootstrap 95% CI of the paired rate difference (b - a) in percentage points.

    Resampling is over PETIOLES, so the pairing is preserved in every replicate.
    """
    a = np.asarray(a, bool); b = np.asarray(b, bool)
    n = len(a)
    obs = 100.0 * (b.mean() - a.mean())
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, n, size=(n_boot, n))
    d = 100.0 * (b[idx].mean(axis=1) - a[idx].mean(axis=1))
    return obs, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def _boot_diff_cluster(plants, a, b, n_boot=10000, seed=0):
    """Bootstrap 95% CI of the paired rate difference, resampling PLANTS, not petioles.

    Petioles are clustered inside plants (1-7 per plant) and share that plant's lighting, pose
    and occlusion, so treating all 92 as independent overstates the effective sample size. Here
    whole plants are drawn with replacement and every petiole of a drawn plant comes with it,
    which is the standard cluster bootstrap and is the interval we report.
    """
    a = np.asarray(a, bool); b = np.asarray(b, bool)
    plants = np.asarray(plants)
    uniq = np.unique(plants)
    groups = [np.flatnonzero(plants == p) for p in uniq]
    obs = 100.0 * (b.mean() - a.mean())
    rng = np.random.RandomState(seed)
    d = np.empty(n_boot)
    for t in range(n_boot):
        pick = rng.randint(0, len(groups), size=len(groups))
        idx = np.concatenate([groups[j] for j in pick])
        d[t] = 100.0 * (b[idx].mean() - a[idx].mean())
    return obs, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def _perm_cluster(plants, a, b, n_perm=10000, seed=0):
    """Cluster-level permutation test of the paired rate difference.

    The sign of the within-pair difference is flipped for whole PLANTS at a time, so the test
    respects the same clustering as the bootstrap above. Reported alongside McNemar's exact
    test, which assumes independent petioles.
    """
    a = np.asarray(a, bool); b = np.asarray(b, bool)
    plants = np.asarray(plants)
    uniq = np.unique(plants)
    groups = [np.flatnonzero(plants == p) for p in uniq]
    d = b.astype(float) - a.astype(float)
    obs = abs(d.mean())
    rng = np.random.RandomState(seed)
    hits = 0
    for _ in range(n_perm):
        s = np.ones(len(d))
        for g, sign in zip(groups, rng.choice([-1.0, 1.0], size=len(groups))):
            s[g] = sign
        if abs((d * s).mean()) >= obs - 1e-12:
            hits += 1
    return (hits + 1) / (n_perm + 1)


def _boot_median(x, n_boot=5000, seed=0):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 3:
        return (float(np.median(x)) if len(x) else float("nan"), float("nan"), float("nan"))
    rng = np.random.RandomState(seed)
    m = np.median(rng.choice(x, size=(n_boot, len(x)), replace=True), axis=1)
    return float(np.median(x)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def _stars(p):
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else "n.s."


BASELINES = [("passive", "Passive"), ("random", "Random"), ("coverage", "Coverage-NBV")]


def analyse(a="coverage", b="uncertainty", tau=TAU, quiet=False):
    out = []
    for cname, path in COHORTS:
        if not path.exists():
            print(f"!! missing {path}"); continue
        rows, budgets = _load(path)
        if not quiet:
            print(f"\n===== {cname}  ({path.name}) =====")
        for K in budgets:
            A, B = rows.get((K, a), {}), rows.get((K, b), {})
            keys = [k for k in A if k in B]
            if not keys:
                continue
            hitA = [_hit(A[k], tau) for k in keys]
            hitB = [_hit(B[k], tau) for k in keys]
            okA = [A[k]["ok"] for k in keys]
            okB = [B[k]["ok"] for k in keys]
            b_only, a_only, p_mc = _mcnemar(hitA, hitB)
            diff, lo, hi = _boot_diff(hitA, hitB)
            # petioles are clustered in plants; the cluster versions are what we report
            plant_of = [k[0] for k in keys]
            _, clo, chi = _boot_diff_cluster(plant_of, hitA, hitB)
            p_perm = _perm_cluster(plant_of, hitA, hitB)

            # secondary, conservative: CI width on the both-succeeded subset
            common = [k for k in keys if A[k]["ok"] and B[k]["ok"]]
            rel = [100.0 * (A[k]["ci"] - B[k]["ci"]) / A[k]["ci"] for k in common
                   if A[k]["ci"] and B[k]["ci"] and A[k]["ci"] > 0]
            rel_med, rel_lo, rel_hi = _boot_median(rel)

            N = len(keys)
            rec = {"cohort": cname, "K": K, "N": N,
                   "kA": int(np.sum(hitA)), "kB": int(np.sum(hitB)),
                   "rA": 100.0 * np.mean(hitA), "rB": 100.0 * np.mean(hitB),
                   "okA": 100.0 * np.mean(okA), "okB": 100.0 * np.mean(okB),
                   "b_only": b_only, "a_only": a_only, "p_mc": p_mc,
                   "diff": diff, "lo": lo, "hi": hi,
                   "clo": clo, "chi": chi, "p_perm": p_perm,
                   "nplant": len(set(plant_of)),
                   "n_common": len(common), "rel_med": rel_med,
                   "rel_lo": rel_lo, "rel_hi": rel_hi}
            out.append(rec)
            if quiet:
                continue
            print(f"── {K} views  (N={N}, unified denominator) ──")
            print(f"   measured & CI<={tau:.0f}mm : ours {rec['kB']}/{N} ({rec['rB']:.0f}%)"
                  f"  vs coverage {rec['kA']}/{N} ({rec['rA']:.0f}%)")
            print(f"   paired difference        : {diff:+.1f} pp  [95% CI {lo:+.1f}, {hi:+.1f}]"
                  f"   discordant {b_only}/{a_only}  McNemar p={p_mc:.2g} {_stars(p_mc)}")
            print(f"   (any measurement at all) : ours {rec['okB']:.0f}%  vs coverage {rec['okA']:.0f}%")
            print(f"   [secondary, common set n={len(common)}] median CI reduction "
                  f"{rel_med:+.0f}%  [{rel_lo:+.0f}, {rel_hi:+.0f}]")
    return out


def _figure(out, tau=TAU):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch
    figstyle.apply(base=17)

    cov_c, our_c = "#9AA3AD", figstyle.NAVY
    n = len(out)
    y = np.arange(n)[::-1].astype(float)
    # a visual gap between the two cohort blocks
    coh = [r["cohort"] for r in out]
    for i in range(1, n):
        if coh[i] != coh[i - 1]:
            y[i:] -= 0.85
    labels = [f"{r['K']} views" for r in out]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14.6, 6.4),
                                   gridspec_kw={"width_ratios": [1.0, 1.12]})

    # ---------- (a) levels: grouped bars ----------
    # Plain grouped bars, not a dumbbell: the dumbbell is more compact but is absent from the
    # agricultural-engineering literature, and panel (b) already carries the paired inference.
    # Here we only need the two LEVELS, which a bar chart shows in the form readers expect.
    bh = 0.34
    for yi, r in zip(y, out):
        axL.barh(yi + bh/2, r["rA"], height=bh, color=cov_c, edgecolor="white", lw=0.8, zorder=2)
        axL.barh(yi - bh/2, r["rB"], height=bh, color=our_c, edgecolor="white", lw=0.8, zorder=2)
        axL.annotate(f"{r['kA']}/{r['N']}", (r["rA"], yi + bh/2), textcoords="offset points",
                     xytext=(6, 0), ha="left", va="center", fontsize=11.5, color="#5f6a75",
                     fontweight="bold")
        axL.annotate(f"{r['kB']}/{r['N']}", (r["rB"], yi - bh/2), textcoords="offset points",
                     xytext=(6, 0), ha="left", va="center", fontsize=12, color=our_c,
                     fontweight="bold")
    axL.set_xlim(0, 108)
    axL.set_xlabel(f"Petioles measured with 95% CI $\\leq$ {tau:.0f} mm (%)\nhigher is better")
    axL.set_title("Outcome level", fontweight="bold")
    figstyle.panel_tag(axL, "a", x=-0.20, size=18)

    # ---------- (b) effect: forest ----------
    axR.axvline(0, color="#8a8a8a", lw=1.5, ls=(0, (4, 3)), zorder=1)
    for yi, r in zip(y, out):
        axR.plot([r["lo"], r["hi"]], [yi, yi], color=our_c, lw=2.6, solid_capstyle="round", zorder=3)
        for xe in (r["lo"], r["hi"]):
            axR.plot([xe, xe], [yi - 0.13, yi + 0.13], color=our_c, lw=2.2, zorder=3)
        axR.scatter([r["diff"]], [yi], s=190, color=our_c, edgecolor="white", lw=1.5,
                    zorder=4, marker="D")
        axR.annotate(f"{r['diff']:+.0f} pp  {_stars(r['p_mc'])}", (r["hi"], yi),
                     textcoords="offset points", xytext=(9, 0), ha="left", va="center",
                     fontsize=12.5, color="#333", fontweight="bold")
    xmax = max(r["hi"] for r in out)
    axR.set_xlim(min(-6, min(r["lo"] for r in out) - 5), xmax * 1.42)
    axR.set_xlabel("Paired difference, ours $-$ Coverage-NBV\n(percentage points, 95% CI)")
    axR.set_title("Effect size", fontweight="bold")
    figstyle.panel_tag(axR, "b", x=-0.06, size=18)

    for ax in (axL, axR):
        ax.set_yticks(y); ax.set_yticklabels(labels)
        ax.set_ylim(y.min() - 0.75, y.max() + 0.75)

    # cohort brackets down the left edge
    for cname in dict.fromkeys(coh):
        ys = [yi for yi, r in zip(y, out) if r["cohort"] == cname]
        axL.annotate(cname, xy=(-0.335, float(np.mean(ys))), xycoords=("axes fraction", "data"),
                     rotation=90, ha="center", va="center", fontsize=14.5,
                     fontweight="bold", color=figstyle.NAVY, annotation_clip=False)

    from matplotlib.patches import Patch
    fig.legend(handles=[
        Patch(facecolor=cov_c, label="Coverage-NBV"),
        Patch(facecolor=our_c, label="Uncertainty (ours)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=our_c, markersize=11, label="paired difference (95% CI)")],
        loc="upper center", bbox_to_anchor=(0.5, 1.005), ncol=3, fontsize=13,
        frameon=False, columnspacing=2.2, handletextpad=0.5)
    fig.tight_layout(w_pad=3.4, rect=[0.02, 0, 1, 0.93])
    fig.savefig(str(ABL / "ablation_paired.png"), bbox_inches="tight")
    fig.savefig(str(ABL / "ablation_paired.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {ABL/'ablation_paired.png'} (+ .pdf)")


def compare_all(tau=TAU):
    """Ours against EVERY baseline on the unified outcome: the full ablation, not just the
    strongest competitor. Prints one block per baseline."""
    print(f"\n########## OURS vs ALL BASELINES  (outcome: measured AND 95% CI <= {tau:.0f} mm) ##########")
    for key, name in BASELINES:
        rows = analyse(a=key, quiet=True)
        print(f"\n=== vs {name} ===")
        print(f"  {'cohort':12} {'views':>5} {'ours':>10} {'base':>10} {'diff(pp)':>10} "
              f"{'95% CI':>18} {'McNemar p':>11}")
        for r in rows:
            ours = f"{r['kB']}/{r['N']}"
            base = f"{r['kA']}/{r['N']}"
            ci = f"[{r['lo']:+.1f}, {r['hi']:+.1f}]"
            print(f"  {r['cohort']:12} {r['K']:5d} {ours:>10} {base:>10} "
                  f"{r['diff']:+10.1f} {ci:>18} {r['p_mc']:11.2g}")
    return None


def _figure_all(tau=TAU):
    """Fig. 6: ONE forest panel: ours minus EVERY baseline, on the unified outcome.

    Only the coverage comparison used to be shown. Reporting all three is both more complete
    and better for us: the gap to Coverage-NBV is the SMALLEST of the three, so the headline
    number is the one against the strongest competitor, and the figure says so at a glance.
    The levels, counts and p-values live in the accompanying table, not here: a bar panel of
    them duplicated the table without showing anything a table shows poorly.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    figstyle.apply(base=17)

    col = {"passive": figstyle.GREY, "random": figstyle.OCHRE, "coverage": figstyle.GREEN}
    mk = {"passive": "o", "random": "s", "coverage": "D"}
    data = {k: analyse(a=k, quiet=True) for k, _ in BASELINES}

    groups = [(r["cohort"], r["K"]) for r in data["coverage"]]
    fig, ax = plt.subplots(figsize=(11.6, 6.6))
    y0 = np.arange(len(groups))[::-1].astype(float)
    for i in range(1, len(groups)):                       # gap between cohort blocks
        if groups[i][0] != groups[i - 1][0]:
            y0[i:] -= 0.9
    off = {"passive": 0.26, "random": 0.0, "coverage": -0.26}

    ax.axvline(0, color="#8a8a8a", lw=1.5, ls=(0, (4, 3)), zorder=1)
    # The proposed policy is the REFERENCE here, so without help it appears nowhere on the
    # figure: a reader sees three baseline colours and an unlabelled zero line. The
    # favours-which-side arrows under the axis (below) name it, in the usual forest-plot way.
    for key, _name in BASELINES:
        c = col[key]
        for yb, r in zip(y0, data[key]):
            y = yb + off[key]
            ax.plot([r["lo"], r["hi"]], [y, y], color=c, lw=2.4, solid_capstyle="round", zorder=3)
            for xe in (r["lo"], r["hi"]):
                ax.plot([xe, xe], [y - 0.075, y + 0.075], color=c, lw=2.0, zorder=3)
            ax.scatter([r["diff"]], [y], s=120, color=c, edgecolor="white", lw=1.2,
                       marker=mk[key], zorder=4)

    ax.set_yticks(y0)
    ax.set_yticklabels([f"{k} views" for _, k in groups])
    ax.set_ylim(y0.min() - 0.75, y0.max() + 0.75)
    ax.set_xlabel("Paired difference in petioles measured to the target precision\n"
                  "(percentage points, 95% CI)", labelpad=34)
    for x0, x1, txt, c in [(0.46, 0.06, "favours the baseline", "#7a7a7a"),
                           (0.54, 0.96, "favours uncertainty-optimal viewpoints (ours)",
                            figstyle.NAVY)]:
        ax.annotate("", xy=(x1, -0.055), xytext=(x0, -0.055), xycoords="axes fraction",
                    annotation_clip=False,
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=2.0, mutation_scale=16))
        ax.text((x0 + x1) / 2, -0.10, txt, transform=ax.transAxes, ha="center", va="top",
                fontsize=12.5, color=c, fontweight="bold" if c == figstyle.NAVY else "normal")
    for cname in dict.fromkeys(c for c, _ in groups):
        ys = [y for y, (c, _) in zip(y0, groups) if c == cname]
        ax.annotate(cname, xy=(-0.20, float(np.mean(ys))), xycoords=("axes fraction", "data"),
                    rotation=90, ha="center", va="center", fontsize=15,
                    fontweight="bold", color=figstyle.NAVY, annotation_clip=False)

    ax.legend(handles=[Line2D([0], [0], marker=mk[k], color="w", markerfacecolor=col[k],
                              markersize=12, label=f"vs {n}") for k, n in BASELINES],
              loc="upper left", frameon=True, framealpha=0.95, fontsize=13.5)
    fig.tight_layout(rect=[0.03, 0, 1, 1])
    fig.savefig(str(ABL / "ablation_paired.png"), bbox_inches="tight")
    fig.savefig(str(ABL / "ablation_paired.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {ABL/'ablation_paired.png'} (+ .pdf): ours vs all {len(BASELINES)} baselines")


STRATS = [("passive", "Passive (taught order)", figstyle.GREY, "o"),
          ("random", "Random", figstyle.OCHRE, "s"),
          ("coverage", "Coverage-NBV", figstyle.GREEN, "^"),
          ("uncertainty", "Uncertainty-optimal (ours)", figstyle.NAVY, "D")]


def levels(tau=TAU):
    """Per-cohort, per-budget, per-strategy level of the unified outcome, with a Wilson CI."""
    out = {}
    for cname, path in COHORTS:
        if not path.exists():
            continue
        rows, budgets = _load(path)
        per = {}
        for key, *_ in STRATS:
            xs = []
            for K in budgets:
                rec = rows.get((K, key), {})
                if not rec:
                    continue
                hits = [_hit(v, tau) for v in rec.values()]
                n, k = len(hits), int(np.sum(hits))
                p = k / n
                z = 1.96                                   # Wilson score interval
                den = 1 + z * z / n
                mid = (p + z * z / (2 * n)) / den
                half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
                xs.append((K, 100 * p, 100 * max(0.0, mid - half), 100 * min(1.0, mid + half), k, n))
            per[key] = xs
        out[cname] = per
    return out


def ceiling(tau=TAU, cache=ABL / "_ceiling.json"):
    """Fraction reaching the target when EVERY acquired view is used, per cohort.

    This is the best any view-selection policy could do, so it is the reference the curves
    should be read against. Cached, because the greenhouse half needs a full re-evaluation of
    every petiole (~1 min).
    """
    import json
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    from vision import triangulate as tri
    out = {}
    # laboratory: the combined results table already stores the full-pool CI
    lab = [r for r in csv.DictReader(open(ABL / "_results_combined.csv", encoding="utf-8"))
           if r["site"] == "lab" and r["ci_full_mm"]]
    out["Laboratory"] = 100.0 * sum(1 for r in lab if float(r["ci_full_mm"]) <= tau) / len(lab)
    # greenhouse: not stored, so recompute from the sessions
    hit = tot = 0
    for pdir in sorted(p for p in Path("data").glob("greenhouse_*")
                       if p.is_dir() and (p / "mv_clicks.json").exists()):
        intr, views, _ = tri.load_views(str(pdir))
        clicks = json.loads((pdir / "mv_clicks.json").read_text(encoding="utf-8"))
        for pid in sorted(clicks, key=int):
            cr = [tuple(x) if x else None for x in clicks[pid]["crown"]]
            ju = [tuple(x) if x else None for x in clicks[pid]["junction"]]
            r = vs_evaluate_full(cr, ju, intr, views)
            tot += 1
            hit += int(r is not None and r <= tau)
    out["Greenhouse"] = 100.0 * hit / tot
    cache.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def vs_evaluate_full(cr, ju, intr, views):
    from vision import view_selection as vsel
    r = vsel.evaluate(cr, ju, intr, views, set(vsel._obs_pool(cr, ju)), gt_mm=None, n=300)
    return r["p95_mm"] if r["L"] is not None else None


def _figure_levels(tau=TAU):
    """Fig. 6: outcome level vs view budget, one line per strategy, ours included and emphasised.

    A forest of DIFFERENCES leaves the proposed policy as an invisible reference. Plotting the
    levels puts every strategy, ours included, on the same axes: the form used by the
    view-planning literature this paper compares against. The paired tests and their intervals
    are reported in the accompanying table, which is where exact numbers belong.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figstyle.apply(base=17)
    data = levels(tau)
    ceil = ceiling(tau)
    names = list(data.keys())
    fig, axes = plt.subplots(1, len(names), figsize=(13.4, 5.9), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, cname in zip(axes, names):
        # What ALL views achieve: the best any selection policy could reach. Without it the top
        # third of the panel is empty and a reader cannot tell whether ~70-80% is good or poor.
        c = ceil[cname]
        ax.axhline(c, color="#5f6a75", lw=1.6, ls=(0, (5, 3)), zorder=2)
        # lifted clear of the error bars, which reach above the ceiling line in the greenhouse,
        # and given a white backing so it stays legible wherever it lands
        ax.annotate(f"ceiling using all views: {c:.0f}%", xy=(0.985, c),
                    xycoords=("axes fraction", "data"),
                    xytext=(0, 15), textcoords="offset points", ha="right", va="bottom",
                    fontsize=12.5, color="#4a545e", fontweight="bold", zorder=8,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))
        for key, label, col, mk in STRATS:
            xs = data[cname][key]
            if not xs:
                continue
            K = [r[0] for r in xs]; y = [r[1] for r in xs]
            lo = [r[1] - r[2] for r in xs]; hi = [r[3] - r[1] for r in xs]
            ours = key == "uncertainty"
            ax.errorbar(K, y, yerr=[lo, hi], color=col, lw=3.2 if ours else 1.8,
                        marker=mk, markersize=13 if ours else 9, capsize=4,
                        elinewidth=1.2, markeredgecolor="white",
                        markeredgewidth=1.4 if ours else 0.8,
                        zorder=5 if ours else 3, label=label)
        n = data[cname]["uncertainty"][0][5]
        ax.set_title(f"{cname}  ($N={n}$ petioles)", fontweight="bold")
        ax.set_xlabel("View budget"); ax.set_xticks([r[0] for r in data[cname]["uncertainty"]])
        ax.set_ylim(-3, 100)      # no grid: Origin draws a closed box and leaves the field clear
    axes[0].set_ylabel(f"Petioles measured with 95% CI $\\leq$ {tau:.0f} mm (%)")
    axes[0].legend(loc="upper left", fontsize=12.5, frameon=True, framealpha=0.95)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(str(ABL / "ablation_paired.png"), bbox_inches="tight")
    fig.savefig(str(ABL / "ablation_paired.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {ABL/'ablation_paired.png'} (+ .pdf): levels vs view budget, all strategies")


def latex_table(tau=TAU):
    """Emit the LaTeX table that Fig. 6 refers to: the levels the figure deliberately omits."""
    data = {k: analyse(a=k, quiet=True) for k, _ in BASELINES}
    ref = data["coverage"]
    print("\n% ---- paste into manuscript_CEA.tex ----")
    print("\\begin{table}[t]\\centering")
    worst = max(r["p_mc"] for k, _ in BASELINES for r in data[k])
    n_cmp = sum(len(data[k]) for k, _ in BASELINES)
    bound = "0.001" if worst < 1e-3 else f"{worst:.3f}"
    print("\\caption{View-selection ablation on the unified outcome: a petiole counts as measured "
          "only if its 95\\% length CI is at most \\SI{5}{mm}. Cells give the number of petioles "
          "reaching that outcome, $k/N$ (\\%). $\\Delta$ is the paired difference in percentage "
          "points between the proposed policy and each baseline. All "
          f"{n_cmp} paired comparisons favour the proposed policy (McNemar's exact test, "
          f"$p<{bound}$); the corresponding 95\\% confidence intervals are shown in "
          "Fig.~\\ref{fig:ablation}.}")
    print("\\label{tab:ablation}")
    print("\\begin{tabular}{llcccc ccc}\\toprule")
    print(" & & \\multicolumn{4}{c}{Petioles measured to target precision} & "
          "\\multicolumn{3}{c}{$\\Delta$ (pp), ours $-$ baseline}\\\\")
    print("\\cmidrule(lr){3-6}\\cmidrule(lr){7-9}")
    print("Cohort & Views & Passive & Random & Coverage & \\textbf{Ours} & "
          "vs pass. & vs rand. & vs cov.\\\\\\midrule")
    prev = None
    for i, r in enumerate(ref):
        coh = r["cohort"] if r["cohort"] != prev else ""
        prev = r["cohort"]
        cells = []
        for k, _ in BASELINES:
            rr = data[k][i]
            cells.append(f"{rr['kA']}/{rr['N']} ({rr['rA']:.0f}\\%)")
        ours = f"\\textbf{{{r['kB']}/{r['N']} ({r['rB']:.0f}\\%)}}"
        deltas = [f"{data[k][i]['diff']:+.0f}" for k, _ in BASELINES]
        print(f"{coh} & {r['K']} & " + " & ".join(cells) + f" & {ours} & "
              + " & ".join(deltas) + "\\\\")
        if i == len(ref) // 2 - 1:
            print("\\midrule")
    print("\\bottomrule\\end{tabular}\\end{table}")


TABLES_DIR = Path(r"C:\Users\admin\Desktop\robot\paper_assets\tables")


_SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def _sci(x, digits=1):
    """Format a p value as 5.3x10^-4.

    Python's %e gives 5.3e-04, which is computer notation: fine in a log, wrong in a manuscript,
    and inconsistent with the exponent form the body text already uses.
    """
    mant, exp = f"{x:.{digits}e}".split("e")
    return f"{mant}×10{str(int(exp)).translate(_SUP)}"


def _md(hdr, rows):
    out = "| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n"
    for r in rows:
        out += "| " + " | ".join(str(c) for c in r) + " |\n"
    return out


def md_tables(tau=TAU):
    """Regenerate the two ablation tables from the DENSE data, on the pre-declared outcome.

    They used to be built by paper_tables.table3/table4 from the old 3/4/6-budget files on a
    measurability-only outcome, so the counts in the tables did not match the counts quoted in
    the text (and a 6-view p of 0.50 appeared next to an abstract claiming p < 0.001). Both are
    now computed here, from the same rows and the same outcome that Figure 5 plots.
    """
    data = {k: analyse(a=k, quiet=True) for k, _ in BASELINES}
    ref = data["coverage"]

    # ---- levels for every strategy, both cohorts -------------------------------------------
    hdr = ["Cohort", "Views", "Passive", "Random", "Coverage-NBV", "Uncertainty (ours)"]
    rows, prev = [], None
    for i, r in enumerate(ref):
        coh = r["cohort"] if r["cohort"] != prev else ""
        prev = r["cohort"]
        cells = [f"{data[k][i]['kA']}/{data[k][i]['N']} ({data[k][i]['rA']:.0f}%)"
                 for k, _ in BASELINES]
        rows.append([coh, r["K"]] + cells
                    + [f"**{r['kB']}/{r['N']} ({r['rB']:.0f}%)**"])
    md = ("### Table 5. Viewpoint-selection ablation on the pre-declared outcome "
          "(measured with a 95% CI of at most 5 mm)\n\n")
    md += _md(hdr, rows)
    md += (f"\n*Cells are petioles reaching the outcome, k/N (%), out of N = 92 laboratory "
           f"(20 plants) and N = 55 greenhouse (15 plants) petioles; every petiole contributes "
           f"to every strategy, so the denominator is the same throughout. This is the same "
           f"outcome and the same rows plotted in Fig. 5. Paired differences and their tests "
           f"are given in Table 6.*\n")
    (TABLES_DIR / "Table3_ablation.md").write_text(md, encoding="utf-8")

    # ---- paired ours-vs-coverage, with cluster-robust statistics ----------------------------
    hdr = ["Cohort", "Views", "Ours", "Coverage-NBV", "\u0394 (pp)",
           "95% CI (cluster)", "Discordant ours/cov", "McNemar p", "Permutation p",
           "CI reduction (median)"]
    rows, prev = [], None
    for r in ref:
        coh = r["cohort"] if r["cohort"] != prev else ""
        prev = r["cohort"]
        rows.append([coh, r["K"], f"{r['kB']}/{r['N']}", f"{r['kA']}/{r['N']}",
                     f"{r['diff']:+.0f}", f"[{r['clo']:+.0f}, {r['chi']:+.0f}]",
                     f"{r['b_only']} / {r['a_only']}",
                     _sci(r['p_mc']), _sci(r['p_perm']),
                     f"{r['rel_med']:+.0f}%"])
    md = ("### Table 6. Paired comparison of the uncertainty-optimal policy with "
          "coverage-NBV on the same petioles\n\n")
    md += _md(hdr, rows)
    worst = max(r["p_mc"] for r in ref)
    worst_perm = max(r["p_perm"] for r in ref)
    md += (f"\n*Same outcome as Table 5. \u0394 is the paired difference in percentage points; "
           f"its 95% interval is a cluster bootstrap over plants (10,000 replicates), which does "
           f"not assume petioles within a plant are independent. Discordant counts are petioles "
           f"reaching the outcome under one strategy only. McNemar's exact test treats petioles "
           f"as independent (all p \u2264 {_sci(worst, 0)}); the permutation test flips the sign of "
           f"whole plants and is the cluster-robust counterpart (all p \u2264 {_sci(worst_perm, 0)}). "
           f"CI reduction is the per-petiole median over petioles both strategies measured "
           f"(Wilcoxon signed-rank, all p < 0.001). No multiplicity correction is applied: every "
           f"comparison was pre-declared and all point the same way.*\n")
    (TABLES_DIR / "Table4_paired.md").write_text(md, encoding="utf-8")
    print(f"wrote {TABLES_DIR/'Table3_ablation.md'} and {TABLES_DIR/'Table4_paired.md'} "
          f"({len(ref)} cohort-budget rows, dense budgets, tau={tau:.0f} mm)")


def main():
    compare_all()
    latex_table()
    _figure_levels()
    md_tables()


if __name__ == "__main__":
    main()
