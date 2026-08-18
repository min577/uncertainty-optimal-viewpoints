"""Assemble Paper-1 TABLES (markdown + CSV) from the already-computed result files, and
lay out the FIGURE set (main + supplementary) into robot/paper_assets/ for writing.

Reads data/ablation/*.json/*.csv (written by aggregate_ablation / paired_ablation /
fixed_baseline / depth_compare / method_analysis / ci_calibration / online_demo) + the
per-plant gt.json, and writes:
  paper_assets/tables/Table1_dataset.(md|csv) ... Table5_etiolation
  paper_assets/tables/TableS*_*.md                (supplementary)
  paper_assets/figures/Fig1..Fig5_*.(png|pdf)     (main, renamed)
  paper_assets/figures/S*_*.(png|pdf)             (supplementary)
  paper_assets/FIGURES_TABLES.md                  (manifest + draft captions)

Run:  .venv/Scripts/python.exe -m vision.paper_tables
"""
from __future__ import annotations
import csv, json, shutil, sys
from pathlib import Path
import numpy as np
from scipy import stats

ABL = Path("data/ablation")
DATA_DIR = Path("data")
OUT = Path(r"C:/Users/admin/Desktop/robot/paper_assets")
USER_FIGS = Path(r"C:/Users/admin/Desktop/robot/CEA_figures")   # author's own main-figure exports
TAB = OUT / "tables"; FIGS = OUT / "figures"

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _w(name, md, rows=None, header=None):
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / f"{name}.md").write_text(md, encoding="utf-8")
    if rows is not None:
        with open(TAB / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if header:
                w.writerow(header)
            w.writerows(rows)
    print("wrote", name)


def _mdtable(header, rows):
    out = "| " + " | ".join(header) + " |\n"
    out += "|" + "|".join(["---"] * len(header)) + "|\n"
    for r in rows:
        out += "| " + " | ".join(str(x) for x in r) + " |\n"
    return out


# ─────────────────────────── Table 1: dataset ───────────────────────────
def table1():
    rows = []
    tot_p = tot_e = 0; gts = []
    for gtf in sorted(ABL.glob("plant*/gt.json")):
        g = json.loads(gtf.read_text(encoding="utf-8"))
        gm = {k: float(v) for k, v in g.get("gt_mm", {}).items()}
        if not gm:
            continue
        eti = set(g.get("etiolated", [])) if "etiolated" in g else None
        vals = list(gm.values()); gts += vals
        n = len(gm); ne = len(eti) if eti is not None else 0
        tot_p += n; tot_e += ne
        rows.append([g["plant"], n, f"{min(vals):.0f}–{max(vals):.0f}",
                     (", " if eti is None else ne), "Y" if g.get("has_depth") else ", "])
    rows.append(["**Total**", f"**{tot_p}**", f"**{min(gts):.0f}–{max(gts):.0f}**", f"**{tot_e}**", ""])
    hdr = ["Plant", "Petioles (n)", "Petiole length GT (mm)", "Etiolated (n)", "Depth"]
    md = "### Table S8. Plant material and caliper ground truth: laboratory cohort (20 plants, 92 petioles)\n\n"
    md += _mdtable(hdr, rows)
    md += ("\n*Etiolated = visually scored as bolted/etiolated; “, ” = plant not scored for "
           "etiolation (excluded from the etiolation analysis). Depth = RGB-D depth also captured.*\n")
    _w("Table1_dataset", md, rows, hdr)


def table1_greenhouse():
    """Independent greenhouse cohort summary (per plant), from greenhouse_results.csv."""
    from collections import defaultdict, OrderedDict
    src = DATA_DIR / "greenhouse_results.csv"
    if not src.exists():
        return
    by = OrderedDict()
    order = ["p1"] + [f"p{i}" for i in range(2, 16)]
    for r in csv.DictReader(open(src, encoding="utf-8")):
        by.setdefault(r["plant"], []).append(r)
    rows = []; tot_p = tot_e = 0; gts = []
    for p in order:
        rs = by.get(p)
        if not rs:
            continue
        vals = [float(x["gt_mm"]) for x in rs]; gts += vals
        ne = sum(1 for x in rs if x["label"] == "etiolated")
        stg = {"seedling": "seedling", "vegetative": "vegetative",
               "early-flowering": "early-flowering"}.get(rs[0]["stage"], rs[0]["stage"])
        tot_p += len(rs); tot_e += ne
        rows.append([p, len(rs), f"{min(vals):.0f}–{max(vals):.0f}", ne, stg])
    rows.append(["**Total**", f"**{tot_p}**", f"**{min(gts):.0f}–{max(gts):.0f}**", f"**{tot_e}**", ""])
    hdr = ["Plant", "Petioles (n)", "Petiole length GT (mm)", "Etiolated (n)", "Stage"]
    md = "### Table S9. Independent greenhouse cohort (15 transplants, 55 petioles)\n\n"
    md += _mdtable(hdr, rows)
    md += ("\n*In-situ validation cohort, acquired on a different FR5 arm. Stage = seedling / "
           "vegetative (pre-flowering) / early-flowering.*\n")
    _w("Table1b_greenhouse", md, rows, hdr)


# ─────────────────────────── Table 2: accuracy ───────────────────────────
def table2():
    """Accuracy per cohort (lab / greenhouse) + pooled, from the combined results table."""
    src = ABL / "_results_combined.csv"
    if not src.exists():
        src = ABL / "_results.csv"
    rows = [r for r in csv.DictReader(open(src, encoding="utf-8")) if r["gt_mm"] and r["L_full_mm"]]

    def stats(sub):
        gt = np.array([float(r["gt_mm"]) for r in sub]); ms = np.array([float(r["L_full_mm"]) for r in sub])
        err = ms - gt; sd = np.std(err, ddof=1); R = np.corrcoef(gt, ms)[0, 1]
        loa = (err.mean() - 1.96 * sd, err.mean() + 1.96 * sd)
        n_plants = len({r["plant"] for r in sub})
        return {"nplant": n_plants, "n": len(sub), "range": f"{gt.min():.0f}–{gt.max():.0f}",
                "mae": np.mean(np.abs(err)), "rmse": np.sqrt(np.mean(err**2)), "bias": err.mean(),
                "mape": np.mean(np.abs(err) / gt) * 100, "r": R, "loa": loa}

    lab = stats([r for r in rows if r.get("site", "lab") == "lab"])
    gh = [r for r in rows if r.get("site") == "greenhouse"]
    has_gh = len(gh) > 0
    S = {"Laboratory": lab}
    if has_gh:
        S["Greenhouse"] = stats(gh); S["Pooled"] = stats(rows)
    cols = list(S)
    hdr = ["Metric"] + cols

    def row(label, key, fmt):
        return [label] + [fmt(S[c][key]) for c in cols]
    rows_t = [
        ["Plants"] + [str(S[c]["nplant"]) for c in cols],
        ["Petioles"] + [str(S[c]["n"]) for c in cols],
        ["GT range (mm)"] + [S[c]["range"] for c in cols],
        row("MAE (mm)", "mae", lambda v: f"{v:.2f}"),
        row("RMSE (mm)", "rmse", lambda v: f"{v:.2f}"),
        row("Bias (mm)", "bias", lambda v: f"{v:+.2f}"),
        row("MAPE (%)", "mape", lambda v: f"{v:.1f}"),
        row("Pearson r", "r", lambda v: f"{v:.3f}"),
        ["Bland–Altman LoA (mm)"] + [f"[{S[c]['loa'][0]:+.1f}, {S[c]['loa'][1]:+.1f}]" for c in cols],
    ]
    md = "### Table 2. Measurement accuracy against the caliper reference, by cohort\n\n"
    md += _mdtable(hdr, rows_t)
    _w("Table2_accuracy", md, rows_t, hdr)


# ─────────────────────────── Table 3: ablation ───────────────────────────
def table3():
    agg = list(csv.DictReader(open(ABL / "_ablation_agg.csv", encoding="utf-8")))
    name = {"passive": "Passive (taught order)", "random": "Random",
            "coverage": "Coverage-NBV", "uncertainty": "Uncertainty (ours)"}
    hdr = ["Budget (views)", "Strategy", "Measurable (%)", "Mean CI (mm)", "Mean |err| (mm)", "Catastrophic"]
    rows = []
    for r in agg:
        rows.append([r["budget"], name.get(r["strategy"], r["strategy"]),
                     f"{float(r['success_pct']):.0f}", f"{float(r['mean_ci_mm']):.1f}",
                     f"{float(r['mean_abs_err_mm']):.1f}", r["catastrophic"]])
    md = "### Table 3. View-selection ablation (aggregate over 92 petioles)\n\n"
    md += _mdtable(hdr, rows)
    md += "\n*Catastrophic = |error| > 20 mm. Coverage’s low CI at a small budget is over an easier "
    md += "measured subset; see Table 4 for the paired (same-petiole) comparison that removes this confound.*\n"
    _w("Table3_ablation", md, rows, hdr)


# ─────────────────── Table 4: paired ours-vs-coverage ───────────────────
def table4():
    from collections import defaultdict
    det = defaultdict(dict)
    for r in csv.DictReader(open(ABL / "_ablation_detail.csv", encoding="utf-8")):
        det[(int(r["budget"]), r["strategy"])][(r["plant"], r["petiole"])] = {
            "ok": r["ok"] == "1", "ci": float(r["ci_mm"]) if r["ci_mm"] else None}
    budgets = sorted({k[0] for k in det})
    hdr = ["Budget", "Measurable ours/cov (%)", "ours-only petioles", "McNemar p",
           "CI reduction (median, common set)", "Wilcoxon p"]
    rows = []
    for K in budgets:
        A, B = det[(K, "coverage")], det[(K, "uncertainty")]
        keys = [k for k in A if k in B]
        okA = np.array([A[k]["ok"] for k in keys]); okB = np.array([B[k]["ok"] for k in keys])
        b_only = int(np.sum(okB & ~okA)); a_only = int(np.sum(okA & ~okB))
        p_mc = float(stats.binomtest(min(b_only, a_only), b_only + a_only, 0.5).pvalue) if (b_only + a_only) else 1.0
        common = [k for k in keys if A[k]["ok"] and B[k]["ok"]]
        ciA = np.array([A[k]["ci"] for k in common]); ciB = np.array([B[k]["ci"] for k in common])
        rel = 100.0 * (ciA - ciB) / ciA
        pw = float(stats.wilcoxon(ciA, ciB).pvalue) if len(common) > 2 else float("nan")
        rows.append([f"{K} views", f"{100*okB.mean():.0f} / {100*okA.mean():.0f}",
                     f"{b_only} (cov-only {a_only})", f"{p_mc:.1e}",
                     f"{np.median(rel):+.0f}%", f"{pw:.1e}"])
    md = "### Table 4. Paired comparison: Uncertainty (ours) vs Coverage-NBV (same petioles)\n\n"
    md += _mdtable(hdr, rows)
    md += ("\n*Success by McNemar’s exact test; CI reduction is the per-petiole median over petioles "
           "BOTH strategies measured (Wilcoxon signed-rank). |error| showed no loss (ours ≤ coverage at every budget).*\n")
    _w("Table4_paired", md, rows, hdr)


# ─────────────── Table 5: alternatives (depth / fixed camera) ───────────────
def table5():
    dc = json.loads((ABL / "_depth_compare.json").read_text(encoding="utf-8"))["rows"]
    g = [r for r in dc if r["gt"]]
    fr = [r for r in g if r["depth_free_mm"] is not None]
    dp = [r for r in g if r["depth_based_mm"] is not None]

    def st(items, key):
        ae = np.array([abs(r[key] - r["gt"]) for r in items])
        gtv = np.array([r["gt"] for r in items]); mv = np.array([r[key] for r in items])
        rr = float(np.corrcoef(gtv, mv)[0, 1])
        cat = int((ae > 20).sum())
        return len(items), float(np.median(ae)), rr, cat, 100 * cat / len(items)
    fb = json.loads((ABL / "_fixed_baseline.json").read_text(encoding="utf-8"))["summary"]

    # r and the catastrophic rate for the emulated fixed cameras used to be left blank, which
    # reads as an oversight rather than as "not applicable". They are computable from the
    # per-petiole file, so they are computed; the monocular row stays empty of them because
    # nothing is measurable from one view and there is no error distribution to describe.
    def fixed_stats(config):
        rows_ = [r for r in csv.DictReader(open(ABL / "_fixed_baseline.csv", encoding="utf-8"))
                 if r["config"] == config and r["computable"] == "True" and r["err_mm"]]
        if not rows_:
            return None
        err = np.array([abs(float(r["err_mm"])) for r in rows_])
        meas = np.array([float(r["L"]) for r in rows_])
        gtv = meas - np.array([float(r["err_mm"]) for r in rows_])
        return (float(np.mean(err)), float(np.corrcoef(gtv, meas)[0, 1]),
                100.0 * float((err > 20).sum()) / len(err))

    NA = "n.a."
    hdr = ["Approach", "Measurable (%)", "Mean |err| (mm)", "r", "Catastrophic (%)"]
    rows = []
    nd, md_, rd, cd, pd = st(dp, "depth_based_mm")
    rows.append(["RGB-D depth (same camera)", f"{100*nd/len(g):.0f}", f"{md_:.0f}",
                 f"{rd:.2f}", f"{pd:.0f}"])
    rows.append(["Fixed monocular (1 view)", "0", NA, NA, NA])
    for key, label in (("overhead_stereo", "Fixed overhead-stereo (best pair)"),
                       ("side_stereo", "Fixed side-stereo (best pair)")):
        s = fixed_stats(key)
        if s is None:
            s = (fb[key]["mean_abs_err_mm"], float("nan"), float("nan"))
        e, r_, c_ = s
        rows.append([label, f"{fb[key]['success_pct']:.0f}", f"{e:.1f}",
                     NA if np.isnan(r_) else f"{r_:.2f}", NA if np.isnan(c_) else f"{c_:.0f}"])
    nf, mf, rf, cf, pf = st(fr, "depth_free_mm")
    ac = fb["active"]
    rows.append(["**Active depth-free (ours)**", f"**{ac['success_pct']:.0f}**",
                 f"**{mf:.1f}**", f"**{rf:.2f}**", f"**{pf:.0f}**"])
    md = "### Table 5. Measurement performance of alternative sensing configurations\n\n"
    md += _mdtable(hdr, rows)
    md += ("\n*Note. Depth-based and depth-free values are computed on the depth-captured subset "
           "(n=%d); the fixed-camera configurations are emulated from the captured pool using "
           "their best view pair (n=92). Catastrophic denotes an absolute error above 20 mm. "
           "n.a.: a single fixed view measures no petiole, so it has no error distribution to "
           "describe.*\n" % nd)
    _w("Table5_alternatives", md, rows, hdr)


# ─────────────────────────── Table 6: etiolation ───────────────────────────
def _auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return float(np.mean([1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg]))


def table6():
    """Etiolation: pooled lab (scored) + all greenhouse, from the combined table."""
    scored = {gtf.parent.name for gtf in ABL.glob("plant*/gt.json")
              if "etiolated" in json.loads(gtf.read_text(encoding="utf-8"))}
    src = ABL / "_results_combined.csv"
    if not src.exists():
        src = ABL / "_results.csv"
    rows = []
    for r in csv.DictReader(open(src, encoding="utf-8")):
        if not (r["L_full_mm"] and r["gt_mm"]):
            continue
        if r.get("site", "lab") == "lab" and r["plant"] not in scored:
            continue
        r["L"] = float(r["L_full_mm"]); r["ae"] = abs(r["L"] - float(r["gt_mm"]))
        r["eti"] = r["etiolated"] == "True"
        rows.append(r)
    Le = [r["L"] for r in rows if r["eti"]]; Ln = [r["L"] for r in rows if not r["eti"]]
    ae = [r["ae"] for r in rows]
    na, nb = len(Le), len(Ln)
    sp = np.sqrt(((na-1)*np.var(Le, ddof=1)+(nb-1)*np.var(Ln, ddof=1))/(na+nb-2))
    d = (np.mean(Le)-np.mean(Ln))/sp
    n_plants = len({r["plant"] for r in rows})
    hdr = ["Metric", "Value"]
    rows_t = [["Scored plants / petioles", f"{n_plants} / {len(rows)}  (lab + greenhouse)"],
              ["Normal petioles (n)", nb], ["Etiolated petioles (n)", na],
              ["Measured length: normal (mm)", f"{np.mean(Ln):.0f} ± {np.std(Ln,ddof=1):.0f}"],
              ["Measured length: etiolated (mm)", f"{np.mean(Le):.0f} ± {np.std(Le,ddof=1):.0f}"],
              # ROC-AUC deliberately NOT reported: the text states three times that this is an
              # association and not a classifier, so putting a classifier's operating metric in
              # the table invites exactly the objection the text is trying to avoid.
              ["Cohen's d", f"{d:.2f}"],
              ["Measurement MAE (all)", f"{np.mean(ae):.1f} mm"]]
    md = "### Table 6. Measured petiole length by visual etiolation score\n\n"
    md += _mdtable(hdr, rows_t)
    md += ("\n*Association only: labels are human visual assessments, so this is a descriptive "
           "monitoring demonstration, not a classifier; no light/density treatment was applied "
           "(future work). Discrimination metrics are deliberately not reported, since no "
           "classifier is proposed. |err| is uniform across length.*\n")
    _w("Table6_etiolation", md, rows_t, hdr)


# ─────────────────────── Supplementary tables ───────────────────────
def tables_supp():
    ma = json.loads((ABL / "_method_analysis.json").read_text(encoding="utf-8"))
    dec = ma["decomposition_mean_mm"]
    md = "### Table S1. Uncertainty decomposition (mean over 92 petioles, mm)\n\n"
    md += _mdtable(["Source", "Contribution to length CI (mm)"],
                   [["Click annotation", f"{dec['click']:.2f}"],
                    ["Robot pose: translation", f"{dec['pose_trans']:.2f}"],
                    ["Robot pose: rotation", f"{dec['pose_rot']:.2f}"],
                    ["Full (all combined)", f"{dec['full']:.2f}"],
                    ["Quadrature sum", f"{dec['quadrature']:.2f}"]])
    md += "\n*Pose (coarse hand-eye) dominates; manual click is negligible → semi-auto clicking is not the bottleneck.*\n"
    _w("TableS1_decomposition", md)

    th = ma["throughput"]; on = json.loads((ABL / "_online_demo.json").read_text(encoding="utf-8"))["throughput"]
    nm = {"passive": "Passive", "random": "Random", "coverage": "Coverage-NBV", "uncertainty": "Uncertainty (ours)"}
    rows = [[nm[k], f"{th[k]['mean_views']:.1f}", f"{th[k]['success_pct']:.0f}"] for k in ["passive","random","coverage","uncertainty"]]
    # S2 and S3 used to share one file, which meant one of them could never be placed or cited
    # independently. They are separate tables, so they get separate files.
    md = "### Table S2. Throughput: views to reach a 5 mm target CI (offline selection)\n\n"
    md += _mdtable(["Strategy", "Mean views", "Reached (%)"], rows)
    md += ("\n*Offline: the selection sees the whole captured pool. Over 92 laboratory petioles.*\n")
    _w("TableS2_throughput", md)

    md = "### Table S3. Closed-loop selection: views to reach the same target\n\n"
    md += _mdtable(["Strategy", "Mean views", "Reached (%)"],
                   [["Passive", f"{on['passive']['mean_views']:.1f}", f"{on['passive']['reached_pct']:.0f}"],
                    ["Coverage-NBV", f"{on['coverage']['mean_views']:.1f}", f"{on['coverage']['reached_pct']:.0f}"],
                    ["Uncertainty (ours)", f"{on['online']['mean_views']:.1f}", f"{on['online']['reached_pct']:.0f}"]])
    md += ("\n*Obtained by replaying the closed-loop procedure over the captured views of 30 "
           "petioles rather than by driving the arm: a candidate is chosen from its "
           "forward-projected prediction alone and its real observation is revealed only after "
           "selection, but the motion is not executed. Not comparable with Table S2, which uses a "
           "different petiole set and no sequential budget.*\n")
    _w("TableS3_online", md)

    ci = json.loads((ABL / "_ci_calibration.json").read_text(encoding="utf-8"))
    rows = [[f"{lvl}%", f"{ci['coverage_raw'][lvl]*100:.0f}", f"{ci['coverage_calibrated'][lvl]*100:.0f}"]
            for lvl in ["50","68","80","90","95"]]
    md = "### Table S4. CI calibration: nominal vs empirical coverage\n\n"
    md += _mdtable(["Nominal", "Empirical raw (%)", f"Recalibrated ×{ci['inflation_factor']:.1f} (%)"], rows)
    md += "\n*Raw CI is optimistic (unmodeled systematic error); view selection uses only RELATIVE CI so conclusions are unaffected.*\n"
    _w("TableS4_ci_calibration", md)


# ─────────────────────── figure layout ───────────────────────
# MAIN figures are now the AUTHOR'S OWN EXPORTS in robot/CEA_figures (source spec "user:figureN").
# They were re-laid out and re-exported by hand, so they - not the plotting scripts - are the
# authoritative version; regenerating over them would silently discard that work. The generators
# still exist and still write into data/ablation, but nothing copies those into the paper unless
# a MAIN entry names the stem. Numbering follows FIRST CITATION in the text, and the graphical
# abstract has left the sequence (Elsevier takes it as a separate submission item).
# ⚠️ Consequence: if the underlying data changes, these PNGs go STALE silently: re-export them.
# ⚠ Two stems here are written by TWO different modules, and the lab-only one silently wins if
# you run it last. Always regenerate with the COMBINED module:
#     fig_accuracy  -> vision.fig_accuracy_combined   (NOT vision.fig_accuracy, which is lab-only)
#     etiolation    -> vision.etiolation_combined     (NOT vision.etiolation, which is lab-only)
MAIN = [
    ("Fig1_setup", "user:figure1", "Materials and setup: (a) crown/junction petiole definition, (b) caliper ground truth, (c) the plant on the scissor-lift stage, and (d) the acquisition rig: FR5 6-DoF arm with an eye-in-hand Intel RealSense D435, scissor-lift stage and control laptop."),
    ("Fig2_method", "user:figure2", "Method, in both cohorts: the taught-path camera poses (each with its xyz coordinate frame) and the next-best view v* that minimizes the length variance Var[L]. Left, laboratory (27 poses); right, greenhouse (31 poses). The camera pose of each waypoint is Eq. (2) of the Methods."),
    ("Fig3_strategies", "fig_strategies_2row", "For one petiole, the viewpoints selected by each strategy and the resulting length CI, in the laboratory (4 of 27 views, top) and the greenhouse (4 of 31 views, bottom). Grey dots are the candidate viewpoints of the taught path; a SELECTED viewpoint is a solid camera cone with a numbered badge and a dashed sight line to the measured junction. All panels share one colour, since each is labelled with its strategy. Uncertainty (ours) concentrates views that shrink the CI; Coverage-NBV spreads to cover the scene and, in the greenhouse example, fails to measure the petiole at all."),
    ("Fig4_accuracy", "fig_accuracy", "Measurement accuracy on the lab and independent greenhouse cohorts (35 plants, 147 petioles). (a) Measured vs caliper, dashed identity line and OLS fit: lab MAE 4.07 mm (r=0.988); greenhouse MAE 2.65 mm (r=0.996). (b) Bland-Altman over both cohorts: bias +0.8 mm, limits of agreement [-9.7, +11.3] mm."),
    ("Fig5_ablation", "ablation_paired", "View-selection ablation on ONE pre-declared outcome: a petiole counts only if it is measured AND its 95% length CI is <= 5 mm, so every petiole contributes to every strategy (N=92 lab, N=55 greenhouse; budgets capped at seven views because the smallest observation pool has eight). Curves show the percentage reaching that outcome as the view budget grows; error bars are Wilson 95% intervals. The dashed line is the CEILING: the fraction attainable using every acquired view (median 19 and 21 views), which no selection policy can exceed. The proposed policy (navy) dominates all three baselines at every budget in both cohorts, already exceeds at three views what any baseline reaches at seven, and by seven views has essentially reached the ceiling. Counts and paired differences are in the ablation table; all 36 paired comparisons favour the proposed policy (McNemar p < 0.001)."),
    ("Fig6_etiolation", "etiolation", "Potential application to etiolation monitoring (132 petioles with a visual normal/etiolated score, lab + greenhouse): (a) measured length by visually-scored class (86+-25 vs 145+-25 mm, Cohen's d 2.4); (b) measurement error is uniform across length, so long etiolated petioles are measured as accurately as short normal ones. Descriptive demonstration of an ASSOCIATION: NOT an etiolation classifier; the labels are human visual assessments and no controlled treatment was applied (see Limitations)."),
    ("Fig7_automation", "fig_automation", "Fully-autonomous measurement (no clicks), lab + greenhouse (n=127, MAE 5.6 mm): (a) automatic vs caliper; (b) automatic vs manual clicks (detection error, 4.3 mm); (c) error distribution."),
    ("Fig8_failure", "fig_failure", "Why ~14% of petioles are missed by the autonomous pipeline. (a) Missed petioles have a visible junction in far fewer views than recovered ones (median 8 vs 16). (b) The same missed petiole from three WIDELY SEPARATED viewpoints of the taught path (camera centres 0.23-0.43 m apart): the triangulated junction, projected into each frame, lands under a leaf every time: the endpoint is hidden not from one unlucky angle but from every direction the path reaches."),
]
# SUPPLEMENTARY, consolidated 10 -> 6 on 2026-07-31. Too many supplementary items dilute the
# ones that actually carry a claim, and every extra item is another cross-reference to get
# wrong (three were wrong before this pass). Entries with two source stems are MERGED into one
# figure by scratchpad/merge_supp.py, which stacks them at NATIVE size (never rescaled - forcing
# a common width made the narrower sub-figure's fonts ~2x too large).
#   DROPPED: vlm_roc  - an ROC of a deliberately-minor VLM gate, scored against the authors' own
#            visual labels (the same circularity we removed from the etiolation figure) and weak
#            at AUC 0.76. The number is now a single sentence in the Methods.
#   DROPPED: fig_screening - see the etiolation note above.
SUPP = [
    ("S1_alternatives", ["depth_compare", "fixed_baseline"], "Why active multi-view is needed: the alternatives fail. Top: RGB-D depth vs depth-free triangulation on the same thin petioles - depth scatters (median 11 mm, 19% catastrophic, r=0.04) where depth-free gives r=0.99. Bottom: fixed-camera configurations vs active multi-view - a single camera cannot recover length at all (0% measurable), the best overhead pair leaves 16% unmeasurable at a 17 mm CI and the best side pair 67%, while the active multi-view system measures 99% at a 4.7 mm CI."),
    ("S2_uncertainty_model", ["ci_calibration", "ci_decomposition"], "The uncertainty model. Top: CI reliability - (a) nominal vs empirical coverage, raw and after a single x2.9 variance inflation, (b) the standardized residual z=(L-GT)/sigma. Bottom: decomposition of the length CI - the coarse robot pose dominates (translation 3.5 mm, rotation 3.7 mm) while the human click contributes only 0.5 mm."),
    ("S3_efficiency", ["throughput", "online_ci_curve"], "View efficiency. Top: number of views needed to reach a 5 mm target CI (offline). Bottom: online closed-loop CI reduction, simulated on real data - the next view is chosen by forward-projecting the current 3-D estimate, with no peeking at the candidate's real observation."),
    ("S4_dataset", ["plant_gallery", "greenhouse_gallery"], "The measured plants. Top: the 20 laboratory plants with petiole counts and length ranges. Bottom: the 15 greenhouse transplants (seedling to early-flowering) with petiole counts, length ranges, stage and number scored as etiolated."),
    # DROPPED 2026-08-02, keeping the supplement small: the error-vs-length panel duplicated
    # Fig. 7b (same relation, split by cohort instead of by etiolation class), and the
    # qualitative detection plate was already judged unnecessary when it left the main text.
]


GAP, PAD = 26, 8      # white space between / around stacked sub-figures


def _merge_pdf(dst, srcs):
    """Stack PDF pages vertically at NATIVE size, centred. Stays vector."""
    import fitz
    docs = [fitz.open(str(s)) for s in srcs]
    pages = [d[0] for d in docs]
    W = max(p.rect.width for p in pages) + 2 * PAD
    H = sum(p.rect.height for p in pages) + GAP * (len(pages) - 1) + 2 * PAD
    out = fitz.open(); page = out.new_page(width=W, height=H)
    y = PAD
    for p in pages:
        x = (W - p.rect.width) / 2
        page.show_pdf_page(fitz.Rect(x, y, x + p.rect.width, y + p.rect.height), p.parent, 0)
        y += p.rect.height + GAP
    out.save(str(dst)); out.close()
    for d in docs:
        d.close()


def _merge_png(dst, srcs):
    from PIL import Image
    ims = [Image.open(s).convert("RGB") for s in srcs]
    W = max(i.width for i in ims)
    H = sum(i.height for i in ims) + GAP * (len(ims) - 1)
    canvas = Image.new("RGB", (W, H), "white")
    y = 0
    for i in ims:                       # native size, centred: never rescale, or the fonts
        canvas.paste(i, ((W - i.width) // 2, y))   # of the narrower sub-figure blow up
        y += i.height + GAP
    canvas.save(dst, dpi=(200, 200))


def figures():
    FIGS.mkdir(parents=True, exist_ok=True)
    for old in FIGS.glob("*.*"):        # wipe stale figures so renames don't accumulate
        old.unlink()

    def emit(dstname, srcs):
        """srcs: one stem -> copy; several -> merge into a single stacked figure.

        A stem prefixed "user:" is an author-supplied export in robot/CEA_figures rather than a
        generated file, and exists only as PNG.
        """
        srcs = [srcs] if isinstance(srcs, str) else list(srcs)
        if any(s.startswith("user:") for s in srcs):
            for s in srcs:
                p = USER_FIGS / f"{s.split(':', 1)[1]}.png"
                if p.exists():
                    shutil.copy2(p, FIGS / f"{dstname}.png")
                else:
                    print(f"  !! missing author figure {p.name} -> skipped {dstname}")
            return
        for ext in (".png", ".pdf"):
            paths = [ABL / f"{s}{ext}" for s in srcs]
            if not all(p.exists() for p in paths):
                missing = [p.name for p in paths if not p.exists()]
                print(f"  !! missing {missing} -> skipped {dstname}{ext}")
                continue
            dst = FIGS / f"{dstname}{ext}"
            if len(paths) == 1:
                shutil.copy2(paths[0], dst)
            else:
                (_merge_pdf if ext == ".pdf" else _merge_png)(dst, paths)

    for dst, src, _ in MAIN + SUPP:
        emit(dst, src)
    print(f"copied {len(MAIN)} main + {len(SUPP)} supp figures -> {FIGS}")


def manifest():
    md = "# Paper 1: Figures & Tables manifest\n\n"
    md += "생성: `python -m vision.paper_tables` · 모든 수치 20개체/92엽병 기준. 그림은 `figures/`, 표는 `tables/`.\n\n"
    md += "## Main figures (본문 5)\n\n"
    for i, (dst, _, cap) in enumerate(MAIN, 1):
        md += f"**Figure {i}** (`{dst}.pdf`): {cap}\n\n"
    md += "## Main tables (본문 6)\n\n"
    for t in ["Table 1: Plant material / GT (`Table1_dataset`)",
              "Table 2: Measurement accuracy (`Table2_accuracy`)",
              "Table 3: View-selection ablation, aggregate (`Table3_ablation`)",
              "Table 4: ★ Paired ours-vs-coverage (`Table4_paired`)",
              "Table 5: Alternatives fail: depth / fixed camera (`Table5_alternatives`)",
              "Table 6: Etiolation application (`Table6_etiolation`)"]:
        md += f"- {t}\n"
    md += "\n## Supplementary figures\n\n"
    for dst, _, cap in SUPP:
        md += f"- `{dst}.pdf`: {cap}\n"
    md += "\n## Supplementary tables\n\n"
    md += "- `TableS1_decomposition` · `TableS2_S3_throughput` · `TableS4_ci_calibration`\n"
    md += "\n## 본문 스토리 (그림/표 배치)\n\n"
    md += ("1. Intro → 왜 측정 필요 (Table 1)  \n"
           "2. 왜 depth-free (Fig 2, Table 5)  \n"
           "3. Method (Fig 1)  \n"
           "4. 정확도 (Fig 3, Table 2)  \n"
           "5. ★ 핵심: 시점선택 우위 (Fig 4, Table 3+4)  \n"
           "6. 웃자람 응용 (Fig 5, Table 6)  \n"
           "7. 보조 검증 → Supplementary (S1–S8, TableS1–S4)\n")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "FIGURES_TABLES.md").write_text(md, encoding="utf-8")
    print("wrote FIGURES_TABLES.md")


if __name__ == "__main__":
    table1(); table1_greenhouse(); table2(); table3(); table4(); table5(); table6(); tables_supp()
    figures(); manifest()
    print("\nAll paper assets ->", OUT)
