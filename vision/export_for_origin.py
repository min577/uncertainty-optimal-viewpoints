"""Export every graph figure's underlying data as Origin-ready CSVs, plus a script that
rebuilds the graphs inside Origin.

Origin is not installed on the acquisition PC, so the figures cannot be rendered here. What
this does instead is produce the two things needed on a machine that has Origin:

  paper_assets/origin/*.csv        one tidy file per figure, already column-shaped for Origin
                                   (X first, then one Y column per series, error columns named
                                   so Origin picks them up as yEr±)
  paper_assets/origin/origin_columns.json   the column long names, applied by the plotting script

It does NOT write build_figures.py: that script is maintained by hand, and regenerating it
from a template here once silently reverted it to an early draft.

Run:  .venv/Scripts/python.exe -m vision.export_for_origin
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ABL = Path("data/ablation")
OUT = Path(r"C:\Users\admin\Desktop\robot\paper_assets\origin")
BUDGETS = (2, 3, 4, 5, 6, 7)
STRATS = [("passive", "Passive (taught order)"), ("random", "Random"),
          ("coverage", "Coverage-NBV"), ("uncertainty", "Uncertainty-optimal (ours)")]


HEADERS = {}          # csv stem -> column long names, for the Origin script to apply


def _write(name, header, rows):
    """Write two copies: one with a header for humans, one without for Origin.

    Origin 9.51's impASC rejects every spelling of the header options we tried, and a bare
    impASC reads the header row as data -- which turns every column to text, and plotxy will
    not plot text. Feeding it a headerless file sidesteps the whole problem; the column names
    travel separately in origin_columns.json and are applied by the script.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    stem = name[:-4]
    with open(OUT / f"{stem}_nohdr.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    HEADERS[stem] = header
    print(f"  {name:34} {len(rows):5d} rows  x{len(header)} cols  (+ _nohdr)")


def _results():
    return list(csv.DictReader(open(ABL / "_results_combined.csv", encoding="utf-8")))


# ---------------------------------------------------------------- Fig 4: accuracy
def fig4():
    rows = _results()
    lab = [r for r in rows if r.get("site", "lab") != "greenhouse"]
    gh = [r for r in rows if r.get("site", "lab") == "greenhouse"]
    # (a) agreement scatter — separate Y columns so Origin plots two series with two symbols
    out, n = [], max(len(lab), len(gh))
    for i in range(n):
        a = lab[i] if i < len(lab) else None
        b = gh[i] if i < len(gh) else None
        out.append([a["gt_mm"] if a else "", a["L_full_mm"] if a else "",
                    b["gt_mm"] if b else "", b["L_full_mm"] if b else ""])
    # Two extra columns carrying the endpoints of the identity line y = x. Origin's Insert >
    # Straight Line only offers horizontal and vertical, so the diagonal is easiest to add as a
    # two-point dataset plotted as a line.
    for i, pt in enumerate(((0, 0), (220, 220))):
        out[i] = out[i] + [pt[0], pt[1]]
    for i in range(2, len(out)):
        out[i] = out[i] + ["", ""]
    _write("fig4a_agreement.csv",
           ["Caliper reference (mm)", "Laboratory", "Caliper reference (mm)", "Greenhouse",
            "Identity x", "Identity y"], out)

    # (b) Bland-Altman — mean vs difference, plus the three reference levels as constants
    err = np.array([float(r["L_full_mm"]) - float(r["gt_mm"]) for r in rows])
    bias, sd = float(np.mean(err)), float(np.std(err, ddof=1))
    out = []
    for grp, tag in ((lab, "lab"), (gh, "greenhouse")):
        for r in grp:
            m = (float(r["gt_mm"]) + float(r["L_full_mm"])) / 2
            out.append([round(m, 3), round(float(r["L_full_mm"]) - float(r["gt_mm"]), 3), tag])
    _write("fig4b_bland_altman.csv", ["Mean of caliper and robot (mm)", "Robot - caliper (mm)", "Cohort"], out)

    # Split into two XY pairs so the cohorts get different symbols, matching panel (a). Origin
    # cannot key symbol shape off a text column without fighting the indexed-symbol dialog.
    def _ba(grp):
        return [[round((float(r["gt_mm"]) + float(r["L_full_mm"])) / 2, 3),
                 round(float(r["L_full_mm"]) - float(r["gt_mm"]), 3)] for r in grp]
    bl, bg = _ba(lab), _ba(gh)
    n = max(len(bl), len(bg))
    out = [(bl[i] if i < len(bl) else ["", ""]) + (bg[i] if i < len(bg) else ["", ""])
           for i in range(n)]
    # Reference lines as two-point datasets. Origin's Insert > Straight Line only does
    # horizontal and vertical, and a horizontal one still has to be positioned by hand, so every
    # line in these figures is plotted from data instead: exact, and it follows the axes.
    lines = [(20.0, 220.0, round(bias, 2)), (20.0, 220.0, round(bias + 1.96 * sd, 2)),
             (20.0, 220.0, round(bias - 1.96 * sd, 2))]
    for i in range(len(out)):
        if i < 2:
            out[i] = out[i] + [lines[0][i], lines[0][2], lines[1][2], lines[2][2]]
        else:
            out[i] = out[i] + ["", "", "", ""]
    _write("fig4b_bland_altman_split.csv",
           ["Mean of caliper and robot (mm)", "Laboratory",
            "Mean of caliper and robot (mm)", "Greenhouse",
            "Line x", "bias", "+1.96 SD", "-1.96 SD"], out)
    _write("fig4b_reference_lines.csv", ["Line", "Value_mm"],
           [["bias", round(bias, 3)],
            ["LoA_upper", round(bias + 1.96 * sd, 3)],
            ["LoA_lower", round(bias - 1.96 * sd, 3)]])


# ---------------------------------------------------------------- Fig 5: ablation curves
def _wilson(k, n):
    if n == 0:
        return 0.0, 0.0, 0.0
    p, z = k / n, 1.96
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * p, 100 * max(0.0, mid - half), 100 * min(1.0, mid + half)


def fig5(tau=5.0):
    from vision.fig_ablation_forest import ceiling
    cohorts = [("Laboratory", ABL / "_ablation_detail_dense.csv"),
               ("Greenhouse", ABL / "_ablation_detail_greenhouse_dense.csv")]
    for cname, path in cohorts:
        det = defaultdict(dict)
        for r in csv.DictReader(open(path, encoding="utf-8")):
            det[(int(r["budget"]), r["strategy"])][(r["plant"], r["petiole"])] = r
        # Column names ARE the legend text: Origin takes the Long Name straight into the legend,
        # so anything appended here (a "_pct" suffix, say) has to be deleted by hand afterwards.
        header = ["View budget"]
        for key, label in STRATS:
            header += [label, f"{label} error"]
        rows, asym = [], []
        for K in BUDGETS:
            row, arow = [K], [K]
            for key, _ in STRATS:
                rec = det[(K, key)]
                hits = [1 for v in rec.values()
                        if v["ok"] == "1" and v["ci_mm"] and float(v["ci_mm"]) <= tau]
                p, lo, hi = _wilson(len(hits), len(rec))
                # Origin attaches ONE error column per Y; a second one beside it is simply not
                # drawn, which is why the two-column (minus, plus) layout produced no bars. The
                # Wilson interval is asymmetric, so we give the WIDER half: the bar then never
                # understates the uncertainty, and no per-plot Plot Details step is needed.
                row += [round(p, 2), round(max(p - lo, hi - p), 2)]
                arow += [round(p, 2), round(p - lo, 2), round(hi - p, 2)]
            rows.append(row); asym.append(arow)
        _write(f"fig5_{cname.lower()}_levels.csv", header, rows)
        ahdr = ["View budget"]
        for key, label in STRATS:
            ahdr += [label, f"{label} -", f"{label} +"]
        _write(f"fig5_{cname.lower()}_levels_asym.csv", ahdr, asym)
    try:
        c = ceiling()
        _write("fig5_ceiling.csv", ["Cohort", "Ceiling_pct"],
               [[k, round(100 * v["frac"] if isinstance(v, dict) else v, 1)] for k, v in c.items()])
    except Exception as e:                                    # noqa: BLE001
        print(f"  (ceiling not exported: {e})")


# ---------------------------------------------------------------- Fig 6: etiolation
def fig6():
    # The `etiolated` column is False both for "scored normal" and for "never scored", so it
    # cannot be used on its own: taking every False row yields 86 normals instead of the 71 the
    # paper reports. Unscored laboratory plants have to be dropped first, exactly as
    # vision.etiolation_combined does.
    from vision.etiolation_combined import _labeled_plants
    scored = _labeled_plants()
    rows = [r for r in _results()
            if r["gt_mm"] and r["L_full_mm"]
            and (r["site"] != "lab" or r["plant"] in scored)]
    norm = [r for r in rows if r["etiolated"] in ("0", "False", "false")]
    etio = [r for r in rows if r["etiolated"] in ("1", "True", "true")]
    print(f"  (fig6: {len(rows)} scored petioles = {len(norm)} normal + {len(etio)} etiolated)")
    n = max(len(norm), len(etio))
    out = [[norm[i]["L_full_mm"] if i < len(norm) else "",
            etio[i]["L_full_mm"] if i < len(etio) else ""] for i in range(n)]
    _write("fig6a_length_by_class.csv", ["Normal", "Etiolated"], out)
    out = [[r["gt_mm"], round(abs(float(r["L_full_mm"]) - float(r["gt_mm"])), 3),
            "etiolated" if r["etiolated"] in ("1", "True", "true") else "normal"] for r in rows]
    _write("fig6b_error_vs_length.csv", ["Caliper reference (mm)", "Absolute error (mm)", "Class"], out)

    # Same data split into two XY pairs. Origin gives each pair its own symbol automatically, so
    # the two classes separate without wrestling with indexed symbol colours - and a symbol
    # difference survives greyscale printing, which a colour difference does not.
    def _xy(grp):
        return [[r["gt_mm"], round(abs(float(r["L_full_mm"]) - float(r["gt_mm"])), 3)] for r in grp]
    xn, xe = _xy(norm), _xy(etio)
    n = max(len(xn), len(xe))
    out = [(xn[i] if i < len(xn) else ["", ""]) + (xe[i] if i < len(xe) else ["", ""])
           for i in range(n)]
    mae = float(np.mean([abs(float(r["L_full_mm"]) - float(r["gt_mm"])) for r in rows]))
    for i in range(len(out)):
        out[i] = out[i] + ([0.0, round(mae, 2)] if i == 0 else
                           [220.0, round(mae, 2)] if i == 1 else ["", ""])
    _write("fig6b_error_split.csv",
           ["Caliper reference (mm)", "Normal", "Caliper reference (mm)", "Etiolated",
            "Line x", f"MAE {mae:.1f} mm"], out)


# ---------------------------------------------------------------- Fig 7: automation
def fig7():
    out = []
    for fn, tag in (("_auto_validate.csv", "lab"), ("_auto_validate_greenhouse.csv", "greenhouse")):
        p = ABL / fn
        if not p.exists():
            continue
        for r in csv.DictReader(open(p, encoding="utf-8")):
            if r.get("auto_len") and r.get("gt"):
                out.append([r["gt"], r["auto_len"], r.get("manual_len", ""), tag])
    for i in range(len(out)):
        out[i] = out[i] + ([0, 0] if i == 0 else [220, 220] if i == 1 else ["", ""])
    _write("fig7_automation.csv",
           ["Caliper reference (mm)", "Automatic measurement (mm)", "Manual clicks (mm)",
            "Cohort", "Identity x", "Identity y"], out)

    # Split by cohort, as in Figures 4 and 6: the two sites get their own symbol.
    lab = [r for r in out if len(r) > 3 and r[3] == "lab"]
    gh = [r for r in out if len(r) > 3 and r[3] == "greenhouse"]
    n = max(len(lab), len(gh))
    rows = []
    for i in range(n):
        row = ([lab[i][0], lab[i][1]] if i < len(lab) else ["", ""]) + \
              ([gh[i][0], gh[i][1]] if i < len(gh) else ["", ""])
        rows.append(row + ([0, 0] if i == 0 else [220, 220] if i == 1 else ["", ""]))
    _write("fig7_automation_split.csv",
           ["Caliper reference (mm)", "Laboratory", "Caliper reference (mm)", "Greenhouse",
            "Identity x", "Identity y"], rows)

    # (b) automatic vs manual clicks: isolates the detector's contribution from the geometry.
    def _man(grp):
        return [[r[2], r[1]] for r in grp if r[2] not in ("", None)]
    ml, mg = _man(lab), _man(gh)
    n = max(len(ml), len(mg))
    rows = []
    for i in range(n):
        row = (ml[i] if i < len(ml) else ["", ""]) + (mg[i] if i < len(mg) else ["", ""])
        rows.append(row + ([0, 0] if i == 0 else [220, 220] if i == 1 else ["", ""]))
    _write("fig7b_manual_split.csv",
           ["Manual clicks (mm)", "Laboratory", "Manual clicks (mm)", "Greenhouse",
            "Identity x", "Identity y"], rows)

    # (c) error distribution. Origin's histogram lives in a statistics menu the plotting API
    # cannot reach, so the binning is done here and the result is drawn as a column plot -- the
    # same picture, built from data.
    errs = np.array([float(r[1]) - float(r[0]) for r in lab + gh
                     if r[0] not in ("", None) and r[1] not in ("", None)])
    lo, hi = np.floor(errs.min() / 2) * 2, np.ceil(errs.max() / 2) * 2
    edges = np.arange(lo, hi + 2, 2.0)
    counts, _ = np.histogram(errs, bins=edges)
    centres = (edges[:-1] + edges[1:]) / 2
    _write("fig7c_error_hist.csv", ["Error (mm)", "Petioles"],
           [[round(c, 1), int(k)] for c, k in zip(centres, counts)])
    print(f"  (fig7c: {len(errs)} errors, {len(counts)} bins of 2 mm, "
          f"mean {errs.mean():+.2f} mm)")


# ------------------------------------------------- Fig 8a: views to a visible junction
def fig8():
    """Number of views with a visible junction, for petioles the autonomous run recovered vs
    missed. This is the only part of Figure 8 that is a chart; panel (b) is a photo plate."""
    matched = {}
    for r in csv.DictReader(open(ABL / "_auto_validate.csv", encoding="utf-8")):
        matched[(r["plant"], r["pid"])] = (r["matched"] == "True")
    rec, mis = [], []
    for gtf in sorted(ABL.glob("plant*/gt.json")):
        cf = gtf.parent / "mv_clicks.json"
        if not cf.exists():
            continue
        clicks = json.loads(cf.read_text(encoding="utf-8"))
        for pid, c in clicks.items():
            key = (gtf.parent.name, pid)
            if key not in matched:
                continue
            (rec if matched[key] else mis).append(sum(1 for x in c["junction"] if x))
    n = max(len(rec), len(mis))
    out = [[rec[i] if i < len(rec) else "", mis[i] if i < len(mis) else ""] for i in range(n)]
    _write("fig8a_views.csv",
           [f"Recovered (n = {len(rec)})", f"Missed (n = {len(mis)})"], out)
    print(f"  (fig8a: recovered median {np.median(rec):.0f} vs missed {np.median(mis):.0f} views)")




def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"exporting to {OUT}")
    fig4(); fig5(); fig6(); fig7(); fig8()
    (OUT / "origin_columns.json").write_text(json.dumps(HEADERS, indent=1, ensure_ascii=False),
                                             encoding="utf-8")
    print(f"  {'origin_columns.json':34} column long names for {len(HEADERS)} sheets")


if __name__ == "__main__":
    main()
