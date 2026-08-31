# -*- coding: utf-8 -*-
"""Why is the greenhouse cohort MORE accurate than the laboratory one?

Section 4.2 reports MAE 4.07 mm (laboratory) against 2.65 mm (greenhouse) and attributes the
difference to "easier geometry" without saying what that means. This decomposes the gap over the
factors the data record: how much of the sweep sees each endpoint, the predicted interval the
geometry yields, petiole length, etiolation and developmental stage.

Every quantity is recomputed from the capture sessions. The greenhouse rows of
_results_combined.csv carry no ci_full_mm and an n_pool that is a fill value (the sweep length,
31, for every petiole), so those two columns of that file must not be used here.

Run:  .venv/Scripts/python.exe -m vision.cohort_gap
"""
from __future__ import annotations
import csv, io, json, sys
from pathlib import Path

import numpy as np

from vision import triangulate as tri
from vision import view_selection as vs

ABL = Path("data/ablation")
CSV = ABL / "_results_combined.csv"
CACHE = ABL / "_cohort_gap.json"
N_MC = 300

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _dirs():
    """(plant_key_as_in_csv, session_dir) for both cohorts."""
    out = [(p.name, p) for p in sorted(ABL.glob("plant*"))
           if p.is_dir() and (p / "mv_clicks.json").exists()]
    for d in sorted(Path("data").glob("greenhouse_*")):
        if not (d / "mv_clicks.json").exists():
            continue
        tag = "gh_p1" if d.name == "greenhouse_v1" else "gh_" + d.name.split("_")[-1]
        out.append((tag, d))
    return out


def build():
    """Per-petiole geometry, recomputed from the sessions (~1 min, cached)."""
    if CACHE.exists():
        return json.loads(CACHE.read_text(encoding="utf-8"))
    rows = []
    for key, d in _dirs():
        intr, views, _ = tri.load_views(str(d))
        clicks = json.loads((d / "mv_clicks.json").read_text(encoding="utf-8"))
        for pid in sorted(clicks, key=int):
            cr = [tuple(x) if x else None for x in clicks[pid]["crown"]]
            ju = [tuple(x) if x else None for x in clicks[pid]["junction"]]
            r = vs.evaluate(cr, ju, intr, views, set(vs._obs_pool(cr, ju)), gt_mm=None, n=N_MC)
            rows.append({"plant": key, "petiole": pid, "n_views": len(cr),
                         "n_crown": sum(1 for a in cr if a),
                         "n_junc": sum(1 for b in ju if b),
                         "ci_mm": r["p95_mm"] if r["L"] is not None else None})
        print("  %-10s %2d petioles" % (key, len(clicks)), flush=True)
    CACHE.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return rows


def load():
    geo = {(r["plant"], r["petiole"]): r for r in build()}
    out = []
    for r in csv.DictReader(io.open(CSV, encoding="utf-8")):
        g = geo.get((r["plant"], r["petiole"]))
        if g is None or not r["err_mm"]:
            continue
        out.append({"site": r["site"], "plant": r["plant"], "gt": float(r["gt_mm"]),
                    "ae": abs(float(r["err_mm"])), "etio": r["etiolated"] == "True",
                    "stage": r["stage"], "ci": g["ci_mm"], "n_views": g["n_views"],
                    # each endpoint is triangulated from its own rays, so the binding
                    # constraint is the scarcer endpoint, not the views that see both
                    "vis": min(g["n_crown"], g["n_junc"]) / g["n_views"]})
    return out


def mae(rs):
    return float(np.mean([r["ae"] for r in rs])) if rs else float("nan")


def main():
    rows = load()
    lab = [r for r in rows if r["site"] == "lab"]
    gh = [r for r in rows if r["site"] == "greenhouse"]
    raw = mae(lab) - mae(gh)
    print("\noverall   lab %5.2f mm (n=%d)   greenhouse %5.2f mm (n=%d)   gap %+.2f mm\n"
          % (mae(lab), len(lab), mae(gh), len(gh), raw))

    print("factor 1  endpoint visibility (scarcer endpoint, as a fraction of the sweep)")
    for nm, rs in (("lab", lab), ("greenhouse", gh)):
        v = [r["vis"] for r in rs]
        print("   %-11s median %4.0f%%   mean %4.0f%%   sweep %d views   corr with |err| %+.3f"
              % (nm, 100 * np.median(v), 100 * np.mean(v), rs[0]["n_views"],
                 np.corrcoef(v, [r["ae"] for r in rs])[0, 1]))

    print("\nfactor 2  predicted interval from the full pool (the method's own read on geometry)")
    for nm, rs in (("lab", lab), ("greenhouse", gh)):
        s = [r for r in rs if r["ci"] is not None]
        c = [r["ci"] for r in s]
        print("   %-11s median %6.1f mm   mean %7.1f   <= 5 mm: %3.0f%%   corr with |err| %+.3f"
              % (nm, np.median(c), np.mean(c), 100 * sum(1 for x in c if x <= 5) / len(c),
                 np.corrcoef(c, [r["ae"] for r in s])[0, 1]))

    print("\nfactor 3  petiole length")
    for nm, rs in (("lab", lab), ("greenhouse", gh)):
        g = [r["gt"] for r in rs]
        print("   %-11s median %5.1f mm   range %.0f-%.0f   corr with |err| %+.3f"
              % (nm, np.median(g), min(g), max(g), np.corrcoef(g, [r["ae"] for r in rs])[0, 1]))

    print("\nfactor 4  etiolation")
    for nm, rs in (("lab", lab), ("greenhouse", gh)):
        e = [r for r in rs if r["etio"]]
        n = [r for r in rs if not r["etio"]]
        print("   %-11s etiolated %3d (%4.1f%%) MAE %5.2f   normal %3d MAE %5.2f"
              % (nm, len(e), 100 * len(e) / len(rs), mae(e), len(n), mae(n)))

    print("\nfactor 5  developmental stage")
    for nm, rs in (("lab", lab), ("greenhouse", gh)):
        for st in sorted({r["stage"] for r in rs if r["stage"]}):
            s = [r for r in rs if r["stage"] == st]
            print("   %-11s %-16s n=%3d  MAE %5.2f  median length %5.1f mm"
                  % (nm, st, len(s), mae(s), np.median([r["gt"] for r in s])))

    print("\ncontrolled comparisons")
    ln = [r for r in lab if not r["etio"]]
    gn = [r for r in gh if not r["etio"]]
    print("   non-etiolated only        lab %5.2f (n=%2d)   gh %5.2f (n=%2d)   gap %+.2f"
          % (mae(ln), len(ln), mae(gn), len(gn), mae(ln) - mae(gn)))
    lo = max(min(r["gt"] for r in gn), min(r["gt"] for r in ln))
    hi = min(max(r["gt"] for r in gn), max(r["gt"] for r in ln))
    l2 = [r for r in ln if lo <= r["gt"] <= hi]
    g2 = [r for r in gn if lo <= r["gt"] <= hi]
    print("   + length %3.0f-%3.0f mm        lab %5.2f (n=%2d)   gh %5.2f (n=%2d)   gap %+.2f"
          % (lo, hi, mae(l2), len(l2), mae(g2), len(g2), mae(l2) - mae(g2)))
    thr = float(np.median([r["vis"] for r in lab]))
    l3 = [r for r in l2 if r["vis"] >= thr]
    g3 = [r for r in g2 if r["vis"] >= thr]
    print("   + visibility >= %2.0f%%        lab %5.2f (n=%2d)   gh %5.2f (n=%2d)   gap %+.2f"
          % (100 * thr, mae(l3), len(l3), mae(g3), len(g3), mae(l3) - mae(g3)))

    print("\nshare of the raw gap removed by each control")
    for nm, g in (("etiolation", mae(ln) - mae(gn)), ("+ length", mae(l2) - mae(g2)),
                  ("+ visibility", mae(l3) - mae(g3))):
        print("   %-16s residual %+.2f mm   (%3.0f%% removed)" % (nm, g, 100 * (1 - g / raw)))

    print("\nplant-level MAE (is the gap carried by a few individuals?)")
    for nm, rs in (("lab", lab), ("greenhouse", gh)):
        per = sorted(mae([r for r in rs if r["plant"] == p]) for p in {r["plant"] for r in rs})
        print("   %-11s median plant MAE %5.2f   range %.2f-%.2f   plants over 5 mm: %d/%d"
              % (nm, np.median(per), per[0], per[-1], sum(1 for x in per if x > 5), len(per)))


if __name__ == "__main__":
    main()
