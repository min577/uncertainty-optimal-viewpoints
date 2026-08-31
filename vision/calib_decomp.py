# -*- coding: utf-8 -*-
"""Where does the variance-inflation factor of 2.9 come from?

Section 4.4 reports a single global factor c = std(z), z = (L - GT)/sigma, that restores empirical
coverage. A reviewer will ask whether c is a property of the whole cohort or is manufactured by a
few gross failures, and whether it shrinks once the hardest petioles are set aside. This
re-estimates c on strata that the data can define: etiolation, cohort, predicted-interval quality,
and with the tail trimmed. It also reports a robust counterpart of c, so the bulk of the
distribution can be separated from its tail.

Run:  .venv/Scripts/python.exe -m vision.calib_decomp
"""
from __future__ import annotations
import json, sys
from pathlib import Path

import numpy as np

from vision import triangulate as tri
from vision import view_selection as vs

ABL = Path("data/ablation")
CACHE = ABL / "_calib_decomp.json"
N_MC = 1000                     # as in vision.ci_calibration, so the global factor reproduces

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _dirs():
    out = [("lab", p) for p in sorted(ABL.glob("plant*"))
           if p.is_dir() and (p / "mv_clicks.json").exists()]
    for d in sorted(Path("data").glob("greenhouse_*")):
        if (d / "mv_clicks.json").exists():
            out.append(("greenhouse", d))
    return out


def build():
    if CACHE.exists():
        return json.loads(CACHE.read_text(encoding="utf-8"))
    recs = []
    for site, d in _dirs():
        intr, views, _ = tri.load_views(str(d))
        clicks = json.loads((d / "mv_clicks.json").read_text(encoding="utf-8"))
        g = json.loads((d / "gt.json").read_text(encoding="utf-8"))
        gt = g.get("gt_mm", {})
        # the two cohorts store the scoring differently: the laboratory sessions carry a list of
        # etiolated petiole ids (and 4 of 20 plants carry none at all), the greenhouse sessions a
        # {id: bool} map. set() on the map would mark every petiole etiolated.
        raw = g.get("etiolated")
        if isinstance(raw, dict):
            etio, scored = {k for k, v in raw.items() if v}, set(raw)
        elif isinstance(raw, list):
            etio, scored = set(raw), set(gt)
        else:
            etio, scored = set(), set()
        for pid in sorted(clicks, key=int):
            if pid not in gt:
                continue
            cr = [tuple(x) if x else None for x in clicks[pid]["crown"]]
            ju = [tuple(x) if x else None for x in clicks[pid]["junction"]]
            r = vs.length_ci(cr, ju, intr, views, set(vs._obs_pool(cr, ju)), n=N_MC)
            if r["L"] is None or not r["std_mm"]:
                continue
            recs.append({"site": site, "plant": d.name, "pid": pid, "gt": float(gt[pid]),
                         "L": r["L"], "sd": r["std_mm"], "ci": r["p95_mm"],
                         "etio": pid in etio, "scored": pid in scored})
        print("  %-18s %2d petioles" % (d.name, len(clicks)), flush=True)
    CACHE.write_text(json.dumps(recs, indent=1), encoding="utf-8")
    return recs


def c_of(rs):
    """Fitted inflation factor, and a robust counterpart insensitive to the tail."""
    z = np.array([(r["L"] - r["gt"]) / r["sd"] for r in rs])
    sd = float(z.std(ddof=1))
    mad = float(1.4826 * np.median(np.abs(z - np.median(z))))
    return sd, mad, float(np.median(z)), len(z), z


def row(name, rs):
    if len(rs) < 5:
        print("   %-34s n=%-4d (too few)" % (name, len(rs)))
        return
    sd, mad, med, n, _ = c_of(rs)
    print("   %-34s n=%-4d c = %5.2f   robust c = %4.2f   median z = %+5.2f" % (name, n, sd, mad, med))


def main():
    recs = build()
    lab = [r for r in recs if r["site"] == "lab"]
    gh = [r for r in recs if r["site"] == "greenhouse"]

    print("\nthe published factor is fitted on the laboratory cohort alone")
    row("laboratory (as published)", lab)
    row("greenhouse", gh)
    row("both cohorts pooled", recs)

    print("\nby etiolation, within the laboratory")
    row("normal petioles only", [r for r in lab if r["scored"] and not r["etio"]])
    row("etiolated petioles only", [r for r in lab if r["scored"] and r["etio"]])

    print("\nby etiolation, greenhouse")
    row("normal petioles only", [r for r in gh if r["scored"] and not r["etio"]])
    row("etiolated petioles only", [r for r in gh if r["scored"] and r["etio"]])

    print("\nis the factor made by the tail? laboratory, trimmed by |z|")
    sd, mad, med, n, z = c_of(lab)
    order = np.argsort(-np.abs(z))
    for k in (1, 2, 3, 5, 8):
        keep = [lab[i] for i in range(len(lab)) if i not in set(order[:k].tolist())]
        s2, m2, _, n2, _ = c_of(keep)
        print("   drop the %d largest |z|          n=%-4d c = %5.2f   robust c = %4.2f"
              % (k, n2, s2, m2))

    print("\nby predicted interval, laboratory")
    row("interval <= 5 mm (the criterion)", [r for r in lab if r["ci"] <= 5])
    row("interval > 5 mm", [r for r in lab if r["ci"] > 5])

    print("\nthe largest standardized residuals, laboratory")
    for i in order[:5]:
        r = lab[i]
        print("   %-9s p%-3s z = %+6.2f   err %+7.1f mm   sigma %5.2f   interval %5.1f   %s"
              % (r["plant"], r["pid"], z[i], r["L"] - r["gt"], r["sd"], r["ci"],
                 "etiolated" if r["etio"] else "normal"))


if __name__ == "__main__":
    main()
