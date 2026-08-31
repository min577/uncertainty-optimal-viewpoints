# -*- coding: utf-8 -*-
"""Rebuild data/ablation/_results_combined.csv, the pooled per-petiole result table.

The file had previously been merged by hand, with two consequences for its greenhouse half:
n_pool was filled with the sweep length (31) for every petiole instead of the observation-pool
size, and ci_full_mm was left empty. Both are recomputed here from the capture sessions. The
Monte-Carlo interval is seeded (view_selection.length_ci, seed=0), so the table is reproducible.

Sources
    laboratory  data/ablation/_results.csv        (already carries both columns correctly)
    greenhouse  data/greenhouse_results.csv       (measured / caliper / etiolation / stage)
                data/greenhouse_v1, greenhouse_p2..p15   (clicks and poses)

Run:  .venv/Scripts/python.exe -m vision.build_combined --check    # compare, write nothing
      .venv/Scripts/python.exe -m vision.build_combined            # rebuild in place
"""
from __future__ import annotations
import csv, io, json, sys
from pathlib import Path

from vision import triangulate as tri
from vision import view_selection as vs

ABL = Path("data/ablation")
OUT = ABL / "_results_combined.csv"
LAB = ABL / "_results.csv"
GH = Path("data/greenhouse_results.csv")
N_MC = 300
FIELDS = ["plant", "petiole", "gt_mm", "L_full_mm", "err_mm", "ci_full_mm", "n_pool",
          "etiolated", "site", "stage"]

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _session(tag: str) -> Path:
    """gh_p1 -> data/greenhouse_v1;  gh_pN -> data/greenhouse_pN."""
    n = tag.split("_")[-1]
    return Path("data/greenhouse_v1") if n == "p1" else Path("data") / ("greenhouse_" + n)


def _geometry(tag: str) -> dict[str, tuple[int, float | None]]:
    """petiole id -> (observation-pool size, full-pool 95% interval in mm)."""
    d = _session(tag)
    intr, views, _ = tri.load_views(str(d))
    clicks = json.loads((d / "mv_clicks.json").read_text(encoding="utf-8"))
    out = {}
    for pid, c in clicks.items():
        cr = [tuple(x) if x else None for x in c["crown"]]
        ju = [tuple(x) if x else None for x in c["junction"]]
        pool = vs._obs_pool(cr, ju)
        r = vs.evaluate(cr, ju, intr, views, set(pool), gt_mm=None, n=N_MC)
        out[pid] = (len(pool), r["p95_mm"] if r["L"] is not None else None)
    return out


def build() -> list[dict]:
    rows = []
    for r in csv.DictReader(io.open(LAB, encoding="utf-8")):
        rows.append({**r, "site": "lab", "stage": ""})

    gh = list(csv.DictReader(io.open(GH, encoding="utf-8")))
    geo: dict[str, dict] = {}
    for r in gh:
        tag = "gh_" + r["plant"]
        if tag not in geo:
            geo[tag] = _geometry(tag)
            print("  %-8s %2d petioles" % (tag, len(geo[tag])), flush=True)
        pool, ci = geo[tag].get(r["petiole"], (None, None))
        gt, meas = float(r["gt_mm"]), float(r["measured_mm"])
        rows.append({
            "plant": tag, "petiole": r["petiole"], "gt_mm": r["gt_mm"],
            "L_full_mm": r["measured_mm"], "err_mm": "%.4f" % (meas - gt),
            "ci_full_mm": "" if ci is None else repr(ci),
            "n_pool": "" if pool is None else str(pool),
            "etiolated": str(r["label"] == "etiolated"),
            "site": "greenhouse", "stage": r["stage"],
        })
    return rows


def check(rows: list[dict]) -> bool:
    """Every column except the two being corrected must be unchanged."""
    old = list(csv.DictReader(io.open(OUT, encoding="utf-8")))
    if len(old) != len(rows):
        print("ROW COUNT CHANGED: %d -> %d" % (len(old), len(rows)))
        return False
    frozen = [f for f in FIELDS if f not in ("n_pool", "ci_full_mm")]
    bad = 0
    for a, b in zip(old, rows):
        for f in frozen:
            if a[f] != b[f]:
                if bad < 5:
                    print("  DIFF %s/%s  %s: %r -> %r" % (a["plant"], a["petiole"], f, a[f], b[f]))
                bad += 1
        # the laboratory half must not move at all
        if a["site"] == "lab":
            for f in ("n_pool", "ci_full_mm"):
                if a[f] != b[f]:
                    print("  LAB CHANGED %s/%s %s: %r -> %r"
                          % (a["plant"], a["petiole"], f, a[f], b[f]))
                    bad += 1
    print("frozen columns: %s" % ("IDENTICAL" if bad == 0 else "%d differences" % bad))
    ch = [(a, b) for a, b in zip(old, rows)
          if a["site"] == "greenhouse" and (a["n_pool"] != b["n_pool"] or a["ci_full_mm"] != b["ci_full_mm"])]
    print("greenhouse rows corrected: %d of %d"
          % (len(ch), sum(1 for r in rows if r["site"] == "greenhouse")))
    for a, b in ch[:3]:
        print("  %s/%s  n_pool %s -> %s   ci_full_mm %r -> %.2f"
              % (a["plant"], a["petiole"], a["n_pool"], b["n_pool"], a["ci_full_mm"],
                 float(b["ci_full_mm"])))
    return bad == 0


def main():
    rows = build()
    ok = check(rows)
    if "--check" in sys.argv:
        print("\n--check: nothing written")
        return
    if not ok:
        print("\nREFUSING TO WRITE: a frozen column changed")
        return
    with io.open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print("\nwrote %s (%d rows)" % (OUT, len(rows)))


if __name__ == "__main__":
    main()
