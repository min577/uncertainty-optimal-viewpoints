"""Supplementary greenhouse gallery — one representative view per greenhouse plant (p1..p15),
labelled with plant id, #petioles, GT length range, stage, and #etiolated. Reads the clean
labeling sessions data/greenhouse_v1 + greenhouse_p2..p15 and data/greenhouse_results.csv.

Run:  .venv/Scripts/python.exe -m vision.greenhouse_gallery
"""
from __future__ import annotations
import csv
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vision import figstyle

ABL = Path("data/ablation")
GH = Path("data")
OUT = ABL / "greenhouse_gallery.png"


def _sessions():
    """(plant_tag, session_dir) in order p1..p15."""
    out = [("p1", GH / "greenhouse_v1")]
    for i in range(2, 16):
        out.append((f"p{i}", GH / f"greenhouse_p{i}"))
    return [(t, d) for t, d in out if (d / "images").exists()]


def _meta():
    """plant -> dict(n, lo, hi, stage, n_eti) from greenhouse_results.csv."""
    by = defaultdict(list)
    for r in csv.DictReader(open(GH / "greenhouse_results.csv", encoding="utf-8")):
        by[r["plant"]].append(r)
    meta = {}
    for p, rs in by.items():
        gts = [float(r["gt_mm"]) for r in rs]
        meta[p] = dict(n=len(rs), lo=min(gts), hi=max(gts), stage=rs[0]["stage"],
                       n_eti=sum(1 for r in rs if r["label"] == "etiolated"))
    return meta


def build():
    figstyle.apply(base=12)
    sess = _sessions(); meta = _meta()
    cols = 4; rows = int(np.ceil(len(sess) / cols))   # 4 wide, as in the laboratory gallery
    # Identical panel geometry to plant_gallery (3.0 x 2.7 in per plant) so the photographs
    # in the two stacked blocks come out the same size and the same shape.
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 2.7 * rows))
    axes = np.array(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")
    for k, (tag, d) in enumerate(sess):
        imgs = sorted((d / "images").glob("*.png"))
        # Prefer a slightly downward-tilted camera of the sweep, as the laboratory gallery does: a fixed
        # middle index lands on whatever the path happened to reach, often a steep top-down
        # frame in which the petioles are foreshortened.
        pick = imgs[min(len(imgs) - 1, 15)]
        tfp = d / "transforms.json"
        if tfp.exists():
            try:
                fr = json.loads(tfp.read_text(encoding="utf-8"))["frames"]
                i = min(range(len(fr)),
                        key=lambda k: abs(abs(float(np.array(fr[k]["transform_matrix"])[2][2])) - 0.35))
                cand = d / fr[i]["file_path"]
                if not cand.exists():
                    cand = d / "images" / Path(fr[i]["file_path"]).name
                if cand.exists():
                    pick = cand
            except Exception:                       # malformed poses: keep the fixed frame
                pass
        im = cv2.imread(str(pick))
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        ax = axes[k]; ax.imshow(rgb); ax.axis("off")
        m = meta.get(tag, {})
        stg = {"seedling": "seedling", "vegetative": "veg.", "early-flowering": "flowering"}.get(
            m.get("stage", ""), m.get("stage", ""))
        # Identify the plant only; the numbers live in the supplementary table.
        cap = "Plant " + tag.lstrip("pP")          # session tags are p1..p15
        ax.set_title(cap, fontsize=10.5, pad=3)
    # no in-figure title: the supplementary caption names the cohort
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(str(OUT), bbox_inches="tight", dpi=300)   # Elsevier: halftones need >= 300 dpi
    fig.savefig(str(OUT.with_suffix(".pdf")), bbox_inches="tight"); plt.close(fig)
    print(f"wrote {OUT} | {len(sess)} plants")


if __name__ == "__main__":
    build()
