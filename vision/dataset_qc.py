"""Per-PETIOLE QC sheets for the auto-propagated dataset.

Because every label comes from one triangulated 3D endpoint set, quality is a PER-PETIOLE
property, not per-image: if a petiole's 3D is good its labels are good in ALL views; if bad,
they're wrong in ALL views. So we review ~35 petioles, not 189 images. For each petiole this
makes one montage (4 spread views with crown/junction/tip drawn) named with its triangulation
RESIDUAL (higher = more suspect). Review worst-first; list the bad ones and exclude them.

Run:  .venv/Scripts/python.exe -m vision.dataset_qc
Then: .venv/Scripts/python.exe -m vision.make_dataset --tip --exclude plant03:2 plant06:4
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import cv2

from vision import triangulate as tri

ABL = Path("data/ablation")
QC = Path(r"C:/Users/admin/Desktop/robot/model_dataset/_qc")
COLS = {"crown": (60, 180, 75), "junction": (200, 130, 0), "tip": (48, 130, 245)}

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _project(P, R, t, intr):
    Xc = np.asarray(R, float).T @ (np.asarray(P, float) - np.asarray(t, float))
    if Xc[2] <= 1e-6:
        return None
    return (intr["ppx"] + intr["fx"] * Xc[0] / Xc[2], intr["ppy"] + intr["fy"] * Xc[1] / Xc[2])


def _sessions():
    return [p for p in sorted(ABL.glob("plant*")) if (p / "mv_clicks.json").exists()]


def main():
    QC.mkdir(parents=True, exist_ok=True)
    for f in QC.glob("*.png"):
        f.unlink()
    summary = []
    for sdir in _sessions():
        name = sdir.name
        intr, views, imgs = tri.load_views(str(sdir))
        clicks = json.loads((sdir / "mv_clicks.json").read_text(encoding="utf-8"))
        for pid in sorted(clicks, key=int):
            ends, resid = {}, 0.0
            for k in ("crown", "junction", "tip"):
                if k not in clicks[pid]:
                    ends[k] = None; continue
                obs = [tuple(x) if x else None for x in clicks[pid][k]]
                P = tri.triangulate_point(obs, intr, views)
                ends[k] = P
                if P is not None and k in ("crown", "junction"):
                    rr = tri.ray_residuals_mm(P, obs, intr, views)
                    if isinstance(rr, dict):
                        val = rr.get("p95_mm", rr.get("mean_mm", 0))
                    elif isinstance(rr, (list, tuple, np.ndarray)):
                        vals = [float(x) for x in np.ravel(rr) if x is not None and np.isfinite(x)]
                        val = max(vals) if vals else 0.0
                    else:
                        val = float(rr)
                    resid = max(resid, float(val))
            # pick 4 spread views where crown was clicked (else any)
            cl = [i for i in range(len(views)) if i < len(clicks[pid].get("crown", []))
                  and clicks[pid]["crown"][i] is not None]
            pool = cl if len(cl) >= 2 else list(range(len(views)))
            pick = [pool[int(round(x))] for x in np.linspace(0, len(pool) - 1, min(4, len(pool)))]
            tiles = []
            for vi in pick:
                im = cv2.imread(imgs[vi])
                if im is None:
                    continue
                for k, P in ends.items():
                    if P is None:
                        continue
                    uv = _project(P, views[vi][0], views[vi][1], intr)
                    if uv is None:
                        continue
                    clicked = (vi < len(clicks[pid].get(k, [])) and clicks[pid][k][vi] is not None)
                    cv2.circle(im, (int(uv[0]), int(uv[1])), 8, COLS[k], -1 if clicked else 2)
                tiles.append(cv2.resize(im, (400, 225)))
            if not tiles:
                continue
            sheet = np.hstack(tiles)
            cv2.putText(sheet, f"{name} petiole {pid}  resid={resid:.0f}mm  (filled=clicked/visible)",
                        (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.imwrite(str(QC / f"resid{resid:05.0f}_{name}_p{pid}.png"), sheet)
            summary.append((resid, name, pid))

    summary.sort(reverse=True)
    print(f"\n=== PER-PETIOLE QC SHEETS -> {QC} ===")
    print(f"  {len(summary)} petioles. Review worst-first (filename starts with residual).")
    print(f"  {'residual':>9}  petiole")
    for resid, name, pid in summary[:12]:
        print(f"  {resid:8.0f}mm  {name} p{pid}")
    print(f"  ... (see folder). Legend: green=crown, blue=junction, orange=tip.")
    print("  Bad = a keypoint sits on the WRONG spot in MOST tiles (its 3D is off).")
    print("  Then exclude: make_dataset --exclude plantNN:pid ...")


if __name__ == "__main__":
    main()
