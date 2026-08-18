"""Curation aid for the qualitative detection plate (Fig. 8).

Scans every laboratory and greenhouse session, finds each one's best frame with the same
scoring `fig_detection` uses, and adds a BACKGROUND-CLEANLINESS measure, so plants can be
chosen for a tidy backdrop and a full canopy rather than by eye.

Background score: Laplacian variance in the border ring of the crop that would actually be
shown. A plain wall or floor is smooth (low); shelving, cabling and equipment are busy (high).

Run:  .venv/Scripts/python.exe -m vision.pick_detection_frames
"""
from __future__ import annotations
from pathlib import Path

import cv2
import numpy as np

from vision import triangulate as tri
from vision.fig_detection import MODEL, PROBE, _frame_score, _crop_box
import auto_measure as am

ABL = Path("data/ablation")
DATA = Path("data")


def _bg_busyness(im, box, ring=0.22):
    """Texture energy in the outer ring of the crop — high means a cluttered backdrop."""
    x0, y0, x1, y1 = box
    crop = im[y0:y1, x0:x1]
    if crop.size == 0:
        return 999.0
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    mask = np.ones((h, w), bool)
    mask[int(h * ring):int(h * (1 - ring)), int(w * ring):int(w * (1 - ring))] = False
    lap = cv2.Laplacian(g, cv2.CV_64F, ksize=3)
    return float(np.var(lap[mask]))


def scan(sessions):
    rows = []
    for sess in sessions:
        try:
            intr, views, imgs = tri.load_views(str(sess))
        except Exception as e:                                    # noqa: BLE001
            print(f"  !! {sess.name}: {e}")
            continue
        probe = [imgs[i] for i in PROBE if i < len(imgs)]
        if not probe:
            continue
        per = am.detect_frames(MODEL, probe, conf=0.3)
        im0 = cv2.imread(probe[0])
        H, W = im0.shape[:2]
        best, best_s, best_d = None, -9e9, None
        for i, insts in enumerate(per):
            s, d = _frame_score(insts, W, H)
            if s > best_s:
                best, best_s, best_d = i, s, d
        if best is None or best_s < 0:
            continue
        im = cv2.imread(probe[best])
        pts = [p for d in per[best] for p in (d["crown"], d["junc"])]
        bg = _bg_busyness(im, _crop_box(pts, W, H))
        rows.append(dict(sess=sess.name, frame=PROBE[best], n=best_d["n"],
                         deg=best_d["deg"], score=best_s,
                         upright=best_d["upright"], centred=best_d["centred"], bg=bg))
    return rows


def main():
    lab = sorted(ABL.glob("plant*"))
    gh = sorted(DATA.glob("greenhouse_*"))
    gh = [g for g in gh if g.is_dir() and (g / "mv_clicks.json").exists()]
    for title, sessions in (("LABORATORY", lab), ("GREENHOUSE", gh)):
        rows = scan(sessions)
        # want: many petioles, upright side view, CLEAN background (low bg)
        rows.sort(key=lambda r: (-r["deg"] * 2.0 - r["bg"] / 400.0
                                 + r["n"] * 0.35 + r["upright"]), reverse=True)
        print(f"\n===== {title} — best first (no degenerate pairs, full canopy, clean backdrop) =====")
        print(f"  {'session':22} {'frame':>5} {'pairs':>5} {'bad':>4} {'upright':>7} "
              f"{'centred':>7} {'bg':>7}")
        for r in rows[:10]:
            print(f"  {r['sess']:22} {r['frame']:5d} {r['n']:5d} {r['deg']:4d} "
                  f"{r['upright']:7.2f} {r['centred']:7.2f} {r['bg']:7.0f}")


if __name__ == "__main__":
    main()
