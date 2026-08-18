"""Build a YOLO-pose keypoint dataset by GEOMETRY-PROPAGATING the sparse multi-view clicks.

We already triangulated each petiole's crown/junction(/tip) 3D from the manual clicks and we
know every camera pose. So we PROJECT those 3D endpoints into EVERY view -> dense per-view
keypoint labels from just a few clicks. Visibility: v=2 if the point was actually clicked in
that view (visible), v=1 if it only projects in-frame (occluded-but-labelled), v=0 if it
falls outside the image. Bounding box = span of the endpoints + margin.

Output: <out>/images, <out>/labels (YOLO-pose txt), data.yaml, and _viz/ overlays for QC.
Split is BY PLANT (no view leakage between train/val).

Run:  .venv/Scripts/python.exe -m vision.make_dataset [--tip] [--val-frac 0.15]
"""
from __future__ import annotations
import argparse, json, random, shutil, sys
from pathlib import Path
import numpy as np
import cv2

from vision import triangulate as tri

ABL = Path("data/ablation")
OUT = Path(r"C:/Users/admin/Desktop/robot/model_dataset")

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _project(P, R, t, intr):
    Xc = np.asarray(R, float).T @ (np.asarray(P, float) - np.asarray(t, float))
    if Xc[2] <= 1e-6:
        return None
    return np.array([intr["ppx"] + intr["fx"] * Xc[0] / Xc[2],
                     intr["ppy"] + intr["fy"] * Xc[1] / Xc[2]])


def _sessions():
    # snapshots only (each plant is snapshotted to data/ablation/plantNN); gsplat_export is the
    # live buffer and would DUPLICATE the latest plant + carry mis-clicks, so exclude it.
    return [p for p in sorted(ABL.glob("plant*")) if (p / "mv_clicks.json").exists()]


def build(out, kpts, val_frac, margin, seed, exclude=None, visible_only=False):
    exclude = set(exclude or [])          # {"plantNN:pid", ...} bad petioles to drop
    # visible_only=True: label ONLY clicked/visible endpoints (occluded projections -> v=0), so
    # the model learns to predict keypoints it can actually SEE (trustworthy confidence) instead
    # of confidently hallucinating hidden crowns. Occlusion is handled by moving, not guessing.
    for sub in ("images", "labels", "_viz"):
        d = out / sub
        if d.exists():
            shutil.rmtree(d)                  # wipe dirs+files cleanly (robust to re-runs)
        d.mkdir(parents=True, exist_ok=True)

    K = len(kpts)
    rng = random.Random(seed)
    sessions = _sessions()
    val_plants = set(rng.sample([s.name for s in sessions], max(1, round(len(sessions) * val_frac))))
    stats = {"images": 0, "instances": 0, "kpts_vis": 0, "kpts_occ": 0}
    index = []                       # (image_name, split)

    for sdir in sessions:
        name = sdir.name
        doc = json.loads((sdir / "transforms.json").read_text(encoding="utf-8"))
        intr, views, imgs = tri.load_views(str(sdir))
        clicks = json.loads((sdir / "mv_clicks.json").read_text(encoding="utf-8"))
        split = "val" if name in val_plants else "train"

        # triangulate 3D endpoints per petiole
        pet3d = {}
        for pid in sorted(clicks, key=int):
            p3 = {}
            for k in kpts:
                key = {"crown": "crown", "junction": "junction", "tip": "tip"}[k]
                if key not in clicks[pid]:
                    p3[k] = None; continue
                obs = [tuple(x) if x else None for x in clicks[pid][key]]
                p3[k] = tri.triangulate_point(obs, intr, views)
            pet3d[pid] = p3

        for fi, img_path in enumerate(imgs):
            im = cv2.imread(img_path)
            if im is None:
                continue
            h, w = im.shape[:2]
            lines, viz_pts = [], []
            for pid in sorted(clicks, key=int):
                if f"{name}:{pid}" in exclude:          # dropped in QC
                    continue
                kp = []          # (u, v, vis)
                any_in = False
                for k in kpts:
                    P = pet3d[pid][k]
                    key = {"crown": "crown", "junction": "junction", "tip": "tip"}[k]
                    clicked = (key in clicks[pid] and fi < len(clicks[pid][key])
                               and clicks[pid][key][fi] is not None)
                    if P is None:
                        kp.append((0.0, 0.0, 0)); continue
                    uv = _project(P, views[fi][0], views[fi][1], intr)
                    if uv is None or not (0 <= uv[0] < w and 0 <= uv[1] < h):
                        kp.append((0.0, 0.0, 0)); continue
                    vis = 2 if clicked else (0 if visible_only else 1)
                    if vis == 0:                          # occluded, and we drop occluded labels
                        kp.append((0.0, 0.0, 0)); continue
                    kp.append((float(uv[0]), float(uv[1]), vis)); any_in = True
                if not any_in:
                    continue
                pres = [(u, v) for (u, v, vv) in kp if vv > 0]
                if not pres:
                    continue
                xs = [u for u, v in pres]; ys = [v for u, v in pres]
                x0, x1 = min(xs), max(xs); y0, y1 = min(ys), max(ys)
                mx = max((x1 - x0), (y1 - y0), 30) * margin + 12
                x0 = max(0, x0 - mx); x1 = min(w, x1 + mx)
                y0 = max(0, y0 - mx); y1 = min(h, y1 + mx)
                cx = (x0 + x1) / 2 / w; cy = (y0 + y1) / 2 / h
                bw = (x1 - x0) / w; bh = (y1 - y0) / h
                row = [0, cx, cy, bw, bh]
                for (u, v, vv) in kp:
                    row += [u / w, v / h, vv]
                    if vv == 2:
                        stats["kpts_vis"] += 1
                    elif vv == 1:
                        stats["kpts_occ"] += 1
                lines.append(" ".join(f"{x:.6f}" if isinstance(x, float) else str(x) for x in row))
                stats["instances"] += 1
                viz_pts.append(kp)
            if not lines:
                continue
            stem = f"{name}_{Path(img_path).stem}"
            shutil.copy(img_path, out / "images" / f"{stem}.png")
            (out / "labels" / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
            index.append((f"{stem}.png", split))
            stats["images"] += 1
            if stats["images"] % 40 == 1:          # sample QC overlays
                v = im.copy()
                cols = [(60, 180, 75), (0, 130, 200), (245, 130, 48)]
                for kp in viz_pts:
                    for j, (u, vv_, vis) in enumerate(kp):
                        if vis > 0:
                            cv2.circle(v, (int(u), int(vv_)), 5, cols[j % 3], -1 if vis == 2 else 1)
                cv2.imwrite(str(out / "_viz" / f"{stem}.png"), v)

    # split folders (YOLO expects images/train, images/val)
    for sp in ("train", "val"):
        (out / "images" / sp).mkdir(exist_ok=True)
        (out / "labels" / sp).mkdir(exist_ok=True)
    for img_name, sp in index:
        shutil.move(str(out / "images" / img_name), str(out / "images" / sp / img_name))
        lbl = img_name.replace(".png", ".txt")
        shutil.move(str(out / "labels" / lbl), str(out / "labels" / sp / lbl))

    names = {"crown": 0, "junction": 1, "tip": 2}
    yaml = (f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\n"
            f"kpt_shape: [{K}, 3]\nflip_idx: {list(range(K))}\n"
            f"nc: 1\nnames: [petiole]\n# keypoints order: {kpts}\n")
    (out / "data.yaml").write_text(yaml, encoding="utf-8")

    ntr = sum(1 for _, s in index if s == "train"); nva = len(index) - ntr
    print(f"\n=== DATASET BUILT ({out}) ===")
    print(f"  keypoints: {kpts}  | plants: {len(sessions)} (val plants: {sorted(val_plants)})")
    print(f"  images: {stats['images']} (train {ntr} / val {nva})")
    print(f"  petiole instances: {stats['instances']}")
    print(f"  keypoints labelled: {stats['kpts_vis']} visible + {stats['kpts_occ']} occluded")
    print(f"  QC overlays: {out / '_viz'}  (check these before training)")
    print(f"  data.yaml written → train:  yolo pose train data={out.as_posix()}/data.yaml model=yolov8n-pose.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--tip", action="store_true", help="include tip as a 3rd keypoint")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--margin", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", nargs="*", default=[], help="bad petioles from QC, e.g. plant03:2 plant06:4")
    ap.add_argument("--visible-only", action="store_true",
                    help="label only clicked/visible endpoints (occluded -> v=0)")
    a = ap.parse_args()
    kpts = ["crown", "junction"] + (["tip"] if a.tip else [])
    build(Path(a.out), kpts, a.val_frac, a.margin, a.seed, exclude=a.exclude,
          visible_only=a.visible_only)
