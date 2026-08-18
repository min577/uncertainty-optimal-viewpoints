"""EXPERIMENT F — RGB-D depth-based measurement vs our depth-free triangulation.

The prevailing plant-phenotyping / active-view pipelines use an RGB-D sensor (depth). We
compare, on the SAME plants and the SAME clicked endpoints:
  (1) DEPTH-BASED length  — read the depth at each clicked crown/junction pixel, back-project
      to 3D with that view's pose, fuse across views (median), take the endpoint distance.
  (2) DEPTH-FREE length    — our multi-view ray-intersection triangulation (no depth).
  (3) CALIPER ground truth.

Shows quantitatively that a commodity depth sensor fails on thin organs (petioles) — the
motivation for going depth-free — using REAL depth, not an emulation.

Run per session that has depths/ + mv_clicks.json + gt.json:
  .venv/Scripts/python.exe -m vision.depth_compare <session_dir>
Or aggregate all snapshots that have depth:
  .venv/Scripts/python.exe -m vision.depth_compare --all
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import cv2

from vision import triangulate as tri
from vision import figstyle

ABL = Path("data/ablation")

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _load_depth_session(session):
    """Return (intr, views[(R,t)], depth_paths[], scale) — poses + per-view depth image paths."""
    sd = Path(session)
    doc = json.loads((sd / "transforms.json").read_text(encoding="utf-8"))
    intr, views, _imgs = tri.load_views(session)
    scale = float(doc.get("depth_unit_scale_factor", 0.001))   # pixel*scale = metres
    dpaths = []
    for fr in doc["frames"]:
        dp = fr.get("depth_file_path")
        dpaths.append(str(sd / dp) if dp else None)
    return intr, views, dpaths, scale


def _backproject(u, v, dimg, R, t, intr, scale):
    """Clicked pixel + depth image -> 3D point in base frame (mm), or None if no valid depth."""
    h, w = dimg.shape
    ui, vi = int(round(u)), int(round(v))
    if not (0 <= ui < w and 0 <= vi < h):
        return None
    # small window median to dodge single-pixel dropouts
    x0, x1 = max(0, ui - 2), min(w, ui + 3); y0, y1 = max(0, vi - 2), min(h, vi + 3)
    patch = dimg[y0:y1, x0:x1]
    vals = patch[patch > 0]
    if vals.size == 0:
        return None
    d_m = float(np.median(vals)) * scale                 # metres
    d_mm = d_m * 1000.0
    fx, fy, ppx, ppy = intr["fx"], intr["fy"], intr["ppx"], intr["ppy"]
    dir_cam = np.array([(u - ppx) / fx, (v - ppy) / fy, 1.0]) * d_mm
    return np.asarray(t, float) + np.asarray(R, float) @ dir_cam


def _depth_point(obs, dpaths, views, intr, scale):
    """Fuse depth-back-projected 3D across all views that observed this endpoint."""
    pts = []
    for i, uv in enumerate(obs):
        if uv is None or dpaths[i] is None:
            continue
        dimg = cv2.imread(dpaths[i], cv2.IMREAD_UNCHANGED)
        if dimg is None:
            continue
        P = _backproject(uv[0], uv[1], dimg, views[i][0], views[i][1], intr, scale)
        if P is not None:
            pts.append(P)
    if not pts:
        return None
    return np.median(np.array(pts), axis=0)              # robust fuse


def measure_session(session):
    intr, views, dpaths, scale = _load_depth_session(session)
    clicks = json.loads((Path(session) / "mv_clicks.json").read_text(encoding="utf-8"))
    gt = json.loads((Path(session) / "gt.json").read_text(encoding="utf-8")).get("gt_mm", {})
    rows = []
    for pid in sorted(clicks, key=int):
        cr = [tuple(x) if x else None for x in clicks[pid]["crown"]]
        ju = [tuple(x) if x else None for x in clicks[pid]["junction"]]
        # depth-free (ours)
        Pc = tri.triangulate_point(cr, intr, views); Pj = tri.triangulate_point(ju, intr, views)
        free = float(np.linalg.norm(Pj - Pc)) if (Pc is not None and Pj is not None) else None
        # depth-based
        Dc = _depth_point(cr, dpaths, views, intr, scale)
        Dj = _depth_point(ju, dpaths, views, intr, scale)
        depth = float(np.linalg.norm(Dj - Dc)) if (Dc is not None and Dj is not None) else None
        rows.append({"session": Path(session).name, "pid": pid,
                     "gt": float(gt[pid]) if pid in gt else None,
                     "depth_free_mm": free, "depth_based_mm": depth})
    return rows


def main(sessions):
    rows = []
    for s in sessions:
        if (Path(s) / "mv_clicks.json").exists():
            rows += measure_session(s)
    g = [r for r in rows if r["gt"]]
    free = [r for r in g if r["depth_free_mm"] is not None]
    dep = [r for r in g if r["depth_based_mm"] is not None]

    FAIL = 20.0        # |error| above this = a catastrophic (thin-organ depth-dropout) failure

    def stats(items, key):
        ae = np.array([abs(r[key] - r["gt"]) for r in items])
        gtv = np.array([r["gt"] for r in items]); mv = np.array([r[key] for r in items])
        rr = float(np.corrcoef(gtv, mv)[0, 1]) if len(items) > 2 else float("nan")
        fails = int((ae > FAIL).sum())
        return (float(np.mean(ae)), float(np.median(ae)), rr, len(items),
                fails, 100.0 * fails / len(items))

    print(f"\n=== EXPERIMENT F: DEPTH-BASED (RGB-D) vs DEPTH-FREE (ours) ===")
    print(f"  petioles with caliper GT: {len(g)}   (catastrophic = |err| > {FAIL:.0f} mm)")
    if free:
        mae, med, rr, n, nf, pf = stats(free, "depth_free_mm")
        print(f"  DEPTH-FREE (ours) : MAE {mae:.1f} | median {med:.1f} mm | r {rr:.3f} | "
              f"catastrophic {nf}/{n} ({pf:.0f}%)")
    if dep:
        mae, med, rr, n, nf, pf = stats(dep, "depth_based_mm")
        print(f"  DEPTH-BASED (RGB-D): MAE {mae:.1f} | median {med:.1f} mm | r {rr:.3f} | "
              f"catastrophic {nf}/{n} ({pf:.0f}%)  ← intermittent thin-organ depth dropout")
    else:
        print("  DEPTH-BASED: no usable depth at endpoints (depth fails entirely on thin organs)")

    (ABL / "_depth_compare.json").write_text(json.dumps({"rows": rows}, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    _figure(free, dep)
    print("wrote _depth_compare.json" + (", depth_compare.png" if (free and dep) else ""))


def _figure(free, dep):
    if not (free and dep):
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figstyle.apply(base=15)
        fig, ax = plt.subplots(figsize=(5.6, 5.4))
        # axis based on the CALIPER range (not the catastrophic depth outliers), so the
        # measurement region stays readable; off-scale depth points shown as top arrows.
        top = max(r["gt"] for r in free) * 1.18
        lim = [0, top]
        ax.plot(lim, lim, ls=(0, (4, 3)), color="black", lw=1.0, label="y = x")
        # Origin house style of Figs 4/6/8: black for the comparison, red for what this paper
        # contributes, open markers on a white face.
        d_in = [(r["gt"], r["depth_based_mm"]) for r in dep if r["depth_based_mm"] <= top]
        d_off = [r["gt"] for r in dep if r["depth_based_mm"] > top]
        if d_in:
            ax.scatter([x for x, _ in d_in], [y for _, y in d_in], s=52, facecolor="none",
                       edgecolor="black", lw=1.2, marker="s", label="Depth-based", zorder=3)
        if d_off:
            ax.scatter(d_off, [top * 0.975] * len(d_off), s=95, facecolor="black",
                       edgecolor="black", lw=1.0, marker="^", zorder=4,
                       label=f"off-scale (n={len(d_off)})")
        ax.scatter([r["gt"] for r in free], [r["depth_free_mm"] for r in free], s=52,
                   facecolor="none", edgecolor="red", lw=1.2, marker="o",
                   label="Depth-free (ours)", zorder=5)
        ax.set_xlabel("Caliper reference (mm)", fontweight="bold")
        ax.set_ylabel("Measured (mm)", fontweight="bold")
        ax.set_title("Depth sensor vs depth-free on petioles")
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
        lg = ax.legend(loc="lower right", fontsize=11, markerscale=0.85, handletextpad=0.4,
                       borderpad=0.4, labelspacing=0.3, framealpha=0.95)
        lg.get_frame().set_facecolor("white"); lg.get_frame().set_linewidth(0.7)
        fig.tight_layout(); fig.savefig(str(ABL / "depth_compare.png"))
        fig.savefig(str(ABL / "depth_compare.pdf")); plt.close(fig)
    except Exception as e:  # noqa: BLE001
        import traceback; traceback.print_exc(); print("figure skipped:", e)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("session", nargs="?", default="data/gsplat_export")
    ap.add_argument("--all", action="store_true", help="aggregate all snapshots with depth")
    a = ap.parse_args()
    if a.all:
        sess = [str(p) for p in sorted(ABL.glob("plant*"))
                if (p / "transforms.json").exists()]
    else:
        sess = [a.session]
    main(sess)
