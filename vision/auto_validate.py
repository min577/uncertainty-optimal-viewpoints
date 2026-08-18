"""EXPERIMENT B — full-automation validation.

Runs the END-TO-END AUTONOMOUS pipeline (v3 keypoint detection -> multi-view association ->
depth-free triangulation, NO manual clicks) on every captured plant, then compares the
auto-measured petiole lengths to (a) the caliper ground truth and (b) the manual-click
measurement. Auto petioles are matched to the labelled ones by nearest crown 3D position.

Answers the Q1 question "does it work fully automatically, not just semi-automatically?":
 - detection/match rate  = labelled petioles the auto pipeline recovered
 - auto-vs-caliper MAE/r  = end-to-end autonomous accuracy
 - auto-vs-manual MAE     = error added by automatic detection alone (isolates it from geometry)
 - auto vs labelled count = over/under-segmentation

Run:  .venv/Scripts/python.exe -m vision.auto_validate [--match-mm 40]
"""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

from scipy.optimize import linear_sum_assignment

from vision import triangulate as tri
from vision import figstyle
import auto_measure as am

ABL = Path("data/ablation")
MODEL = am.DEFAULT_MODEL          # overridden by --model

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _auto_petioles(session, conf=0.25):
    intr, views, imgs = tri.load_views(session)
    per = am.detect_frames(MODEL, imgs, conf=conf)
    tracks = am.merge_tracks(am.associate(per, intr, views), intr, views)
    res = am.measure_tracks(tracks, intr, views, click_px=1.0, pose_mm=3.0, pose_deg=1.0, n=300)
    out = []
    for r in res:
        if r.get("ok") and r.get("petiole_len_mm", 0) >= am.MIN_LEN_MM:
            out.append({"len": r["petiole_len_mm"], "crown": np.array(r["p_crown_mm"], float),
                        "junc": np.array(r["p_junction_mm"], float)})
    return out, intr, views


def main(match_mm, conf=0.25):
    rows = []
    plant_counts = []
    for pdir in sorted(ABL.glob("plant*")):
        if not (pdir / "mv_clicks.json").exists():
            continue
        clicks = json.loads((pdir / "mv_clicks.json").read_text(encoding="utf-8"))
        gt = json.loads((pdir / "gt.json").read_text(encoding="utf-8")).get("gt_mm", {})
        auto, intr, views = _auto_petioles(str(pdir), conf=conf)
        # collect this plant's labelled petioles (junction 3D = discriminative identity;
        # crowns are ~coincident at the shared base so they cannot separate petioles)
        labeled = []
        for pid in sorted(clicks, key=int):
            if pid not in gt:
                continue
            cr = [tuple(x) if x else None for x in clicks[pid]["crown"]]
            ju = [tuple(x) if x else None for x in clicks[pid]["junction"]]
            Pc = tri.triangulate_point(cr, intr, views)
            Pj = tri.triangulate_point(ju, intr, views)
            man_len = float(np.linalg.norm(Pj - Pc)) if (Pc is not None and Pj is not None) else None
            labeled.append({"pid": pid, "Pj": Pj, "man_len": man_len, "gt": float(gt[pid])})
        # GLOBAL-OPTIMAL (Hungarian) labelled<->auto assignment by junction 3D, gated at
        # match_mm — avoids the greedy "a neighbour steals my auto petiole" false miss.
        assign = {}
        if labeled and auto:
            BIG = 1e6
            C = np.full((len(labeled), len(auto)), BIG)
            for li, L in enumerate(labeled):
                if L["Pj"] is None:
                    continue
                for ai, a in enumerate(auto):
                    d = float(np.linalg.norm(a["junc"] - L["Pj"]))
                    if d <= match_mm:
                        C[li, ai] = d
            for li, ai in zip(*linear_sum_assignment(C)):
                if C[li, ai] <= match_mm:
                    assign[li] = (int(ai), float(C[li, ai]))
        for li, L in enumerate(labeled):
            ai, dist = assign.get(li, (None, None))
            rows.append({"plant": pdir.name, "pid": L["pid"], "gt": L["gt"],
                         "manual_len": L["man_len"], "matched": ai is not None,
                         "auto_len": auto[ai]["len"] if ai is not None else None,
                         "match_dist_mm": round(dist, 1) if ai is not None else None})
        plant_counts.append({"plant": pdir.name, "n_gt": len(labeled), "n_auto": len(auto)})

    # ---- aggregate ----
    m = [r for r in rows if r["matched"] and r["auto_len"] is not None and r["gt"]]
    det = 100.0 * len(m) / len(rows) if rows else 0.0
    gtv = np.array([r["gt"] for r in m]); av = np.array([r["auto_len"] for r in m])
    mae_c = float(np.mean(np.abs(av - gtv))) if m else float("nan")
    r_c = float(np.corrcoef(gtv, av)[0, 1]) if len(m) > 2 else float("nan")
    mm = [r for r in m if r["manual_len"]]
    mae_m = float(np.mean([abs(r["auto_len"] - r["manual_len"]) for r in mm])) if mm else float("nan")
    tot_gt = sum(c["n_gt"] for c in plant_counts); tot_auto = sum(c["n_auto"] for c in plant_counts)

    print(f"\n=== EXPERIMENT B: FULL-AUTOMATION VALIDATION (model {Path(MODEL).name}) ===")
    print(f"  plants {len(plant_counts)} | labelled petioles {len(rows)} | auto-detected {tot_auto}")
    print(f"  detection/match rate : {det:.0f}%  ({len(m)}/{len(rows)} labelled petioles recovered)")
    print(f"  auto vs CALIPER      : MAE {mae_c:.1f} mm | r {r_c:.3f}   (end-to-end autonomous)")
    print(f"  auto vs MANUAL click : MAE {mae_m:.1f} mm   (error from auto DETECTION alone)")
    print(f"  segmentation         : {tot_auto} auto vs {tot_gt} labelled "
          f"({'over' if tot_auto > tot_gt else 'under'}-segment ratio {tot_auto/max(tot_gt,1):.2f})")

    ABL.joinpath("_auto_validate.json").write_text(json.dumps(
        {"model": Path(MODEL).name, "n_plants": len(plant_counts), "n_labelled": len(rows),
         "detection_rate_pct": round(det, 1), "auto_vs_caliper_mae_mm": round(mae_c, 2),
         "auto_vs_caliper_r": round(r_c, 3), "auto_vs_manual_mae_mm": round(mae_m, 2),
         "n_auto": tot_auto, "n_gt": tot_gt}, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(ABL / "_auto_validate.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    _figure(m)
    print("wrote auto_vs_caliper.png (+ .pdf), _auto_validate.csv/json")


def _figure(m):
    if len(m) < 3:
        print("  (too few matched petioles for a figure)"); return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figstyle.apply(base=15)
        gtv = np.array([r["gt"] for r in m]); av = np.array([r["auto_len"] for r in m])
        mae = float(np.mean(np.abs(av - gtv))); rr = float(np.corrcoef(gtv, av)[0, 1])
        fig, ax = plt.subplots(figsize=(4.9, 4.9))
        lim = [0, max(gtv.max(), av.max()) * 1.1]
        ax.plot(lim, lim, ls=(0, (4, 3)), color="#8a8a8a", lw=1.1)
        ax.scatter(gtv, av, s=46, facecolor=figstyle.NAVY, edgecolor="white", linewidth=0.7, zorder=3)
        ax.set_xlabel("Caliper reference (mm)"); ax.set_ylabel("Automatic measurement (mm)")
        ax.set_title("Fully-automatic petiole length")
        ax.text(0.04, 0.96, f"$n$ = {len(m)}\n$r$ = {rr:.3f}\nMAE = {mae:.1f} mm",
                transform=ax.transAxes, va="top", fontsize=12.5,
                bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#c9c9c9", lw=0.8))
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
        fig.tight_layout(); fig.savefig(str(ABL / "auto_vs_caliper.png"))
        fig.savefig(str(ABL / "auto_vs_caliper.pdf")); plt.close(fig)
    except Exception as e:  # noqa: BLE001
        import traceback; traceback.print_exc(); print("figure skipped:", e)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--match-mm", type=float, default=40.0)
    ap.add_argument("--conf", type=float, default=0.25, help="detection confidence threshold")
    ap.add_argument("--model", default=None, help="path to a retrained .pt (default: v3.pt)")
    a = ap.parse_args()
    if a.model:
        MODEL = a.model
    main(a.match_mm, conf=a.conf)
