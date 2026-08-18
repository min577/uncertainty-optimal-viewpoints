"""Operational growth-signal layer: turn captured sessions into a bolting time-series.

Per session we compute the growing-point elongation (vision/bolting.py) once and CACHE it
(growth.json in the session dir) so a multi-week series is cheap to re-plot. Given a plant's
ordered sessions we produce the bolting-index trajectory + onset flag + a figure — so the
weekly natural-bolting experiment just needs captures; the curve builds itself.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from vision.bolting import (detect_bolting_onset, growing_point_elongation,
                            infer_growing_point)
from vision.session_io import load_session


def session_bolting(session_dir, *, use_cache: bool = True, **load_kw) -> dict:
    """Bolting metrics for ONE session (cached to <session>/growth.json)."""
    sd = Path(session_dir)
    cache = sd / "growth.json"
    if use_cache and cache.exists():
        try:
            return json.loads(cache.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass
    S = load_session(sd, **load_kw)
    # occlusion-tolerant rosette centre via leaf-axis convergence (reuses the session's
    # already-segmented organs — cheap), fall back to XY-median inside the metric if absent
    gp = infer_growing_point(S["cents"], organs=S.get("organs"))
    cxy = gp["xyz_mm"][:2] if gp.get("ok") and gp.get("method") != "centroid_fallback" else None
    m = growing_point_elongation(S["cents"], center_xy=cxy)
    m["growing_point"] = gp
    m["session_dir"] = str(sd)
    m["n_frames"] = S["n_frames"]
    if use_cache and m.get("ok"):
        try:
            cache.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    return m


def _sessions_for_label(plant_label: str) -> list[Path]:
    root = Path(__file__).resolve().parent.parent / "data" / "sessions" / plant_label
    return sorted([p for p in root.glob("*_d435") if (p / "transforms.json").exists()])


def bolting_series(session_dirs=None, *, plant_label: str | None = None,
                   labels: list[str] | None = None, noise_std_mm: float = 7.0,
                   baseline_n: int = 1, out_png: str | None = None, **load_kw) -> dict:
    """Bolting trajectory + onset over a list of session dirs (or all sessions of a
    plant_label, time-ordered). Optionally saves a figure. Returns indices/onset/metrics."""
    if session_dirs is None:
        if not plant_label:
            raise ValueError("pass session_dirs or plant_label")
        session_dirs = _sessions_for_label(plant_label)
    dirs = [Path(d) for d in session_dirs]
    labels = labels or [d.parent.name if d.parent.name not in ("sessions",) else d.name for d in dirs]
    metrics = [session_bolting(d, **load_kw) for d in dirs]
    idx = [m.get("bolting_index_mm") for m in metrics]
    onset = detect_bolting_onset(idx, baseline_n=baseline_n, noise_std_mm=noise_std_mm)

    if out_png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        base = onset.get("baseline_mm") or (idx[0] if idx else 0)
        thr = base + (onset.get("threshold_mm") or 0)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(range(len(idx)), idx, "o-", lw=2, ms=8, label="bolting index")
        ax.axhline(thr, ls="--", c="red", label=f"onset threshold (+{onset.get('threshold_mm')}mm)")
        if onset.get("onset") is not None:
            o = onset["onset"]
            ax.scatter([o], [idx[o]], s=220, facecolors="none", edgecolors="red", lw=2.5, zorder=5)
            ax.annotate("BOLTING\nonset", (o, idx[o]), textcoords="offset points",
                        xytext=(8, 12), color="red", fontweight="bold")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_ylabel("growing-point elongation index (mm)")
        ax.set_xlabel("session")
        ax.set_title("Growing-point bolting trajectory")
        ax.legend(); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(out_png, dpi=120)

    return {"labels": labels, "indices": idx, "onset": onset, "metrics": metrics}


def apex_growth(plant_label: str) -> dict:
    """Proprioceptive growth trajectory from the constant-depth growing-point LOCK log
    (data/sessions/<label>/apex_log.json). Returns the apex height (base z) over time +
    per-step growth Δ (vertical and 3D). Robust: measured from the robot's FK at an
    identically-servoed pose, so the constant hand-eye error cancels in the Δ."""
    root = Path(__file__).resolve().parent.parent / "data" / "sessions"
    safe = "".join(ch for ch in plant_label if ch.isalnum() or ch in "_-가-힣")[:40] or "plant"
    f = root / safe / "apex_log.json"
    if not f.exists():
        return {"ok": False, "reason": "no_apex_log", "path": str(f)}
    data = json.loads(f.read_text(encoding="utf-8"))
    locks = data.get("locks", [])
    P = [np.asarray(l["apex_base_xyz_mm"], float) for l in locks if l.get("apex_base_xyz_mm")]
    ts = [l.get("timestamp") for l in locks]
    height = [round(float(p[2]), 1) for p in P]                  # base z = height
    d_height = [round(float(b[2] - a[2]), 1) for a, b in zip(P, P[1:])]
    d_3d = [round(float(np.linalg.norm(b - a)), 1) for a, b in zip(P, P[1:])]
    return {"ok": True, "plant_label": safe, "n_locks": len(P), "timestamps": ts,
            "apex_height_mm": height, "dz_mm": d_height, "d3d_mm": d_3d,
            "total_height_gain_mm": round(float(P[-1][2] - P[0][2]), 1) if len(P) > 1 else 0.0}


def _compare_stats(measured: list, gt: list) -> dict:
    """Per-method accuracy/precision of a HEIGHT series vs a known-height GT, on the
    baseline-subtracted Δ (absolute offset cancels). GT all-equal (static) → rmse==noise
    std == the NOISE FLOOR; GT varying → rmse/R²/slope == accuracy."""
    m = np.asarray(measured, float); g = np.asarray(gt, float)
    n = min(len(m), len(g))
    m, g = m[:n], g[:n]
    if n < 2:
        return {"n": n, "ok": False}
    dm = m - m[0]; dg = g - g[0]
    err = dm - dg
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    noise = float(np.std(err))
    out = {"n": int(n), "ok": True, "rmse_mm": round(rmse, 2), "bias_mm": round(bias, 2),
           "noise_std_mm": round(noise, 2), "measured_dz_mm": [round(float(x), 1) for x in dm],
           "gt_dz_mm": [round(float(x), 1) for x in dg]}
    if np.ptp(dg) > 1e-6:                                   # GT varies → accuracy stats
        slope, intercept = np.polyfit(dg, dm, 1)
        ss_res = float(np.sum((dm - (slope * dg + intercept)) ** 2))
        ss_tot = float(np.sum((dm - np.mean(dm)) ** 2)) or 1e-9
        out.update({"slope": round(float(slope), 3), "r2": round(1 - ss_res / ss_tot, 4),
                    "mode": "accuracy"})
    else:
        out["mode"] = "noise_floor"                          # static: rmse == noise floor
    return out


def rod_compare(plant_label: str, gt_heights_mm: list, *, out_png: str | None = None) -> dict:
    """Quantitatively compare the two growing-point height measurements against a known
    green-rod GT (heights in CAPTURE ORDER, mm):
      method (1) CLOUD  — each session's infer_growing_point z (multi-view fused cloud)
      method (2) PROPRIOCEPTIVE — each lock's apex_base z (robot FK at the constant-depth lock)
    Same rod, same order: step i = lock i (apex_log) + dome-export i (session). Reports each
    method's noise floor / RMSE / R² / bias vs GT → decides if (2) beats (1) (the practical gate).
    """
    # method (2): proprioceptive locks
    ag = apex_growth(plant_label)
    z2 = ag.get("apex_height_mm", []) if ag.get("ok") else []
    # method (1): cloud sessions (infer_growing_point z, from growth.json)
    z1 = []
    for sd in _sessions_for_label(plant_label):
        m = session_bolting(sd)
        if m.get("center_top_z_mm") is not None:        # apex top z of the central column
            z1.append(float(m["center_top_z_mm"]))
    s1 = _compare_stats(z1, gt_heights_mm)
    s2 = _compare_stats(z2, gt_heights_mm)

    if out_png and s1.get("ok") and s2.get("ok"):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 6))
        lo = min(s1["gt_dz_mm"] + s1["measured_dz_mm"] + s2["measured_dz_mm"] + [0])
        hi = max(s1["gt_dz_mm"] + s1["measured_dz_mm"] + s2["measured_dz_mm"] + [1])
        ax.plot([lo, hi], [lo, hi], "k--", alpha=0.5, label="ideal (y=x)")
        ax.plot(s1["gt_dz_mm"], s1["measured_dz_mm"], "o-", label=f"(1) cloud  RMSE={s1['rmse_mm']}mm")
        ax.plot(s2["gt_dz_mm"], s2["measured_dz_mm"], "s-", label=f"(2) robot  RMSE={s2['rmse_mm']}mm")
        ax.set_xlabel("true rod Δheight (mm)"); ax.set_ylabel("measured Δheight (mm)")
        ax.set_title(f"Rod test — {plant_label}"); ax.legend(); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(out_png, dpi=120)

    winner = None
    if s1.get("ok") and s2.get("ok"):
        winner = "proprioceptive(2)" if s2["rmse_mm"] < s1["rmse_mm"] else "cloud(1)"
    return {"plant_label": plant_label, "gt_heights_mm": list(gt_heights_mm),
            "cloud_1": s1, "proprioceptive_2": s2, "winner_lower_rmse": winner}


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 4 and sys.argv[1] == "rod":
        import json as _j
        gts = [float(x) for x in sys.argv[3].split(",")]
        r = rod_compare(sys.argv[2], gts, out_png=f"data/_rodtest_{sys.argv[2]}.png")
        print(_j.dumps(r, ensure_ascii=False, indent=2))
        sys.exit(0)
    if len(sys.argv) >= 3 and sys.argv[1] == "apex":
        import json as _j
        print(_j.dumps(apex_growth(sys.argv[2]), ensure_ascii=False, indent=2))
        sys.exit(0)
    if len(sys.argv) >= 2:
        r = bolting_series(plant_label=sys.argv[1], out_png=f"data/_bolting_{sys.argv[1]}.png")
        print("indices:", r["indices"])
        print("onset:", r["onset"])
    else:
        print("usage: python -m vision.growth_signal <plant_label>")
