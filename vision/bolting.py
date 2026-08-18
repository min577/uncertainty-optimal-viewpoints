"""Growing-point ELONGATION / bolting detection for rosette leafy greens (bok choy).

Thesis pivot (2026-06-22): instead of fragile per-leaf 3D tracking (blocked by multi-view
fusion smear), measure ONE robust signal at the growing point — its vertical elongation.

A vegetative rosette is flat: its centre (the meristem / youngest leaves) sits at about the
same height as the surrounding canopy. When it BOLTS (transitions to flowering) the growing
point shoots UP — a stalk rises from the centre. So:

    bolting_index = (top of the central column)  −  (canopy height)

computed from robust percentiles (resistant to the fused-cloud smear that sinks per-leaf
segmentation). Vegetative → ≈0; bolting → large positive, growing as the stalk extends.
Tracked across sessions it gives a bolting/elongation trajectory — an early, agronomically
critical signal that ties to the advisor's growth→environment-control goal.

Pure numpy. Works on a base-frame point cloud (z = up).
"""
from __future__ import annotations

import numpy as np


def growing_point_elongation(cents: np.ndarray, *, center_frac: float = 0.30,
                             top_pct: float = 92.0, base_pct: float = 8.0,
                             canopy_pct: float = 60.0,
                             center_xy: list | None = None) -> dict:
    """Robust growing-point elongation from a base-frame plant cloud (z up).

    Locate the rosette centre, split into a CENTRAL COLUMN (within center_frac of the plant's
    XY radius) and the OUTER CANOPY. Then:
      center_top   = top_pct percentile z of the central column,
      canopy_level = canopy_pct percentile z of the outer canopy,
      bolting_index_mm = center_top − canopy_level   (how far the centre rises above canopy),
      center_height_mm = (top_pct − base_pct) z-extent of the central column.
    Percentiles (not max/min) make these robust to smear/outliers.

    center_xy: the rosette centre [x,y] in mm. If given (e.g. from infer_growing_point's
    occlusion-tolerant leaf-axis convergence), it is used instead of the crude XY median —
    more robust when the canopy is asymmetric / the centre is occluded.
    """
    c = np.asarray(cents, dtype=float)
    if len(c) < 20:
        return {"ok": False, "reason": "too_few_points", "n": int(len(c))}
    cxy = (np.asarray(center_xy[:2], dtype=float) if center_xy is not None
           else np.median(c[:, :2], axis=0))
    d = np.linalg.norm(c[:, :2] - cxy, axis=1)
    r_plant = float(np.percentile(d, 95)) or 1.0
    central = c[d <= center_frac * r_plant]
    outer = c[d > center_frac * r_plant]
    if len(central) < 10 or len(outer) < 10:
        return {"ok": False, "reason": "split_too_small",
                "n_central": int(len(central)), "n_outer": int(len(outer))}
    center_top = float(np.percentile(central[:, 2], top_pct))
    center_base = float(np.percentile(central[:, 2], base_pct))
    canopy_level = float(np.percentile(outer[:, 2], canopy_pct))
    canopy_top = float(np.percentile(outer[:, 2], top_pct))
    return {
        "ok": True,
        "center_xy_mm": [round(float(cxy[0]), 1), round(float(cxy[1]), 1)],
        "center_source": "convergence" if center_xy is not None else "xy_median",
        "plant_radius_mm": round(r_plant, 1),
        "bolting_index_mm": round(center_top - canopy_level, 1),   # centre above canopy
        "center_top_z_mm": round(center_top, 1),                   # absolute base z of the apex
        "center_above_canopytop_mm": round(center_top - canopy_top, 1),
        "center_height_mm": round(center_top - center_base, 1),    # central column z-extent
        "canopy_level_mm": round(canopy_level, 1),
        "n_central": int(len(central)), "n_outer": int(len(outer)),
    }


def apex_extension(cents: np.ndarray, *, voxel_mm: float = 5.0, k: int = 8,
                   max_edge_mult: float = 3.0) -> dict:
    """Growing-point elongation for STEM / branching crops (apple shoots, flower stems,
    strawberry runners): the dominant DISTAL APEX extension — the stem-crop analog of the
    rosette bolting index. Reuses the skeleton geodesic field: apex = the node farthest
    (geodesically) from the root. Returns apex geodesic distance from root (≈ shoot length)
    + apex height above root; both rise as the shoot extends.

    (Use this where the growing point is a distal apex; use growing_point_elongation for a
    rosette centre meristem like bok choy.)
    """
    from vision.skeleton import build_graph, geodesic_field, root_node
    c = np.asarray(cents, dtype=float)
    if len(c) < 20:
        return {"ok": False, "reason": "too_few_points", "n": int(len(c))}
    adj = build_graph(c, k=k, max_edge_mm=max_edge_mult * voxel_mm)
    root = root_node(c)
    f = geodesic_field(adj, root)
    fin = np.isfinite(f)
    if fin.sum() < 10:
        return {"ok": False, "reason": "disconnected"}
    apex = int(np.argmax(np.where(fin, f, -np.inf)))
    return {"ok": True,
            "apex_geodesic_mm": round(float(f[apex]), 1),         # shoot-length proxy
            "apex_height_mm": round(float(c[apex, 2] - c[root, 2]), 1),
            "apex_xyz_mm": [round(float(x), 1) for x in c[apex]],
            "root_xyz_mm": [round(float(x), 1) for x in c[root]]}


def infer_growing_point(cents: np.ndarray, organs: list | None = None, *,
                        voxel_mm: float = 5.0, min_persistence_mm: float = 10.0,
                        min_leaves: int = 3, min_pts: int = 6) -> dict:
    """Localize the growing point (rosette centre / crown) as the CONVERGENCE of the visible
    leaf axes — "spokes → hub". Each leaf's PCA major axis is a line through the plant; their
    least-squares intersection = the growing point, recoverable even when the centre itself is
    OCCLUDED (extrapolated from the outer leaves). Falls back to the XY-robust centroid when
    too few leaves converge.

    STANDARD geometric tool (radial/skeleton convergence; cite, not claimed as novelty) — used
    here as a robust, occlusion-tolerant localizer for the measurement pipeline.

    Returns {ok, xyz_mm, n_leaves, method, residual_mm}. residual_mm = mean perpendicular
    distance of the solution to the leaf lines (LOW = lines genuinely converge → trustworthy;
    HIGH = leaves don't point at a common centre → fall back / low confidence).
    """
    c = np.asarray(cents, dtype=float)
    centroid = np.median(c, axis=0) if len(c) else np.zeros(3)
    if organs is None:
        from vision.skeleton import segment_organs
        labels, _ = segment_organs(c, voxel_mm=voxel_mm, min_persistence_mm=min_persistence_mm)
        organs = [c[labels == cid] for cid in sorted(set(labels.tolist()) - {-1})]
    organs = [np.asarray(P, float) for P in organs if len(P) >= min_pts]

    if len(organs) < min_leaves:
        return {"ok": True, "xyz_mm": [round(float(v), 1) for v in centroid],
                "n_leaves": len(organs), "method": "centroid_fallback", "residual_mm": None}

    # each leaf → a line (its centroid, PCA major axis); intersect them in least squares
    A = np.zeros((3, 3)); b = np.zeros(3); lines = []
    for P in organs:
        ctr = P.mean(axis=0)
        _, _, vt = np.linalg.svd(P - ctr, full_matrices=False)
        d = vt[0] / (np.linalg.norm(vt[0]) + 1e-9)
        M = np.eye(3) - np.outer(d, d)              # projector ⊥ to the leaf axis
        A += M; b += M @ ctr; lines.append((ctr, d))
    try:
        x = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return {"ok": True, "xyz_mm": [round(float(v), 1) for v in centroid],
                "n_leaves": len(organs), "method": "centroid_fallback_singular", "residual_mm": None}
    res = float(np.mean([np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (x - ctr))
                         for ctr, d in lines]))
    return {"ok": True, "xyz_mm": [round(float(v), 1) for v in x], "n_leaves": len(organs),
            "method": "leaf_axis_convergence", "residual_mm": round(res, 1)}


def bolting_trajectory(metrics_by_session: list[dict]) -> dict:
    """Given per-session growing_point_elongation() results (time-ordered), return the
    bolting-index trajectory + per-step deltas."""
    idx = [m.get("bolting_index_mm") for m in metrics_by_session if m.get("ok")]
    return {"bolting_index_mm": idx,
            "delta_mm": [round(b - a, 1) for a, b in zip(idx, idx[1:])] if len(idx) > 1 else [],
            "n_sessions": len(idx)}


def detect_bolting_onset(indices: list[float], *, baseline_n: int = 1,
                         noise_std_mm: float = 12.0, k: float = 3.0) -> dict:
    """Flag the first session whose bolting index rises more than k·noise_std above the
    vegetative BASELINE (mean of the first `baseline_n` sessions). Because the absolute
    index carries a smear-dependent offset that is consistent across sessions, onset is
    judged on the RISE from baseline, not the absolute value.

    `noise_std_mm` = the index variability among vegetative captures (calibrate it from a
    few non-bolting sessions of the same plant/rig). Returns onset session index or None.
    """
    if len(indices) < baseline_n + 1:
        return {"onset": None, "rise_mm": [], "threshold_mm": None, "baseline_mm": None}
    base = float(np.mean(indices[:baseline_n]))
    thr = k * noise_std_mm
    rise = [round(x - base, 1) for x in indices]
    onset = next((i for i in range(baseline_n, len(indices)) if indices[i] - base > thr), None)
    return {"onset": onset, "baseline_mm": round(base, 1), "threshold_mm": round(thr, 1),
            "rise_mm": rise, "bolting": onset is not None}
