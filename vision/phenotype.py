"""Offline 3D reconstruction + leaf phenotyping from multi-view RGBD capture.

Consumes the per-view (depth, tcp_at_capture, intrinsics) produced by
`scan_object_multiview` and fuses them into a single robot-base-frame point
cloud, isolates the target plant, then estimates leaf-level metrics
(엽장 leaf length / 엽폭 leaf width / 잎 수 leaf count).

Pure numpy — no open3d / scipy / sklearn. The whole thing is headless-testable
with a synthetic cloud (see the round-trip + synthetic-leaves tests).

Pipeline
--------
1. deproject each view's z16 depth → camera-frame points (mm), using intrinsics
2. transform camera → robot base frame via the eye-in-hand transform (handeye.py)
3. fuse all views, crop to a sphere around the target (isolate the plant)
4. RANSAC-remove the dominant near-horizontal plane (table / pot rim)
5. voxel downsample → one centroid per occupied voxel
6. 26-connectivity connected components over occupied voxels → leaf clusters
7. per-cluster PCA → length / width / thickness extents

⚠️ Accuracy caveat: the eye-in-hand calibration is COARSE (see handeye.py), so
absolute sizes carry tens-of-mm error and views do NOT align perfectly (there is
no ICP refinement here). Treat the numbers as quantitative *estimates* — most
useful for tracking change over time, not as certified measurements. Leaves that
physically touch in 3D will merge into one cluster.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from .handeye import HandEyeConfig, load_handeye_config, rpy_deg_to_R


# --------------------------------------------------------- view → base transform

def tcp_to_base_cam_transform(tcp, cfg: HandEyeConfig) -> tuple[np.ndarray, np.ndarray]:
    """(R_base_cam 3x3, t_base_cam 3) mapping a camera-frame point (mm) to base (mm).

    Derived to be exactly consistent with handeye.camera_xyz_to_base:
        p_base = tcp_pos + R_tcp_base @ (R_cam_to_tcp @ p_cam_mm - offset)
               = (R_tcp_base @ R_cam_to_tcp) @ p_cam_mm + (tcp_pos - R_tcp_base @ offset)
    """
    tcp = np.asarray(tcp, dtype=float)
    R_tcp_base = rpy_deg_to_R(tcp[3], tcp[4], tcp[5])
    R_base_cam = R_tcp_base @ cfg.R_cam_to_tcp
    t_base_cam = tcp[:3] - R_tcp_base @ cfg.cam_to_gripper_offset_tcp
    return R_base_cam, t_base_cam


def project_base_to_pixel(base_xyz_mm, tcp, intr: dict, cfg: HandEyeConfig):
    """Project a robot base-frame point (mm) into the camera image at pose `tcp`.

    Inverse of `deproject_to_camera_mm` + the eye-in-hand transform. Returns
    (u, v, z_mm) or None if the point is behind the camera. Used for closed-loop
    visual tracking: where do we EXPECT the target to appear in this view?
    """
    R, t = tcp_to_base_cam_transform(tcp, cfg)
    p_cam = R.T @ (np.asarray(base_xyz_mm, dtype=float) - t)   # base→camera (mm)
    z = float(p_cam[2])
    if z <= 1e-3:
        return None
    u = float(intr["ppx"] + p_cam[0] / z * float(intr["fx"]))
    v = float(intr["ppy"] + p_cam[1] / z * float(intr["fy"]))
    return u, v, z


def deproject_to_camera_mm(depth_raw, intr: dict, stride: int = 2,
                           z_near_mm: float = 70.0, z_far_mm: float = 600.0) -> np.ndarray:
    """Deproject a z16 depth image to camera-frame points in mm.

    `depth_raw` is HxW uint16 in raw sensor units; meters = raw * depth_scale.
    Returns Nx3 (camera optical frame: +Z forward, +X right, +Y down), filtered
    to a valid depth band. `stride` subsamples pixels for speed.
    """
    fx = float(intr["fx"]); fy = float(intr["fy"])
    ppx = float(intr["ppx"]); ppy = float(intr["ppy"])
    ds = float(intr.get("depth_scale", 0.001) or 0.001)
    d = np.asarray(depth_raw)
    h, w = d.shape
    vs = np.arange(0, h, stride)
    us = np.arange(0, w, stride)
    uu, vv = np.meshgrid(us, vs)
    z_mm = d[vv, uu].astype(float) * ds * 1000.0
    valid = (z_mm > z_near_mm) & (z_mm < z_far_mm)
    if not np.any(valid):
        return np.zeros((0, 3))
    z = z_mm[valid]
    u = uu[valid].astype(float)
    v = vv[valid].astype(float)
    x = (u - ppx) * z / fx
    y = (v - ppy) * z / fy
    return np.column_stack([x, y, z])


def fuse_views(views: list[dict], cfg: HandEyeConfig | None = None,
               stride: int = 2) -> np.ndarray:
    """Fuse per-view RGBD into one base-frame cloud (Nx3 mm).

    Each view dict needs: `depth` (HxW z16), `intrinsics` (dict), `tcp`
    ([x,y,z,rx,ry,rz] at capture). Views missing any are skipped.
    """
    if cfg is None:
        cfg = load_handeye_config()
    clouds: list[np.ndarray] = []
    for vw in views:
        intr = vw.get("intrinsics")
        depth = vw.get("depth")
        tcp = vw.get("tcp")
        if intr is None or depth is None or tcp is None:
            continue
        pc = deproject_to_camera_mm(depth, intr, stride=vw.get("stride", stride))
        if pc.shape[0] == 0:
            continue
        R, t = tcp_to_base_cam_transform(tcp, cfg)
        clouds.append(pc @ R.T + t)
    if not clouds:
        return np.zeros((0, 3))
    return np.concatenate(clouds, axis=0)


# ------------------------------------------------------------------- cloud ops

def crop_sphere(pts: np.ndarray, center, radius_mm: float) -> np.ndarray:
    if pts.shape[0] == 0:
        return pts
    c = np.asarray(center, dtype=float)
    return pts[np.linalg.norm(pts - c, axis=1) <= radius_mm]


def voxel_downsample(pts: np.ndarray, voxel_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """One centroid per occupied voxel. Returns (centroids Nx3, int voxel keys Nx3)."""
    if pts.shape[0] == 0:
        return pts, np.zeros((0, 3), dtype=np.int64)
    keys = np.floor(pts / voxel_mm).astype(np.int64)
    order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    ks = keys[order]
    ps = pts[order]
    diff = np.any(ks[1:] != ks[:-1], axis=1)
    bnd = np.concatenate([[0], np.nonzero(diff)[0] + 1, [len(ks)]])
    cents = np.empty((len(bnd) - 1, 3))
    ukeys = np.empty((len(bnd) - 1, 3), dtype=np.int64)
    for i in range(len(bnd) - 1):
        s, e = bnd[i], bnd[i + 1]
        cents[i] = ps[s:e].mean(axis=0)
        ukeys[i] = ks[s]
    return cents, ukeys


def remove_dominant_plane(pts: np.ndarray, dist_mm: float = 6.0, iters: int = 250,
                          min_frac: float = 0.20, max_tilt_deg: float = 35.0,
                          floor_z: float | None = None,
                          seed: int = 12345) -> tuple[np.ndarray, int]:
    """RANSAC out the largest near-horizontal plane (table / pot rim).

    Only removes a plane that (a) is big enough (`min_frac` of points), (b) is
    roughly horizontal (normal within `max_tilt_deg` of vertical), and (c) sits
    clearly below the plant: if `floor_z` is given the plane's mean height must be
    below it (so flat foliage near the plant center is NEVER mistaken for ground);
    otherwise it must sit in the lower third of the cloud. Returns (kept_pts,
    removed_count); no-op if no qualifying plane is found. Deterministic via `seed`.
    """
    n = pts.shape[0]
    if n < 50:
        return pts, 0
    rng = np.random.default_rng(seed)
    best_inl = None
    best_nrm = None
    for _ in range(iters):
        idx = rng.choice(n, 3, replace=False)
        p0, p1, p2 = pts[idx]
        nrm = np.cross(p1 - p0, p2 - p0)
        nn = np.linalg.norm(nrm)
        if nn < 1e-6:
            continue
        nrm = nrm / nn
        inl = np.abs((pts - p0) @ nrm) < dist_mm
        if best_inl is None or inl.sum() > best_inl.sum():
            best_inl = inl
            best_nrm = nrm
    if best_inl is None:
        return pts, 0
    tilt = np.degrees(np.arccos(min(1.0, abs(float(best_nrm[2])))))
    plane_mean_z = float(pts[best_inl, 2].mean())
    z_limit = floor_z if floor_z is not None else float(np.percentile(pts[:, 2], 33))
    big_enough = best_inl.sum() / n >= min_frac
    horizontal = tilt <= max_tilt_deg
    below_plant = plane_mean_z < z_limit
    if big_enough and horizontal and below_plant:
        return pts[~best_inl], int(best_inl.sum())
    return pts, 0


def cluster_voxels(ukeys: np.ndarray, min_voxels: int = 12) -> np.ndarray:
    """26-connectivity connected components over occupied voxel keys.

    Returns a label per voxel; components smaller than `min_voxels` are noise
    (label -1). Labels are assigned 0,1,2,... in discovery order.
    """
    n = len(ukeys)
    labels = np.full(n, -1, dtype=np.int64)
    if n == 0:
        return labels
    key_to_idx = {(int(k[0]), int(k[1]), int(k[2])): i for i, k in enumerate(ukeys)}
    offsets = [(dx, dy, dz)
               for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
               if not (dx == 0 and dy == 0 and dz == 0)]
    visited = np.zeros(n, dtype=bool)
    cid = 0
    for start in range(n):
        if visited[start]:
            continue
        q = deque([start])
        visited[start] = True
        comp = [start]
        while q:
            cur = q.popleft()
            ck = ukeys[cur]
            for dx, dy, dz in offsets:
                nk = (int(ck[0]) + dx, int(ck[1]) + dy, int(ck[2]) + dz)
                j = key_to_idx.get(nk)
                if j is not None and not visited[j]:
                    visited[j] = True
                    q.append(j)
                    comp.append(j)
        if len(comp) >= min_voxels:
            for j in comp:
                labels[j] = cid
            cid += 1
    return labels


def cluster_pca_dims(cluster_pts: np.ndarray) -> dict[str, Any]:
    """PCA extents of one cluster: length (1st axis) ≥ width (2nd) ≥ thickness (3rd)."""
    c = cluster_pts.mean(axis=0)
    X = cluster_pts - c
    # principal axes via SVD; columns of Vt.T are axes, ordered by singular value
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    proj = X @ Vt.T
    ext = proj.max(axis=0) - proj.min(axis=0)
    return {
        "length_mm": round(float(ext[0]), 1),
        "width_mm": round(float(ext[1]), 1),
        "thickness_mm": round(float(ext[2]), 1),
        "centroid_base_mm": [round(float(v), 1) for v in c],
        "n_voxels": int(cluster_pts.shape[0]),
    }


# --------------------------------------------------------------- orchestrator

def phenotype(views: list[dict], target_base_xyz_mm, cfg: HandEyeConfig | None = None, *,
              crop_radius_mm: float = 150.0, voxel_mm: float = 4.0,
              leaf_min_voxels: int = 12, remove_ground: bool = True,
              stride: int = 2) -> dict[str, Any]:
    """Fuse → crop → de-ground → voxelize → cluster → measure.

    Returns a JSON-friendly dict of plant- and leaf-level metrics. The fused
    voxel centroids and their cluster labels are attached under the private
    `_cloud` / `_labels` keys for preview rendering / .ply export by the caller.
    """
    if cfg is None:
        cfg = load_handeye_config()
    fused = fuse_views(views, cfg, stride=stride)
    cropped = crop_sphere(fused, target_base_xyz_mm, crop_radius_mm)
    removed_plane = 0
    if remove_ground and cropped.shape[0] > 0:
        # A plane is only "ground" if it sits clearly below the plant center —
        # protects flat leaves near the target from being culled.
        floor_z = float(target_base_xyz_mm[2]) - 0.35 * crop_radius_mm
        cropped, removed_plane = remove_dominant_plane(cropped, floor_z=floor_z)
    cents, ukeys = voxel_downsample(cropped, voxel_mm)
    labels = (cluster_voxels(ukeys, min_voxels=leaf_min_voxels)
              if cents.shape[0] else np.zeros((0,), dtype=np.int64))

    leaves: list[dict[str, Any]] = []
    n_clusters = int(labels.max() + 1) if labels.size and labels.max() >= 0 else 0
    for cid in range(n_clusters):
        cl = cents[labels == cid]
        if cl.shape[0] == 0:
            continue
        m = cluster_pca_dims(cl)
        m["leaf_index"] = cid
        leaves.append(m)
    leaves.sort(key=lambda d: d["length_mm"] * d["width_mm"], reverse=True)

    plant: dict[str, Any] = {}
    plant_pts = cents[labels >= 0] if cents.shape[0] else cents
    if plant_pts.shape[0]:
        mn = plant_pts.min(axis=0)
        mx = plant_pts.max(axis=0)
        plant = {
            "height_mm": round(float(mx[2] - mn[2]), 1),
            "canopy_width_mm": round(float(mx[0] - mn[0]), 1),
            "canopy_depth_mm": round(float(mx[1] - mn[1]), 1),
            "bbox_min_mm": [round(float(v), 1) for v in mn],
            "bbox_max_mm": [round(float(v), 1) for v in mx],
        }

    return {
        "ok": True,
        "n_views_used": sum(1 for v in views
                            if v.get("depth") is not None and v.get("intrinsics") is not None
                            and v.get("tcp") is not None),
        "points_raw": int(fused.shape[0]),
        "points_cropped": int(cropped.shape[0]),
        "points_plane_removed": int(removed_plane),
        "voxels": int(cents.shape[0]),
        "voxel_mm": voxel_mm,
        "crop_radius_mm": crop_radius_mm,
        "leaf_count": len(leaves),
        "leaves": leaves,
        "plant": plant,
        "_cloud": cents,
        "_labels": labels,
    }


def phenotype_single_view(depth_raw, intr: dict, box=None, *, voxel_mm: float = 3.0,
                          leaf_min_voxels: int = 12, depth_band_mm: float = 140.0,
                          z_near_mm: float = 70.0, z_far_mm: float = 600.0,
                          stride: int = 2) -> dict[str, Any]:
    """Leaf metrics from ONE RGBD view in the CAMERA frame — NO multi-view fusion and
    NO hand-eye transform, so it carries no calibration error (the depth sensor is
    factory-calibrated). Deproject the plant region (YOLO box) to metric camera-frame
    points, drop the far background board with a near-depth band, voxelize → cluster →
    per-leaf PCA. Same return shape as `phenotype`. Measures only the leaves visible
    from this one side; best for repeatable growth tracking from a fixed servo pose."""
    fx = float(intr["fx"]); fy = float(intr["fy"])
    ppx = float(intr["ppx"]); ppy = float(intr["ppy"])
    ds = float(intr.get("depth_scale", 0.001) or 0.001)
    d = np.asarray(depth_raw); h, w = d.shape
    if box is not None:
        x1 = max(0, int(box[0])); y1 = max(0, int(box[1]))
        x2 = min(w, int(box[2])); y2 = min(h, int(box[3]))
    else:
        x1, y1, x2, y2 = 0, 0, w, h
    if x2 <= x1 or y2 <= y1:
        return {"ok": False, "error": "empty region", "leaf_count": 0, "leaves": [], "plant": {}}
    us = np.arange(x1, x2, stride); vs = np.arange(y1, y2, stride)
    uu, vv = np.meshgrid(us, vs)
    z_mm = d[vv, uu].astype(float) * ds * 1000.0
    valid = (z_mm > z_near_mm) & (z_mm < z_far_mm)
    if not np.any(valid):
        return {"ok": False, "error": "no valid depth in plant region",
                "leaf_count": 0, "leaves": [], "plant": {}}
    z = z_mm[valid]; u = uu[valid].astype(float); v = vv[valid].astype(float)
    # drop the far background board: keep the NEAR surface (the plant) within a band
    z_ref = float(np.percentile(z, 25.0))
    near = z <= (z_ref + depth_band_mm)
    z = z[near]; u = u[near]; v = v[near]
    if z.shape[0] == 0:
        return {"ok": False, "error": "no near-surface points",
                "leaf_count": 0, "leaves": [], "plant": {}}
    x = (u - ppx) * z / fx
    y = (v - ppy) * z / fy
    pts = np.column_stack([x, y, z])
    cents, ukeys = voxel_downsample(pts, voxel_mm)
    labels = (cluster_voxels(ukeys, min_voxels=leaf_min_voxels)
              if cents.shape[0] else np.zeros((0,), dtype=np.int64))
    leaves: list[dict[str, Any]] = []
    n_clusters = int(labels.max() + 1) if labels.size and labels.max() >= 0 else 0
    for cid in range(n_clusters):
        cl = cents[labels == cid]
        if cl.shape[0] == 0:
            continue
        m = cluster_pca_dims(cl); m["leaf_index"] = cid; leaves.append(m)
    leaves.sort(key=lambda dd: dd["length_mm"] * dd["width_mm"], reverse=True)
    plant: dict[str, Any] = {}
    pp = cents[labels >= 0] if cents.shape[0] else cents
    if pp.shape[0]:
        mn = pp.min(axis=0); mx = pp.max(axis=0)
        plant = {"height_mm": round(float(mx[1] - mn[1]), 1),    # camera +Y is down
                 "canopy_width_mm": round(float(mx[0] - mn[0]), 1),
                 "depth_mm": round(float(mx[2] - mn[2]), 1),
                 "distance_mm": round(float(np.median(pp[:, 2])), 1)}
    return {"ok": True, "n_views_used": 1, "points_raw": int(pts.shape[0]),
            "points_cropped": int(pts.shape[0]), "points_plane_removed": 0,
            "voxels": int(cents.shape[0]), "voxel_mm": voxel_mm,
            "leaf_count": len(leaves), "leaves": leaves, "plant": plant,
            "_cloud": cents, "_labels": labels}
