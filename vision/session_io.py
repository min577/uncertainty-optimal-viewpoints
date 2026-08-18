"""Load a saved capture session into the temporal analysis layer (fully offline).

A "session dir" is what export_gsplat writes under data/sessions/<label>/<stamp>_d435/:
  transforms.json  (nerfstudio poses + intrinsics, one frame per view)
  depths/*.png     (uint16, millimetres)
  images/*.png

This module fuses those back into a robot-base-frame point cloud, segments organs
(leaf clusters via phenotype.cluster_voxels) and recovers the FIXED camera positions —
exactly what vision/temporal.py needs to match organs across two sessions and flag
new-organ emergence. No robot / live capture required.

Camera convention: export wrote  c2w = [R_base_cam | t_base_cam/1000] @ flip  with
flip = diag(1,-1,-1,1). flip is its own inverse, so we recover
  R_base_cam = c2w[:3,:3] @ diag(1,-1,-1),  t_base_cam(mm) = c2w[:3,3] * 1000,
and the camera position in base mm is just t_base_cam.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from vision.phenotype import (cluster_pca_dims, crop_sphere, deproject_to_camera_mm,
                              remove_dominant_plane, voxel_downsample)
from vision.skeleton import segment_organs

_FLIP3 = np.diag([1.0, -1.0, -1.0])      # OpenGL/nerfstudio cam basis <-> OpenCV cam basis


def _intr(doc: dict) -> dict:
    return {"fx": float(doc["fl_x"]), "fy": float(doc["fl_y"]),
            "ppx": float(doc["cx"]), "ppy": float(doc["cy"]),
            "depth_scale": float(doc.get("depth_unit_scale_factor", 0.001) or 0.001)}


def _deproject_green(depth, rgb, intr: dict, stride: int = 4, z_near_mm: float = 70.0,
                     z_far_mm: float = 700.0, exg_thresh: float = 18.0) -> np.ndarray:
    """Deproject depth → camera-frame mm, keeping ONLY green (plant) pixels via the
    Excess-Green index ExG = 2G − R − B. This drops the white paper / grey table that
    otherwise dominate the cloud, so segmentation operates on the plant, not background."""
    fx, fy = float(intr["fx"]), float(intr["fy"])
    ppx, ppy = float(intr["ppx"]), float(intr["ppy"])
    ds = float(intr.get("depth_scale", 0.001) or 0.001)
    depth = np.asarray(depth)
    if depth.ndim == 3:                      # squeeze a trailing channel (h,w,1)→(h,w)
        depth = depth[..., 0]
    h, w = depth.shape[:2]
    vs = np.arange(0, h, stride)
    us = np.arange(0, w, stride)
    uu, vv = np.meshgrid(us, vs)
    z = depth[vv, uu].astype(float) * ds * 1000.0
    if rgb is not None and rgb.shape[0] == h and rgb.shape[1] == w:
        b = rgb[vv, uu, 0].astype(float)   # cv2 = BGR
        g = rgb[vv, uu, 1].astype(float)
        r = rgb[vv, uu, 2].astype(float)
        green = (2.0 * g - r - b) > exg_thresh
    else:
        green = np.ones_like(z, dtype=bool)
    valid = (z > z_near_mm) & (z < z_far_mm) & green
    if not np.any(valid):
        return np.zeros((0, 3))
    zz = z[valid]
    u = uu[valid].astype(float)
    v = vv[valid].astype(float)
    return np.column_stack([(u - ppx) * zz / fx, (v - ppy) * zz / fy, zz])


def _lookat_center(cam_pos: np.ndarray, cam_dirs: np.ndarray) -> np.ndarray:
    """Least-squares intersection of the camera optical axes = the look-at point the
    dome orbited around = the PLANT centre (every view points at the plant)."""
    A = np.zeros((3, 3)); b = np.zeros(3)
    for C, d in zip(cam_pos, cam_dirs):
        d = d / (np.linalg.norm(d) + 1e-9)
        M = np.eye(3) - np.outer(d, d)
        A += M; b += M @ C
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return cam_pos.mean(0)


def load_session(session_dir, *, stride: int = 4, voxel_mm: float = 5.0,
                 crop_radius_mm: float = 110.0, remove_ground: bool = True,
                 min_persistence_mm: float = 10.0, leaf_min_pts: int = 6) -> dict:
    """Fuse one session dir → {cents, organs, dims, root_xyz, cam_positions, n_frames}.

    organs = list of Nx3 point sets (one per leaf cluster); dims = per-organ PCA extents
    (length/width/thickness mm); cam_positions = Vx3 fixed viewpoints (base mm). The plant
    is isolated by cropping around the cameras' LOOK-AT point (the dome centre), not the
    whole scene, so the table/background is excluded.
    """
    sd = Path(session_dir)
    doc = json.loads((sd / "transforms.json").read_text(encoding="utf-8"))
    intr = _intr(doc)
    base_pts, cam_pos, cam_dirs = [], [], []
    for fr in doc.get("frames", []):
        dpath = fr.get("depth_file_path")
        if not dpath:
            continue
        depth = cv2.imread(str(sd / dpath), cv2.IMREAD_UNCHANGED)
        if depth is None:
            continue
        rgb = cv2.imread(str(sd / fr["file_path"])) if fr.get("file_path") else None
        c2w = np.asarray(fr["transform_matrix"], dtype=float)
        R_bc = c2w[:3, :3] @ _FLIP3                  # base <- camera (OpenCV)
        t_bc = c2w[:3, 3] * 1000.0                   # camera position in base (mm)
        cam_pos.append(t_bc)
        cam_dirs.append(R_bc[:, 2])                  # camera optical axis (+Z fwd) in base
        pc = _deproject_green(depth, rgb, intr, stride=stride)   # plant-only (green)
        if pc.shape[0]:
            base_pts.append(pc @ R_bc.T + t_bc)
    if not base_pts:
        raise RuntimeError(f"no depth frames fused from {sd}")
    pts = np.concatenate(base_pts, axis=0)
    cam_pos = np.asarray(cam_pos, dtype=float)
    cam_dirs = np.asarray(cam_dirs, dtype=float)

    # isolate the plant: the green points are dominated by the plant (the dense blob) plus
    # a few far-flung green specks (background noise). The MEDIAN is robust to those specks
    # → lands on the plant; crop tightly around it, then drop any remaining table plane.
    center = np.median(pts, axis=0)
    pts = crop_sphere(pts, center, crop_radius_mm)
    if len(pts):                                  # refine: re-centre on the cropped median
        center = np.median(pts, axis=0)
        pts = crop_sphere(pts, center, crop_radius_mm)
    plant_center = center.copy()
    if remove_ground:
        pts, _ = remove_dominant_plane(pts)
    cents, _ = voxel_downsample(pts, voxel_mm)
    # skeleton geodesic-watershed organ (leaf) segmentation — splits the touching canopy
    labels, seg = segment_organs(cents, voxel_mm=voxel_mm,
                                 min_persistence_mm=min_persistence_mm)

    organs, dims = [], []
    for cid in sorted(set(labels.tolist()) - {-1}):
        P = cents[labels == cid]
        if len(P) < leaf_min_pts:
            continue
        organs.append(P)
        dims.append(cluster_pca_dims(P))
    root_xyz = cents[seg["root"]] if "root" in seg and len(cents) else (
        cents[int(np.argmin(cents[:, 2]))] if len(cents) else np.median(pts, axis=0))
    return {"cents": cents, "labels": labels, "organs": organs, "dims": dims,
            "root_xyz": root_xyz, "cam_positions": cam_pos, "plant_center": plant_center,
            "n_frames": len(cam_pos), "n_leaves": seg.get("n_leaves", len(organs))}


def load_ply_xyz(ply_path, *, scale: float = 1000.0) -> np.ndarray:
    """Minimal PLY reader → Nx3 points (ascii or binary_little_endian). For a trained 3DGS
    exported as a .ply: its world frame = the robot base frame in METRES (our transforms.json
    poses were base-frame, t/1000), so `scale=1000` returns base-frame mm, z-up — directly
    usable by the bolting / apex metrics (after the same median-crop plant isolation).
    Reads only x,y,z (ignores the gaussian colour/scale/rot props)."""
    import struct
    p = Path(ply_path)
    with open(p, "rb") as fh:
        if fh.readline().strip() != b"ply":
            raise ValueError("not a PLY file")
        fmt = None; n = 0; props = []
        while True:
            ln = fh.readline().decode("ascii", "ignore").strip()
            if ln.startswith("format"):
                fmt = ln.split()[1]
            elif ln.startswith("element vertex"):
                n = int(ln.split()[-1])
            elif ln.startswith("property") and len(props) >= 0 and "vertex" not in ln:
                props.append(ln.split()[-1])           # property name (order matters)
            elif ln.startswith("element") and "vertex" not in ln:
                props = props  # other elements ignored
            elif ln == "end_header":
                break
        ix, iy, iz = props.index("x"), props.index("y"), props.index("z")
        if fmt == "ascii":
            data = np.array([fh.readline().split()[:len(props)] for _ in range(n)], dtype=float)
            xyz = data[:, [ix, iy, iz]]
        else:  # binary_little_endian, all float32 (the gsplat/nerfstudio default)
            buf = np.frombuffer(fh.read(n * len(props) * 4), dtype="<f4").reshape(n, len(props))
            xyz = buf[:, [ix, iy, iz]].astype(float)
    return xyz * scale


def match_sessions(dir_a, dir_b, *, use_covis: bool = True, **load_kw) -> dict:
    """Load two sessions, describe + match their organs. Returns the loaded sessions,
    descriptors, and the temporal match (matches / births=emergence / deaths)."""
    from vision.temporal import match_organs, organ_descriptors
    A = load_session(dir_a, **load_kw)
    B = load_session(dir_b, **load_kw)
    dA = organ_descriptors(A["organs"], A["root_xyz"], A["cam_positions"],
                           plant_center=A["plant_center"])
    dB = organ_descriptors(B["organs"], B["root_xyz"], B["cam_positions"],
                           plant_center=B["plant_center"])
    m = match_organs(dA, dB, use_covis=use_covis)
    return {"A": A, "B": B, "descA": dA, "descB": dB, "match": m}


def _fmt_dims(d: dict) -> str:
    return f"L{d.get('length_mm', 0):.0f}×W{d.get('width_mm', 0):.0f}mm"


def report(dir_a, dir_b, **kw) -> None:
    """Human-readable cross-session organ report (matches + growth + emergence)."""
    r = match_sessions(dir_a, dir_b, **kw)
    A, B, m = r["A"], r["B"], r["match"]
    print(f"session A: {len(A['organs'])} organs, {A['n_frames']} views")
    print(f"session B: {len(B['organs'])} organs, {B['n_frames']} views")
    print("-- matched organs (A → B, growth) --")
    for i, j in m["matches"]:
        la, lb = A["dims"][i].get("length_mm", 0), B["dims"][j].get("length_mm", 0)
        print(f"  A#{i} ({_fmt_dims(A['dims'][i])})  ->  B#{j} ({_fmt_dims(B['dims'][j])})  "
              f"Δlen {lb - la:+.0f}mm")
    if m["births"]:
        print(f"-- NEW organs in B (emergence): {['B#%d (%s)' % (j, _fmt_dims(B['dims'][j])) for j in m['births']]}")
    if m["deaths"]:
        print(f"-- gone from A: {['A#%d' % i for i in m['deaths']]}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 3:
        report(sys.argv[1], sys.argv[2])
    else:
        print("usage: python -m vision.session_io <sessionA_dir> <sessionB_dir>")
