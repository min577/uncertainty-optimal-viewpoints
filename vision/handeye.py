"""Eye-in-hand coordinate transform + look-at viewpoint geometry.

The RealSense D405 is mounted on the FR5 gripper (eye-in-hand). To turn a
pixel the user clicked into a robot base-frame target, and then to orbit the
arm around that target for multi-view capture, we need two pieces of math:

  1. camera 3D point (camera frame, meters) -> robot base frame (mm)
     ported 1:1 from edu_khu-260227/src/app.py:162-199 (coarse, uncalibrated).
  2. given a base-frame target and a desired camera position on a dome around
     it, the TCP pose whose camera optical axis points at the target.

Conventions
-----------
- RealSense optical frame: +Z forward (into the scene / depth axis),
  +X right, +Y down. `rs2_deproject_pixel_to_point` returns points in this frame.
- FR5 TCP pose is [x, y, z, rx, ry, rz] in mm and degrees, base frame, with the
  controller using a ZYX (Rz @ Ry @ Rx) rotation convention — matching
  `RobotConn.forward_kin` / `MoveL`. `rpy_deg_to_R` reproduces it exactly.
- The coarse calibration assumes the camera optical axes are aligned with the
  TCP axes (`R_cam_to_tcp = I`); only a fixed translational offset separates the
  camera from the TCP origin. This is good to ~tens of mm — fine for orbiting
  *around* a plant, NOT for precision approach.

This module is pure numpy and has no robot/camera dependency, so it is
headless-testable (see the round-trip check in the verification plan).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# --------------------------------------------------------------- rotation utils

def rpy_deg_to_R(rx: float, ry: float, rz: float) -> np.ndarray:
    """ZYX rotation matrix R = Rz @ Ry @ Rx, inputs in DEGREES.

    Exact port of edu_khu app.py:_rpy_to_rotation_matrix so that poses we emit
    round-trip through the controller's forward/inverse kinematics.
    """
    rx, ry, rz = np.radians([rx, ry, rz])
    Rz = np.array([
        [np.cos(rz), -np.sin(rz), 0],
        [np.sin(rz),  np.cos(rz), 0],
        [0,           0,          1],
    ])
    Ry = np.array([
        [ np.cos(ry), 0, np.sin(ry)],
        [0,           1, 0],
        [-np.sin(ry), 0, np.cos(ry)],
    ])
    Rx = np.array([
        [1, 0,           0],
        [0, np.cos(rx), -np.sin(rx)],
        [0, np.sin(rx),  np.cos(rx)],
    ])
    return Rz @ Ry @ Rx


def R_to_rpy_zyx_deg(R: np.ndarray) -> list[float]:
    """Inverse of `rpy_deg_to_R`: extract (rx, ry, rz) in DEGREES from R=Rz@Ry@Rx.

    Handles the gimbal-lock case (ry ≈ ±90°) by zeroing rx and folding the
    remaining DoF into rz.
    """
    R = np.asarray(R, dtype=float)
    sy = -R[2, 0]
    cy = float(np.hypot(R[0, 0], R[1, 0]))   # cos(ry) >= 0
    ry = np.arctan2(sy, cy)
    if cy < 1e-6:
        # gimbal lock: ry ≈ ±90°, rx and rz are coupled — pick rx = 0
        rx = 0.0
        rz = np.arctan2(-R[0, 1], R[1, 1])
    else:
        rx = np.arctan2(R[2, 1], R[2, 2])
        rz = np.arctan2(R[1, 0], R[0, 0])
    return [float(np.degrees(rx)), float(np.degrees(ry)), float(np.degrees(rz))]


# ----------------------------------------------------------- hand-eye config

@dataclass
class HandEyeConfig:
    """Coarse eye-in-hand calibration.

    R_cam_to_tcp:              camera axes -> TCP axes rotation (identity in v1).
    cam_to_gripper_offset_tcp: vector camera->TCP origin, expressed in the TCP
                               frame, in mm. KHU's hand-measured default.
    """
    R_cam_to_tcp: np.ndarray = field(default_factory=lambda: np.eye(3))
    # 2026-06-01: camera remounted FLUSH on an L-bracket bolted to the flange face
    # (lens ~at the flange-face plane, offset ~5cm to one side). Old ~10cm-standoff
    # mount was [0.0, 160.0, 120.0]. New value is a coarse photo estimate — the
    # lateral axis/sign and exact mm are verified LIVE (closed-loop tracking
    # compensates framing; do a checkerboard calib before trusting absolute sizes).
    cam_to_gripper_offset_tcp: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 50.0, 0.0]))


def load_handeye_config(path: str | os.PathLike | None = None) -> HandEyeConfig:
    """Load calibration from JSON if available, else KHU defaults.

    Path resolution: explicit `path` arg, then env `HANDEYE_CALIB_JSON`, then the
    default file written by the in-app calibration (backend/data/handeye_calib.json).
    The JSON may contain `R_cam_to_tcp` (3x3) and/or `cam_to_gripper_offset_tcp` (3).
    Missing keys fall back to defaults, so a partial file is fine.
    """
    default_file = Path(__file__).resolve().parent.parent / "data" / "handeye_calib.json"
    p = path or os.environ.get("HANDEYE_CALIB_JSON") or (
        str(default_file) if default_file.exists() else None)
    cfg = HandEyeConfig()
    if not p:
        return cfg
    fp = Path(p)
    if not fp.exists():
        return cfg
    data = json.loads(fp.read_text(encoding="utf-8"))
    if "R_cam_to_tcp" in data:
        cfg.R_cam_to_tcp = np.array(data["R_cam_to_tcp"], dtype=float).reshape(3, 3)
    if "cam_to_gripper_offset_tcp" in data:
        cfg.cam_to_gripper_offset_tcp = np.array(
            data["cam_to_gripper_offset_tcp"], dtype=float).reshape(3)
    return cfg


def load_ids_handeye_config(path: str | os.PathLike | None = None) -> HandEyeConfig:
    """Hand-eye calibration for the IDS macro camera (separate from the D435).

    The IDS is rigidly mounted just above the D435 on the same flange, so it has
    its OWN R_cam_to_tcp + offset. Same JSON schema as the D435 calibration;
    resolution order: explicit `path`, env `IDS_HANDEYE_CALIB_JSON`, then the
    default file backend/data/handeye_calib_ids.json. Falls back to the shared
    HandEyeConfig defaults (so the math is exercisable before the IDS is
    calibrated — coordinates will be coarse until calib_ids_compute runs).
    """
    default_file = Path(__file__).resolve().parent.parent / "data" / "handeye_calib_ids.json"
    p = path or os.environ.get("IDS_HANDEYE_CALIB_JSON") or (
        str(default_file) if default_file.exists() else None)
    cfg = HandEyeConfig()
    if not p:
        return cfg
    fp = Path(p)
    if not fp.exists():
        return cfg
    data = json.loads(fp.read_text(encoding="utf-8"))
    if "R_cam_to_tcp" in data:
        cfg.R_cam_to_tcp = np.array(data["R_cam_to_tcp"], dtype=float).reshape(3, 3)
    if "cam_to_gripper_offset_tcp" in data:
        cfg.cam_to_gripper_offset_tcp = np.array(
            data["cam_to_gripper_offset_tcp"], dtype=float).reshape(3)
    return cfg


# --------------------------------------------------- camera 3D -> robot base

def camera_xyz_to_base(camera_xyz_m, tcp, cfg: HandEyeConfig | None = None) -> list[float]:
    """Camera-frame 3D point (meters) -> robot base-frame point (mm).

    `tcp` is the TCP pose [x,y,z,rx,ry,rz] (mm/deg) AT THE MOMENT the image was
    captured. Port of app.py:178-199.
    """
    if cfg is None:
        cfg = load_handeye_config()
    cam_vec = np.asarray(camera_xyz_m, dtype=float) * 1000.0          # m -> mm
    tcp_vec = cfg.R_cam_to_tcp @ cam_vec                              # camera->obj in TCP frame
    gripper_to_obj = tcp_vec - cfg.cam_to_gripper_offset_tcp          # TCP->obj in TCP frame
    R_tcp_to_base = rpy_deg_to_R(tcp[3], tcp[4], tcp[5])
    base_vec = R_tcp_to_base @ gripper_to_obj                        # TCP->obj in base frame
    return [float(tcp[0] + base_vec[0]),
            float(tcp[1] + base_vec[1]),
            float(tcp[2] + base_vec[2])]


# --------------------------------------------------- look-at viewpoint math

def look_at_camera_pose(C, T, world_up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Rotation of the CAMERA in the base frame so its +Z axis points C -> T.

    Returns R_cam_in_base = [x_axis | y_axis | z_axis] as columns. +Z is the
    optical axis (toward the target), +X right, +Y down — RealSense convention.
    """
    C = np.asarray(C, dtype=float)
    T = np.asarray(T, dtype=float)
    up = np.asarray(world_up, dtype=float)
    z = T - C
    n = np.linalg.norm(z)
    if n < 1e-9:
        raise ValueError("camera position coincides with target")
    z = z / n
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-6:
        # looking nearly straight along world_up; choose a different up
        up = np.array([0.0, 1.0, 0.0])
        x = np.cross(up, z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def dome_viewpoints(T, radius_mm: float, n: int, elevation_deg: float,
                    arc_span_deg: float, base_az_deg: float = 0.0) -> list[np.ndarray]:
    """Camera positions on a circle above the target.

    `elevation_deg` is measured ABOVE the horizontal plane (so 30° puts the
    camera at height r·sin30° above the target, looking slightly down).
    Azimuths are swept across `arc_span_deg`, centered on `base_az_deg`
    (arc_span 360 makes a full ring). Returns base-frame positions (mm).
    """
    T = np.asarray(T, dtype=float)
    el = np.radians(elevation_deg)
    z_off = radius_mm * np.sin(el)
    horiz = radius_mm * np.cos(el)
    out: list[np.ndarray] = []
    for k in range(n):
        if n == 1:
            frac = 0.0
        else:
            frac = (k / (n - 1)) - 0.5            # centered: -0.5 .. +0.5
        az = np.radians(base_az_deg + frac * arc_span_deg)
        C = T + np.array([horiz * np.cos(az), horiz * np.sin(az), z_off])
        out.append(C)
    return out


def camera_pose_to_tcp(C, R_cam_in_base: np.ndarray,
                       cfg: HandEyeConfig | None = None) -> list[float]:
    """Given a camera position C (base, mm) and its orientation, return the TCP
    pose [x,y,z,rx,ry,rz] (mm/deg) that places the camera there.

    Inverse-consistent with `camera_xyz_to_base`: a point at the look-at target,
    seen from this pose, re-localizes back to the target.
    """
    if cfg is None:
        cfg = load_handeye_config()
    C = np.asarray(C, dtype=float)
    # R_cam_in_base = R_tcp_in_base @ R_cam_to_tcp  =>  R_tcp = R_cam @ R_cam_to_tcp^T
    R_tcp_in_base = R_cam_in_base @ cfg.R_cam_to_tcp.T
    # camera->TCP in base = R_tcp @ offset_tcp ; TCP_pos = camera_pos + that
    tcp_pos = C + R_tcp_in_base @ cfg.cam_to_gripper_offset_tcp
    rx, ry, rz = R_to_rpy_zyx_deg(R_tcp_in_base)
    return [float(tcp_pos[0]), float(tcp_pos[1]), float(tcp_pos[2]), rx, ry, rz]


def ids_focus_pose(target_base_mm, working_distance_mm: float, view_axis,
                   cfg: HandEyeConfig | None = None) -> list[float]:
    """TCP pose that places the IDS macro camera at its fixed focus distance from
    a base-frame target, looking straight at it.

    `target_base_mm` = growing-point T (base frame, mm). `working_distance_mm` =
    the IDS fixed-focus working distance d. `view_axis` = the desired optical-axis
    direction û (base frame, the camera's +Z points along it toward T); typically
    the CURRENT IDS optical axis so the corrective move is short and reachable.

    The camera sits a distance d BEHIND T along û: C = T - d·û, oriented to look
    at T. Inverse-consistent with `camera_xyz_to_base` under the SAME cfg: the
    point (0,0,d) in this camera's frame re-localises to T.
    """
    if cfg is None:
        cfg = load_ids_handeye_config()
    T = np.asarray(target_base_mm, dtype=float)
    u = np.asarray(view_axis, dtype=float)
    n = float(np.linalg.norm(u))
    if n < 1e-9:
        raise ValueError("view_axis has zero length")
    u = u / n
    C = T - float(working_distance_mm) * u
    R_cam_in_base = look_at_camera_pose(C, T)
    return camera_pose_to_tcp(C, R_cam_in_base, cfg)
