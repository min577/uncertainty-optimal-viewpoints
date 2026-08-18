"""ChArUco board pose estimation for eye-in-hand calibration.

The user's board: 7×5 squares, 42 mm square, DICT_4X4_50 (auto-detected). Everything
is in MILLIMETRES so the resulting hand-eye translation matches the robot's TCP units.
"""

from __future__ import annotations

import os
from typing import Any

import cv2
import numpy as np

SQX = int(os.environ.get("CHARUCO_SQX", 11))         # squares in X
SQY = int(os.environ.get("CHARUCO_SQY", 8))          # squares in Y  → 10×7 = 70 corners
SQ_MM = float(os.environ.get("CHARUCO_SQ_MM", 23.0))  # square edge (mm) — MEASURED A4 print = 23mm
MK_MM = float(os.environ.get("CHARUCO_MK_MM", 17.1))  # aruco marker edge (mm) = 23 × 0.743
DICT = os.environ.get("CHARUCO_DICT", "DICT_APRILTAG_36h11")
MIN_CORNERS = int(os.environ.get("CHARUCO_MIN_CORNERS", 8))


def _board():
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT))
    return cv2.aruco.CharucoBoard((SQX, SQY), SQ_MM, MK_MM, d)


def board_pose(gray: np.ndarray, intr: dict) -> dict[str, Any] | None:
    """Detect the ChArUco board in `gray` and return its pose in the CAMERA frame.

    Returns {"R": 3x3, "t": (3,) mm, "n": n_corners} or None if not enough corners.
    `intr` is our serialized intrinsics dict (fx, fy, ppx, ppy) — must match the frame
    orientation passed in (use the rotation-corrected frame + adjusted intrinsics).
    """
    board = _board()
    det = cv2.aruco.CharucoDetector(board)
    cc, ci, _mc, mi = det.detectBoard(np.ascontiguousarray(gray))
    n_markers = 0 if mi is None else int(len(mi))
    n_corners = 0 if cc is None else int(len(cc))
    if cc is None or n_corners < MIN_CORNERS:
        return {"ok": False, "n": n_corners, "markers": n_markers}
    objp, imgp = board.matchImagePoints(cc, ci)
    if objp is None or len(objp) < MIN_CORNERS:
        return {"ok": False, "n": n_corners, "markers": n_markers}
    K = np.array([[float(intr["fx"]), 0.0, float(intr["ppx"])],
                  [0.0, float(intr["fy"]), float(intr["ppy"])],
                  [0.0, 0.0, 1.0]], dtype=float)
    dist = np.zeros(5, dtype=float)
    ok, rvec, tvec = cv2.solvePnP(objp, imgp, K, dist)
    if not ok:
        return {"ok": False, "n": n_corners, "markers": n_markers}
    R, _ = cv2.Rodrigues(rvec)
    return {"ok": True, "R": np.asarray(R, dtype=float),
            "t": np.asarray(tvec, dtype=float).reshape(3), "n": n_corners, "markers": n_markers,
            # raw 3D↔2D correspondences (mm / px) for intrinsics calibration
            "objp": np.asarray(objp, dtype=np.float32).reshape(-1, 3),
            "imgp": np.asarray(imgp, dtype=np.float32).reshape(-1, 2)}
