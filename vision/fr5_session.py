"""fr5_capture 세션 -> backend/vision 이 쓰는 형식으로 읽어오는 어댑터.

`권랩협업/fr5_capture` 는 독립 패키지라 저장 형식이 backend 와 다르다.
  <timepoint>/
    intrinsics.json          fx, fy, ppx, ppy, depth_scale, (노출/AWB 기록)
    manifest.json            시점별 T_base_camera(목표) + actual_tcp_pose6(실제)
    views/view_NNN_color.png, view_NNN_depth.png   (깊이는 컬러에 정합된 uint16 mm)

카메라 자세는 **목표가 아니라 실제 TCP** 로부터 다시 만든다:
    T_base_camera = pose6_to_matrix(actual_tcp_pose6) @ T_flange_camera
둘의 차이는 0.1mm 미만이라 실용상 같지만, 실제값을 쓰는 편이 자기설명적이다.

⚠️ 이미지 읽기에 `cv2.imread` 를 쓰면 안 된다. 이 패키지는 '권랩협업' 이라는 한글
경로 아래에 있고, OpenCV 는 비ASCII 경로에서 **예외 없이 조용히 None 을 반환**한다
(쓰기 쪽 같은 버그로 실제로 40장이 저장 안 된 채 "성공" 한 적이 있다).
반드시 np.fromfile + cv2.imdecode 를 쓴다.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np

# fr5_capture 의 기본 위치. 다른 곳에 복사했으면 load_hand_eye(path=...) 로 넘긴다.
_DEFAULT_PKG = Path(r"C:\Users\admin\Desktop\robot\권랩협업\fr5_capture")


def imread_unicode(path: str | os.PathLike, flags: int = cv2.IMREAD_UNCHANGED):
    """한글 경로에서도 동작하는 imread."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        raise FileNotFoundError(f"빈 파일이거나 없음: {path}")
    img = cv2.imdecode(data, flags)
    if img is None:
        raise ValueError(f"이미지 디코드 실패: {path}")
    return img


def pose6_to_matrix(pose6) -> np.ndarray:
    """[x,y,z,rx,ry,rz] (mm, deg) -> 4x4.

    FR5 는 fixed-axis RPY = Rz @ Ry @ Rx. scipy 의 소문자 'xyz'(extrinsic)와 같다.
    (fr5_capture/src/transforms.py 와 같은 규약. 2026-07-31 에 이 규약이 155도
     틀려 있었던 적이 있으므로 여기서도 직접 곱해 명시한다.)
    """
    x, y, z, rx, ry, rz = [float(v) for v in pose6]
    a, b, c = np.radians([rx, ry, rz])
    Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    T = np.eye(4)
    T[:3, :3] = Rz @ Ry @ Rx
    T[:3, 3] = [x, y, z]
    return T


def load_hand_eye(pkg_dir: str | os.PathLike | None = None) -> np.ndarray:
    """fr5_capture/config/hand_eye.yaml 의 T_flange_camera (4x4)."""
    import yaml
    p = Path(pkg_dir or _DEFAULT_PKG) / "config" / "hand_eye.yaml"
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    if cfg.get("matrix"):
        return np.array(cfg["matrix"], dtype=float).reshape(4, 4)
    return pose6_to_matrix(cfg["flange_camera_pose6"])


def load_scan_center(pkg_dir: str | os.PathLike | None = None) -> np.ndarray:
    import yaml
    p = Path(pkg_dir or _DEFAULT_PKG) / "config" / "scan.yaml"
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    return np.array(cfg["plant_center_mm"], dtype=float)


def load_views(session_dir: str | os.PathLike,
               pkg_dir: str | os.PathLike | None = None,
               load_images: bool = True) -> list[dict]:
    """세션 폴더 -> 시점 리스트.

    각 항목: {id, T_base_camera(4x4), intrinsics, color(BGR uint8), depth(uint16 mm),
              color_path, depth_path}
    """
    d = Path(session_dir)
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    intr = json.loads((d / "intrinsics.json").read_text(encoding="utf-8"))
    Tfc = load_hand_eye(pkg_dir)

    out = []
    for v in manifest["views"]:
        T = pose6_to_matrix(v["actual_tcp_pose6"]) @ Tfc
        item = {
            "id": int(v["id"]),
            "T_base_camera": T,
            "intrinsics": intr,
            "color_path": str(d / "views" / f"view_{int(v['id']):03d}_color.png"),
            "depth_path": str(d / "views" / f"view_{int(v['id']):03d}_depth.png"),
        }
        if load_images:
            item["color"] = imread_unicode(item["color_path"], cv2.IMREAD_COLOR)
            item["depth"] = imread_unicode(item["depth_path"], cv2.IMREAD_UNCHANGED)
        out.append(item)
    return out


def exg_mask(color_bgr: np.ndarray, thr: float = 40.0) -> np.ndarray:
    """Excess Green 식생 마스크. thr 는 배경에 따라 조정."""
    c = color_bgr.astype(np.float32)
    return (2.0 * c[:, :, 1] - c[:, :, 2] - c[:, :, 0]) > thr


def deproject(view: dict, mask: np.ndarray | None = None,
              zmin: float = 100.0, zmax: float = 900.0,
              stride: int = 1) -> np.ndarray:
    """한 시점의 깊이를 base 프레임 3D 점(Nx3, mm)으로."""
    intr = view["intrinsics"]
    fx, fy = float(intr["fx"]), float(intr["fy"])
    cx, cy = float(intr["ppx"]), float(intr["ppy"])
    dep = view["depth"].astype(np.float32)
    ok = (dep > zmin) & (dep < zmax)
    if mask is not None:
        ok &= mask
    ys, xs = np.nonzero(ok)
    if xs.size == 0:
        return np.zeros((0, 3), dtype=float)
    if stride > 1:
        xs, ys = xs[::stride], ys[::stride]
    z = dep[ys, xs]
    pts = np.stack([(xs - cx) * z / fx, (ys - cy) * z / fy, z, np.ones_like(z)])
    return (view["T_base_camera"] @ pts)[:3].T


def fuse_session(session_dir: str | os.PathLike,
                 pkg_dir: str | os.PathLike | None = None,
                 exg_thr: float = 40.0, stride: int = 2,
                 crop_radius_mm: float | None = 320.0,
                 z_band: tuple[float, float] | None = (200.0, 500.0)) -> np.ndarray:
    """세션 전체를 base 프레임 식생 점군으로 융합. 반환 Nx3 (mm).

    crop_radius / z_band 는 배경 제거용. ExG 만으로는 방 배경까지 초록으로 잡힌다.
    """
    center = load_scan_center(pkg_dir)
    chunks = []
    for v in load_views(session_dir, pkg_dir):
        chunks.append(deproject(v, exg_mask(v["color"], exg_thr), stride=stride))
    if not chunks:
        return np.zeros((0, 3))
    P = np.vstack([c for c in chunks if len(c)])
    if z_band is not None:
        P = P[(P[:, 2] > z_band[0]) & (P[:, 2] < z_band[1])]
    if crop_radius_mm is not None:
        r = np.hypot(P[:, 0] - center[0], P[:, 1] - center[1])
        P = P[r < crop_radius_mm]
    return P
