"""ZED 2i / ZED X as a plain UVC camera — sharp 2.3MP global-shutter COLOUR without the
ZED SDK or an NVIDIA GPU.

The ZED exposes a side-by-side (left|right) UVC stream, so we open it with OpenCV and
take the LEFT image as a high-quality RGB source. No CUDA / pyzed needed. There is NO
depth here (ZED depth needs the GPU SDK) — but the robot supplies camera poses, so the
3D-Gaussian-Splatting / multi-view pipeline works on colour + pose alone.

Public surface mirrors RealSenseD405 (start / get_frames / _recover / intrinsics /
depth_scale) so it drops into the existing VisionSession. get_frames() returns
(color_bgr, None, None): the None depth flows through the pipeline, which already treats
"no depth" as a pass for the depth-gated steps.
"""

from __future__ import annotations

import os
import threading
from typing import Any

import cv2
import numpy as np


class _Intr:
    """Minimal pinhole intrinsics object, shaped like the RealSense one we serialize."""
    def __init__(self, fx, fy, ppx, ppy, width, height):
        self.fx = float(fx); self.fy = float(fy)
        self.ppx = float(ppx); self.ppy = float(ppy)
        self.width = int(width); self.height = int(height)


class ZEDCamera:
    def __init__(self, index: int | None = None, side_w: int | None = None,
                 side_h: int | None = None):
        # The UVC stream is the side-by-side pair; the LEFT half is one camera.
        self.index = int(os.environ.get("ZED_INDEX", 1) if index is None else index)
        self.side_w = int(os.environ.get("ZED_SIDE_W", 3840) if side_w is None else side_w)
        self.side_h = int(os.environ.get("ZED_SIDE_H", 1080) if side_h is None else side_h)
        self.cap: cv2.VideoCapture | None = None
        self.width = self.side_w // 2
        self.height = self.side_h
        self.intrinsics: Any = None
        self.depth_scale: float = 0.001
        self._grab_lock = threading.Lock()
        self.rotate180 = str(os.environ.get("ZED_ROTATE_180", "0")).strip().lower() \
            in ("1", "true", "yes", "on")

    def _load_intrinsics(self) -> _Intr:
        """Left-camera intrinsics. Prefer a calibrated JSON (data/zed_intrinsics.json);
        else estimate from a horizontal FOV (good enough to start; nerfstudio + our
        ChArUco calibration refine it)."""
        from pathlib import Path
        import json
        p = Path(__file__).resolve().parent.parent / "data" / "zed_intrinsics.json"
        if p.exists():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                return _Intr(d["fx"], d["fy"], d["ppx"], d["ppy"],
                             d.get("width", self.width), d.get("height", self.height))
            except Exception:  # noqa: BLE001
                pass
        hfov = float(os.environ.get("ZED_HFOV_DEG", 90.0))     # ZED 2i ~ wide; refine by calib
        fx = (self.width / 2.0) / np.tan(np.radians(hfov) / 2.0)
        return _Intr(fx, fx, self.width / 2.0, self.height / 2.0, self.width, self.height)

    def _open(self, warmup: int = 8) -> None:
        cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"ZED UVC index {self.index} won't open")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.side_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.side_h)
        cap.set(cv2.CAP_PROP_FPS, int(os.environ.get("ZED_FPS", 30)))
        # confirm the side-by-side size actually took (else fall back to whatever it gives)
        for _ in range(max(0, warmup)):
            cap.read()
        ok, fr = cap.read()
        if not ok or fr is None:
            cap.release()
            raise RuntimeError("ZED opened but returned no frame")
        h, w = fr.shape[:2]
        self.side_w, self.side_h = w, h
        self.width, self.height = w // 2, h
        self.cap = cap
        self.intrinsics = self._load_intrinsics()

    def start(self) -> None:
        self._open(warmup=12)

    def _recover(self) -> None:
        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:  # noqa: BLE001
            pass
        self.cap = None
        self._open(warmup=6)

    def get_frames(self):
        """(left_color_bgr [H,W,3] uint8, None depth, None depth_frame). Self-heals once."""
        if self.cap is None:
            raise RuntimeError("ZED camera not started; call start() first")
        with self._grab_lock:
            ok, fr = self.cap.read()
            if not ok or fr is None:
                self._recover()
                ok, fr = self.cap.read()
                if not ok or fr is None:
                    return None, None, None
            left = fr[:, : fr.shape[1] // 2].copy()       # LEFT half = our RGB
        if self.rotate180:
            left = cv2.rotate(left, cv2.ROTATE_180)
        return left, None, None

    def pixel_to_3d(self, *_a, **_k):
        return None                                       # no depth without the SDK/GPU

    def stop(self) -> None:
        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:  # noqa: BLE001
            pass
        self.cap = None
