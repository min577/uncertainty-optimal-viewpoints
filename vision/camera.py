"""RealSense D405 wrapper — adapted from edu_khu-260227/src/camera.py.

Identical public surface (start/get_frames/pixel_to_3d/...) plus
`frame_to_jpeg_b64` for transport to the Electron UI.
"""

from __future__ import annotations

import base64
import os
import threading
from typing import Any

import cv2
import numpy as np
import pyrealsense2 as rs


def _env_flag(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() not in ("0", "false", "no", "off", "")


class RealSenseD405:
    def __init__(self, width: int = 1280, height: int = 720, fps: int = 30):
        # Default 1280x720 for crisp capture (640x480 looked soft). Overridable by env;
        # drop to CAMERA_W=640 CAMERA_H=480 if the live loop needs to be faster.
        self.width = int(os.environ.get("CAMERA_W", width))
        self.height = int(os.environ.get("CAMERA_H", height))
        self.fps = int(os.environ.get("CAMERA_FPS", fps))
        self.pipeline: rs.pipeline | None = None
        self.align: rs.align | None = None
        self.intrinsics: Any = None
        self.depth_scale: float | None = None
        # Serializes wait_for_frames so the live YOLO loop and one-off captures
        # don't pull from the RealSense pipeline concurrently (that is unsafe).
        self._grab_lock = threading.Lock()
        # 2026-06-01: the D405 was remounted rotated 180° about its optical axis,
        # so raw frames come out upside-down. We rotate color+depth 180° AND swap
        # the intrinsics principal point so deprojected points land in the
        # TCP-aligned frame (keeps hand-eye R_cam_to_tcp = I). Toggle if remounted.
        self.rotate180 = _env_flag("CAMERA_ROTATE_180", True)

    def _open(self, warmup: int = 30) -> None:
        """(Re)open the RealSense pipeline + align + intrinsics. Used by start() and by
        the get_frames() self-recovery path."""
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
        config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        profile = self.pipeline.start(config)
        self.align = rs.align(rs.stream.color)
        self._apply_exposure(profile)

        # Frames are aligned to COLOR (rs.align above) and triangulation/measurement
        # uses the COLOR pixels, so the intrinsics MUST be the COLOR stream's. Using the
        # DEPTH stream's here was a BUG: the D435 depth/IR camera has a much wider FOV →
        # focal ~629 vs color ~919 at 1280×720, which silently inflated every triangulated
        # length by ~1.46× (the "+25% vertical over-measure" chased on 2026-07-14). The
        # aligned depth is also in the color frame, so color intrinsics are correct for
        # both the RGB triangulation and the aligned-depth deprojection.
        color_profile = profile.get_stream(rs.stream.color)
        self.intrinsics = color_profile.as_video_stream_profile().get_intrinsics()
        depth_sensor = profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()

        if self.rotate180:
            # 180° rotation maps pixel (x,y) -> (W-1-x, H-1-y); fx,fy unchanged.
            # With this adjusted principal point, deprojecting in the rotated image
            # yields the SAME point the unrotated sensor would, but negated in
            # X and Y — i.e. expressed in the TCP-aligned (un-flipped) frame.
            self.intrinsics.ppx = (self.intrinsics.width - 1) - self.intrinsics.ppx
            self.intrinsics.ppy = (self.intrinsics.height - 1) - self.intrinsics.ppy

        for _ in range(max(0, warmup)):     # drop a few frames (auto-exposure settle)
            self.pipeline.wait_for_frames()

    def _apply_exposure(self, profile) -> None:
        """Cut motion blur. By default turn OFF auto-exposure PRIORITY so the sensor
        keeps a constant frame rate (caps exposure time ≤ 1/fps) instead of dragging
        the shutter open in dim light. Optionally pin a short manual exposure (µs) +
        gain via env for crisp frames while the arm micro-vibrates."""
        exp_us = os.environ.get("CAMERA_EXPOSURE_US")     # e.g. 6000 (=6 ms)
        gain = os.environ.get("CAMERA_GAIN")              # e.g. 64
        for s in profile.get_device().query_sensors():
            try:
                if s.supports(rs.option.auto_exposure_priority):
                    s.set_option(rs.option.auto_exposure_priority, 0.0)
            except Exception:  # noqa: BLE001
                pass
            if exp_us:
                try:
                    if s.supports(rs.option.enable_auto_exposure):
                        s.set_option(rs.option.enable_auto_exposure, 0.0)
                    if s.supports(rs.option.exposure):
                        s.set_option(rs.option.exposure, float(exp_us))
                    if gain and s.supports(rs.option.gain):
                        s.set_option(rs.option.gain, float(gain))
                except Exception:  # noqa: BLE001
                    pass

    def start(self) -> None:
        self._open(warmup=30)

    def _recover(self) -> None:
        """Tear down + reopen the pipeline after a librealsense processing-block error."""
        try:
            if self.pipeline is not None:
                self.pipeline.stop()
        except Exception:  # noqa: BLE001
            pass
        self.pipeline = None
        self._open(warmup=10)

    def get_frames(self) -> tuple[np.ndarray | None, np.ndarray | None, Any]:
        """Returns (color_bgr [H,W,3] uint8, depth_u16 [H,W] mm, raw depth_frame).
        Self-heals once from a transient RealSense processing-block / frame error by
        restarting the pipeline (common during long capture sweeps)."""
        if self.pipeline is None or self.align is None:
            raise RuntimeError("camera not started; call start() first")
        with self._grab_lock:
            try:
                frames = self.pipeline.wait_for_frames()
                aligned = self.align.process(frames)
            except Exception:  # noqa: BLE001 — processing block / frame error → recover once
                self._recover()
                frames = self.pipeline.wait_for_frames()
                aligned = self.align.process(frames)
            depth_frame = aligned.get_depth_frame()
            color_frame = aligned.get_color_frame()
            if not depth_frame or not color_frame:
                return None, None, None
            color = np.asanyarray(color_frame.get_data())
            depth = np.asanyarray(depth_frame.get_data())
        if self.rotate180:
            # Rotate BOTH so the color mask and the depth array stay aligned.
            # (The raw rs depth_frame is NOT rotated and must no longer be used for
            # deprojection — pass the returned `depth` array instead.)
            color = cv2.rotate(color, cv2.ROTATE_180)
            depth = cv2.rotate(depth, cv2.ROTATE_180)
        return color, depth, depth_frame

    def pixel_to_3d(self, depth: np.ndarray, pixel_x: float, pixel_y: float):
        """`depth` is the (already rotation-corrected) z16 array from get_frames."""
        raw = float(depth[int(pixel_y), int(pixel_x)])
        if raw == 0:
            return None
        depth_m = raw * (self.depth_scale or 0.001)
        return rs.rs2_deproject_pixel_to_point(self.intrinsics, [pixel_x, pixel_y], depth_m)

    def pixel_to_3d_from_mask(self, depth: np.ndarray, mask: np.ndarray):
        """Localize a segmented region in 3D, robust to thin/holey foliage.

        Earlier versions sampled only a 5x5 patch at the mask CENTROID — for a
        sparse plant the centroid lands in a leaf gap (a depth hole, or the
        far back-board), so a single bad point made the whole localization fail
        even though thousands of valid leaf pixels existed. Instead we now pool
        the depth of EVERY mask pixel, keep the valid (nonzero) ones, and bias
        toward the NEAR surface (the plant sits in front of its board; gaps show
        the farther board). We deproject at the real mask pixel whose depth is
        closest to that near-surface estimate, so pixel and depth stay consistent
        even for concave masks.
        """
        depth_image = np.asanyarray(depth)
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return None
        depths = depth_image[ys, xs].astype(float)      # raw z16 units, 0 = invalid
        valid = depths > 0
        if not np.any(valid):
            return None
        vd = depths[valid]
        # Range: take the NEAR surface. Plant sits in front of its board, and gap
        # pixels see the farther board; the 30th percentile keeps the plant
        # surface while rejecting both the far board and a single too-close
        # speckle (which the raw minimum would pick).
        depth_m = float(np.percentile(vd, 30.0)) * (self.depth_scale or 0.001)
        # Position (x,y): the mask CENTROID, so the localized point sits at the
        # lateral center of the plant — NOT at whichever single pixel happened to
        # match the reference depth (that pulled the center toward stray leaves).
        cx = float(np.mean(xs))
        cy = float(np.mean(ys))
        return rs.rs2_deproject_pixel_to_point(self.intrinsics, [cx, cy], depth_m)

    def stop(self) -> None:
        if self.pipeline:
            try:
                self.pipeline.stop()
            finally:
                self.pipeline = None


def frame_to_jpeg_b64(color_bgr: np.ndarray, quality: int = 85) -> str:
    """Encode a BGR frame as base64 JPEG (for UI transport / Anthropic vision blocks)."""
    ok, buf = cv2.imencode(".jpg", color_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")
