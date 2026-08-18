"""Image-sharpness / focus metrics for the IDS macro close-up approach.

The IDS camera has a FIXED macro focus, so "in focus" == the camera is at the
correct working distance from the growing point. The approach controller
(robot_tools.approach_growing_point) creeps the camera along its optical axis
and keeps the position that MAXIMISES sharpness. Because the macro depth-of-
field is shallow, sharpness is measured over a small ROI around the growing
point's projected pixel — a full-frame metric would be dominated by the
out-of-focus background and give a flat, unusable curve.

Pure numpy + cv2, no camera/robot dependency → headless-testable.
"""

from __future__ import annotations

import cv2
import numpy as np


def _to_gray(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img)
    if a.ndim == 3 and a.shape[2] >= 3:
        return cv2.cvtColor(a[:, :, :3], cv2.COLOR_BGR2GRAY)
    if a.ndim == 3 and a.shape[2] == 1:
        return a[:, :, 0]
    return a


def variance_of_laplacian(gray: np.ndarray) -> float:
    """Variance of the Laplacian — the standard focus measure (higher = sharper).

    `gray` is a single-channel image (any dtype); converted internally to f64.
    """
    g = _to_gray(gray).astype(np.float64)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def tenengrad(gray: np.ndarray) -> float:
    """Tenengrad (mean squared Sobel gradient magnitude). More robust to sensor
    noise than the Laplacian; offered as an alternative / tie-breaker."""
    g = _to_gray(gray).astype(np.float64)
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    return float(np.mean(gx * gx + gy * gy))


def _roi_slice(h: int, w: int, roi_xywh=None, roi_frac: float = 0.4):
    """Resolve an ROI into integer (y0,y1,x0,x1), clamped to the image.

    `roi_xywh` = (x, y, w, h) explicit box (e.g. centred on the projected growing
    point). If None, a centred crop covering `roi_frac` of each dimension.
    """
    if roi_xywh is not None:
        x, y, rw, rh = (int(round(float(v))) for v in roi_xywh)
        x0 = max(0, min(w - 1, x))
        y0 = max(0, min(h - 1, y))
        x1 = max(x0 + 1, min(w, x + max(1, rw)))
        y1 = max(y0 + 1, min(h, y + max(1, rh)))
        return y0, y1, x0, x1
    frac = float(min(1.0, max(0.05, roi_frac)))
    rw = max(1, int(round(w * frac)))
    rh = max(1, int(round(h * frac)))
    x0 = (w - rw) // 2
    y0 = (h - rh) // 2
    return y0, y0 + rh, x0, x0 + rw


def roi_centred_on(u: float, v: float, w: int, h: int, roi_frac: float = 0.4):
    """ROI box (x,y,w,h) of `roi_frac` size centred on pixel (u,v), clamped."""
    rw = max(1, int(round(w * float(roi_frac))))
    rh = max(1, int(round(h * float(roi_frac))))
    x = int(round(u)) - rw // 2
    y = int(round(v)) - rh // 2
    x = max(0, min(w - rw, x))
    y = max(0, min(h - rh, y))
    return (x, y, rw, rh)


def roi_sharpness(bgr: np.ndarray, roi_xywh=None, roi_frac: float = 0.4) -> float:
    """Variance-of-Laplacian over an ROI (centred crop by default).

    This is the scalar the focus creep hill-climbs. Returns 0.0 for an empty ROI.
    """
    gray = _to_gray(bgr)
    h, w = gray.shape[:2]
    y0, y1, x0, x1 = _roi_slice(h, w, roi_xywh, roi_frac)
    sub = gray[y0:y1, x0:x1]
    if sub.size == 0:
        return 0.0
    return variance_of_laplacian(sub)


def focus_score(bgr: np.ndarray, roi_xywh=None, roi_frac: float = 0.4) -> dict:
    """Full focus report over the ROI: {vol, tenengrad, roi, w, h}.

    `vol` (variance-of-Laplacian) is the primary metric; `tenengrad` is the
    noise-robust cross-check.
    """
    gray = _to_gray(bgr)
    h, w = gray.shape[:2]
    y0, y1, x0, x1 = _roi_slice(h, w, roi_xywh, roi_frac)
    sub = gray[y0:y1, x0:x1]
    if sub.size == 0:
        return {"vol": 0.0, "tenengrad": 0.0, "roi": [x0, y0, x1 - x0, y1 - y0],
                "w": int(w), "h": int(h)}
    return {
        "vol": variance_of_laplacian(sub),
        "tenengrad": tenengrad(sub),
        "roi": [int(x0), int(y0), int(x1 - x0), int(y1 - y0)],
        "w": int(w), "h": int(h),
    }
