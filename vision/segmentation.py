"""MobileSAM wrapper — adapted from edu_khu-260227/src/segmentation.py.

Identical public surface (load_model / set_image / predict_from_point/s) plus
`mask_to_png_base64` and `mask_bbox_xyxy` for transport to the UI.
"""

from __future__ import annotations

import base64
import io

import cv2
import numpy as np
from mobile_sam import sam_model_registry, SamPredictor, SamAutomaticMaskGenerator
from PIL import Image


class MobileSAMSegmentor:
    def __init__(self, checkpoint_path: str = "models/mobile_sam.pt", device: str = "cpu"):
        self.device = device
        self.checkpoint_path = checkpoint_path
        self.predictor: SamPredictor | None = None
        self.sam = None
        self._auto = None
        self._image_set = False

    def load_model(self) -> None:
        sam = sam_model_registry["vit_t"](checkpoint=self.checkpoint_path)
        sam.to(device=self.device)
        sam.eval()
        self.sam = sam
        self.predictor = SamPredictor(sam)
        print(f"[MobileSAM] loaded (device={self.device})")

    def auto_masks(self, image_rgb: np.ndarray, **kw) -> list[dict]:
        """Automatic instance segmentation: return a list of mask dicts (each has
        'segmentation' bool array, 'area', 'bbox'). Used for per-LEAF measurement."""
        if self.sam is None:
            self.load_model()
        if self._auto is None:
            self._auto = SamAutomaticMaskGenerator(
                self.sam,
                points_per_side=int(kw.get("points_per_side", 32)),
                pred_iou_thresh=float(kw.get("pred_iou_thresh", 0.86)),
                stability_score_thresh=float(kw.get("stability_score_thresh", 0.9)),
                min_mask_region_area=int(kw.get("min_mask_region_area", 800)),
            )
        return self._auto.generate(image_rgb)

    def set_image(self, image_rgb: np.ndarray) -> None:
        if self.predictor is None:
            raise RuntimeError("model not loaded; call load_model() first")
        self.predictor.set_image(image_rgb)
        self._image_set = True

    def predict_from_point(self, point_xy: tuple[int, int], label: int = 1):
        if not self._image_set:
            raise RuntimeError("call set_image() first")
        pts = np.array([point_xy], dtype=np.float32)
        lbls = np.array([label], dtype=np.int32)
        masks, scores, _ = self.predictor.predict(
            point_coords=pts, point_labels=lbls, multimask_output=True
        )
        best = int(np.argmax(scores))
        return masks[best], float(scores[best]), masks, scores

    def predict_from_points(self, points_xy, labels=None):
        if not self._image_set:
            raise RuntimeError("call set_image() first")
        pts = np.array(points_xy, dtype=np.float32)
        if labels is None:
            lbls = np.ones(len(points_xy), dtype=np.int32)
        else:
            lbls = np.array(labels, dtype=np.int32)
        masks, scores, _ = self.predictor.predict(
            point_coords=pts, point_labels=lbls, multimask_output=True
        )
        best = int(np.argmax(scores))
        return masks[best], float(scores[best]), masks, scores

    @staticmethod
    def overlay_mask(image_bgr: np.ndarray, mask: np.ndarray,
                     color: tuple[int, int, int] = (0, 255, 0), alpha: float = 0.4) -> np.ndarray:
        overlay = image_bgr.copy()
        mc = np.array(color, dtype=np.uint8)
        overlay[mask] = (overlay[mask].astype(float) * (1 - alpha)
                         + mc.astype(float) * alpha).astype(np.uint8)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, color, 2)
        return overlay

    @staticmethod
    def get_mask_center(mask: np.ndarray):
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return None
        return int(np.mean(xs)), int(np.mean(ys))


def mask_to_png_base64(mask: np.ndarray,
                       color_rgb: tuple[int, int, int] = (102, 230, 154),
                       alpha: int = 140) -> str:
    """Render a boolean mask as a transparent PNG (alpha=0 outside mask) for UI overlay."""
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[mask, 0] = color_rgb[0]
    rgba[mask, 1] = color_rgb[1]
    rgba[mask, 2] = color_rgb[2]
    rgba[mask, 3] = alpha
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def mask_bbox_xyxy(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
