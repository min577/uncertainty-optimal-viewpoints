"""Real-time YOLO detector/tracker for the eye-in-hand stream.

Lazy-loads an ultralytics YOLO checkpoint (the soybean model, class
``{0: 'soybean'}``) and runs persistent-ID tracking on BGR frames. Pure
inference with no robot/camera dependency, so the live loop in ``server.py``
can drive it from a worker thread.

Config via env (all optional):
  YOLO_MODEL_PATH  path to the .pt  (default: <repo>/best.pt)
  YOLO_IMGSZ       inference size   (default: 480 — ~2.5 FPS on CPU; 320 ~5 FPS)
  YOLO_CONF        confidence gate  (default: 0.25)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# repo root is two levels up from this file (backend/vision/detector.py).
_DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "best.pt"

# A small fixed palette so the same track-id keeps a stable colour across frames.
_PALETTE = [
    (66, 200, 245), (80, 220, 120), (245, 130, 60), (200, 120, 245),
    (60, 180, 245), (245, 200, 60), (245, 80, 140), (120, 245, 200),
]


class SoybeanDetector:
    """Thin wrapper over ultralytics YOLO with persistent-ID tracking."""

    def __init__(self, model_path: str | None = None, imgsz: int | None = None,
                 conf: float | None = None, iou: float | None = None):
        self.model_path = str(model_path or os.environ.get("YOLO_MODEL_PATH") or _DEFAULT_MODEL)
        self.imgsz = int(imgsz if imgsz is not None else os.environ.get("YOLO_IMGSZ", 640))
        self.conf = float(conf if conf is not None else os.environ.get("YOLO_CONF", 0.6))
        # Lower IoU = more aggressive NMS. The soybean model tends to fire several
        # overlapping boxes on one plant; agnostic NMS at a tighter IoU collapses
        # them to one. Tune via YOLO_IOU.
        self.iou = float(iou if iou is not None else os.environ.get("YOLO_IOU", 0.3))
        self._model = None

    def _ensure(self):
        if self._model is None:
            from ultralytics import YOLO  # heavy import kept lazy
            self._model = YOLO(self.model_path)
        return self._model

    @property
    def names(self) -> dict:
        return dict(self._ensure().names)

    def track(self, frame_bgr: np.ndarray) -> list[dict[str, Any]]:
        """Detect + track in one BGR frame → list of detections.

        Each detection: {id, cls, name, conf, xyxy:[x1,y1,x2,y2], cx, cy}.
        `id` is the persistent ByteTrack id (None until a track is confirmed).
        """
        model = self._ensure()
        res = model.track(frame_bgr, persist=True, imgsz=self.imgsz, conf=self.conf,
                          iou=self.iou, agnostic_nms=True,
                          tracker="bytetrack.yaml", verbose=False)[0]
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        ids = (boxes.id.cpu().numpy().astype(int)
               if boxes.id is not None else np.full(len(xyxy), -1))
        names = model.names
        out: list[dict[str, Any]] = []
        for i in range(len(xyxy)):
            x1, y1, x2, y2 = (float(v) for v in xyxy[i])
            tid = int(ids[i])
            out.append({
                "id": tid if tid >= 0 else None,
                "cls": int(clss[i]),
                "name": names.get(int(clss[i]), str(int(clss[i]))),
                "conf": float(confs[i]),
                "xyxy": [x1, y1, x2, y2],
                "cx": (x1 + x2) / 2.0,
                "cy": (y1 + y2) / 2.0,
            })
        return out


def annotate(frame_bgr: np.ndarray, detections: list[dict[str, Any]]) -> np.ndarray:
    """Draw boxes + id/name/conf labels onto a COPY of the frame (BGR)."""
    img = frame_bgr.copy()
    for d in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in d["xyxy"])
        tid = d.get("id")
        colour = _PALETTE[(tid if tid is not None else d["cls"]) % len(_PALETTE)]
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2)
        tag = f"{d['name']}"
        if tid is not None:
            tag += f" #{tid}"
        tag += f" {d['conf']:.2f}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ytop = max(0, y1 - th - 6)
        cv2.rectangle(img, (x1, ytop), (x1 + tw + 6, ytop + th + 6), colour, -1)
        cv2.putText(img, tag, (x1 + 3, ytop + th + 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
    return img
