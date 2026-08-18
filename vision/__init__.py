"""Vision layer for the plant monitoring workflow.

Two small adapters over KHU's verified `RealSenseD405` + `MobileSAMSegmentor`
plus base64 helpers that the WebSocket layer needs.
"""

from .camera import RealSenseD405, frame_to_jpeg_b64
from .detector import SoybeanDetector, annotate as annotate_detections
from .segmentation import MobileSAMSegmentor, mask_to_png_base64, mask_bbox_xyxy
from .handeye import (
    HandEyeConfig,
    load_handeye_config,
    load_ids_handeye_config,
    camera_xyz_to_base,
    look_at_camera_pose,
    dome_viewpoints,
    camera_pose_to_tcp,
    ids_focus_pose,
    rpy_deg_to_R,
    R_to_rpy_zyx_deg,
)
from .phenotype import (
    phenotype,
    fuse_views,
    tcp_to_base_cam_transform,
    project_base_to_pixel,
)
from .focus import (
    variance_of_laplacian,
    tenengrad,
    roi_sharpness,
    roi_centred_on,
    focus_score,
)

__all__ = [
    "RealSenseD405",
    "SoybeanDetector",
    "annotate_detections",
    "MobileSAMSegmentor",
    "frame_to_jpeg_b64",
    "mask_to_png_base64",
    "mask_bbox_xyxy",
    "HandEyeConfig",
    "load_handeye_config",
    "load_ids_handeye_config",
    "camera_xyz_to_base",
    "look_at_camera_pose",
    "dome_viewpoints",
    "camera_pose_to_tcp",
    "ids_focus_pose",
    "rpy_deg_to_R",
    "R_to_rpy_zyx_deg",
    "phenotype",
    "fuse_views",
    "tcp_to_base_cam_transform",
    "project_base_to_pixel",
    "variance_of_laplacian",
    "tenengrad",
    "roi_sharpness",
    "roi_centred_on",
    "focus_score",
]
