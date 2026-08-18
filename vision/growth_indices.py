"""Per-frame growth indices for the robot-arm active-viewpoint track (NO global
reconstruction). See 실험설계_엽병장_능동시점.md.

WHY per-frame: the D435 depth is metric WITHIN a single frame, so one well-centred
frame + ONE base transform gives true 3D — we never fuse many coarse poses (that is
what makes 3DGS/global registration blob under coarse hand-eye). Everything here
takes ONE (depth, rgb, intr, base<-camera transform) and returns metric quantities.

The measured trait is PETIOLE LENGTH (엽병장) and the 엽병장:엽신장 ratio — a light/
density etiolation (웃자람) marker. The robot-arm value is ACTIVE FRONTAL ALIGNMENT:
estimate a leaf/petiole plane normal from depth, move the camera to look head-on.

IMPORTANT nuance (post ZED-has-depth): with depth on BOTH endpoints, pure 2D
projection foreshortening does NOT corrupt the measurement — deprojecting two visible
endpoints recovers true length from any view. The robot's real edge on a near-vertical
petiole is therefore (1) ENDPOINT VISIBILITY: the crown/lower endpoint is occluded in a
top-down view, and (2) GRAZING-ANGLE DEPTH DROPOUT: a near-vertical surface seen from
above returns few/noisy depth pixels. Both worsen as the organ tilts toward vertical, so
error-vs-angle still rises — but we quantify visibility + depth-validity, not a cosθ of
projection. `endpoint_depth_validity()` measures exactly that so the experiment can show
WHY the top-view fails, not just that it does.

Conventions (match session_io / phenotype):
  camera optical frame = OpenCV: +Z forward, +X right, +Y down.
  base<-camera:  p_base = p_cam @ R_bc.T + t_bc     (R_bc 3x3, t_bc mm)
  from a transforms.json frame:  R_bc = c2w[:3,:3] @ diag(1,-1,-1), t_bc = c2w[:3,3]*1000
  from a live TCP pose: use phenotype.tcp_to_base_cam_transform(tcp, cfg).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

_FLIP3 = np.diag([1.0, -1.0, -1.0])      # OpenGL/nerfstudio cam basis <-> OpenCV


# --------------------------------------------------------------- frame plumbing

def frame_transform(c2w) -> tuple[np.ndarray, np.ndarray]:
    """transforms.json `transform_matrix` (4x4, metres, nerfstudio/flip) -> (R_bc, t_bc mm)."""
    c2w = np.asarray(c2w, dtype=float)
    return c2w[:3, :3] @ _FLIP3, c2w[:3, 3] * 1000.0


def intr_from_doc(doc: dict) -> dict:
    """transforms.json header -> intrinsics dict used throughout vision/."""
    return {"fx": float(doc["fl_x"]), "fy": float(doc["fl_y"]),
            "ppx": float(doc["cx"]), "ppy": float(doc["cy"]),
            "depth_scale": float(doc.get("depth_unit_scale_factor", 0.001) or 0.001)}


def _depth_mm(depth: np.ndarray, ds: float) -> np.ndarray:
    d = np.asarray(depth)
    if d.ndim == 3:
        d = d[..., 0]
    return d.astype(float) * ds * 1000.0


# ------------------------------------------------------- single-pixel deproject

def deproject_pixel(u: float, v: float, depth: np.ndarray, intr: dict,
                    patch: int = 5) -> np.ndarray | None:
    """One image point (u,v) -> camera-frame 3D (mm), robust to depth holes.

    Uses the MEDIAN of the valid depths in a (2*patch+1) window so a single dropout
    pixel doesn't kill the endpoint. Returns None if too few valid depths nearby
    (that itself is signal: a grazing/occluded endpoint has no depth — see
    `endpoint_depth_validity`).
    """
    ds = float(intr.get("depth_scale", 0.001) or 0.001)
    z_all = _depth_mm(depth, ds)
    h, w = z_all.shape[:2]
    ui, vi = int(round(u)), int(round(v))
    if not (0 <= ui < w and 0 <= vi < h):
        return None
    y0, y1 = max(0, vi - patch), min(h, vi + patch + 1)
    x0, x1 = max(0, ui - patch), min(w, ui + patch + 1)
    win = z_all[y0:y1, x0:x1]
    valid = win[win > 0]
    if valid.size < 3:
        return None
    z = float(np.median(valid))
    fx, fy = float(intr["fx"]), float(intr["fy"])
    ppx, ppy = float(intr["ppx"]), float(intr["ppy"])
    return np.array([(u - ppx) * z / fx, (v - ppy) * z / fy, z])


def pixel_to_base(u: float, v: float, depth: np.ndarray, intr: dict,
                  R_bc: np.ndarray, t_bc: np.ndarray, patch: int = 5) -> np.ndarray | None:
    """(u,v) + depth -> robot base-frame 3D point (mm), or None if no valid depth."""
    p_cam = deproject_pixel(u, v, depth, intr, patch=patch)
    if p_cam is None:
        return None
    return p_cam @ R_bc.T + t_bc


def endpoint_depth_validity(u: float, v: float, depth: np.ndarray, intr: dict,
                            patch: int = 7) -> float:
    """Fraction of valid (>0) depth pixels in the window around (u,v). Quantifies the
    grazing-angle / occlusion depth dropout that makes a top-down endpoint unmeasurable.
    Low value at the crown from a top view == the robot's justification."""
    ds = float(intr.get("depth_scale", 0.001) or 0.001)
    z_all = _depth_mm(depth, ds)
    h, w = z_all.shape[:2]
    ui, vi = int(round(u)), int(round(v))
    if not (0 <= ui < w and 0 <= vi < h):
        return 0.0
    y0, y1 = max(0, vi - patch), min(h, vi + patch + 1)
    x0, x1 = max(0, ui - patch), min(w, ui + patch + 1)
    win = z_all[y0:y1, x0:x1]
    return float((win > 0).sum() / win.size) if win.size else 0.0


# ---------------------------------------------------------------- plane / angles

def fit_plane_normal(pts: np.ndarray, *, orient_up: bool = True,
                     toward: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares plane through a leaf-region cloud -> (unit normal, centroid mm).

    Normal = the smallest-variance PCA axis. Sign is ambiguous; by default orient it
    so nz>=0 (leaf upper surface faces up). Pass `toward` (a base-frame point, e.g. the
    current camera position) to instead orient the normal toward it (short frontal move).
    """
    P = np.asarray(pts, dtype=float)
    if P.shape[0] < 3:
        raise ValueError("need >=3 points to fit a plane")
    c = P.mean(0)
    _, _, vh = np.linalg.svd(P - c, full_matrices=False)
    n = vh[-1]
    n = n / (np.linalg.norm(n) + 1e-12)
    if toward is not None:
        if np.dot(n, np.asarray(toward, float) - c) < 0:
            n = -n
    elif orient_up and n[2] < 0:
        n = -n
    return n, c


def leaf_inclination_deg(normal: np.ndarray) -> float:
    """Leaf inclination angle (LIA): angle of the leaf PLANE from horizontal =
    angle between its normal and vertical. Horizontal leaf -> 0°, erect leaf -> 90°."""
    n = np.asarray(normal, float)
    n = n / (np.linalg.norm(n) + 1e-12)
    return float(np.degrees(np.arccos(min(1.0, abs(float(n[2]))))))


def segment_length_3d(p_a, p_b) -> float:
    """True 3D length between two base-frame endpoints (mm)."""
    return float(np.linalg.norm(np.asarray(p_a, float) - np.asarray(p_b, float)))


def projected_length(p_a, p_b, view_axis=(0.0, 0.0, 1.0)) -> float:
    """Length of segment (p_a,p_b) as it PROJECTS onto the image plane of a camera
    whose optical axis is `view_axis` (base frame). This is what a depth-less 2D
    measurement would read. A near-vertical petiole under a top-down axis -> ~0.
    (Our depth pipeline does NOT suffer this; provided for the top-view-2D baseline.)"""
    seg = np.asarray(p_b, float) - np.asarray(p_a, float)
    ax = np.asarray(view_axis, float)
    ax = ax / (np.linalg.norm(ax) + 1e-12)
    perp = seg - np.dot(seg, ax) * ax          # component in the image plane
    return float(np.linalg.norm(perp))


def foreshortening_ratio(p_a, p_b, view_axis=(0.0, 0.0, 1.0)) -> float:
    """projected_length / true_length in [0,1]. 1 = seg ⟂ view axis (no foreshortening),
    0 = seg ∥ view axis (fully collapsed)."""
    L = segment_length_3d(p_a, p_b)
    return projected_length(p_a, p_b, view_axis) / L if L > 1e-9 else 0.0


# --------------------------------------------------- active frontal alignment plan

def frontal_align_camera(target_base, normal, standoff_mm: float = 250.0,
                         world_up=(0.0, 0.0, 1.0)) -> tuple[np.ndarray, np.ndarray]:
    """Camera pose that looks HEAD-ON at a surface: sit on the +normal side at
    `standoff_mm`, optical axis anti-parallel to the normal (so it faces the surface).

    Returns (C base-mm, R_cam_in_base). Feed to handeye.camera_pose_to_tcp(C, R, cfg)
    to get the TCP pose to command. `normal` should already be oriented toward the
    camera side (use fit_plane_normal(..., toward=current_cam)).
    """
    from vision.handeye import look_at_camera_pose
    T = np.asarray(target_base, float)
    n = np.asarray(normal, float)
    n = n / (np.linalg.norm(n) + 1e-12)
    C = T + n * standoff_mm                       # stand off along the normal
    R = look_at_camera_pose(C, T, world_up=world_up)   # +Z (optical) points C->T = -n
    return C, R


def frontal_align_tcp(target_base, normal, standoff_mm: float = 250.0,
                      cfg=None, world_up=(0.0, 0.0, 1.0)) -> list[float]:
    """Convenience: frontal-align camera -> TCP pose [x,y,z,rx,ry,rz] (mm/deg)."""
    from vision.handeye import camera_pose_to_tcp, load_handeye_config
    if cfg is None:
        cfg = load_handeye_config()
    C, R = frontal_align_camera(target_base, normal, standoff_mm, world_up)
    return camera_pose_to_tcp(C, R, cfg)


# ------------------------------------------------------------------- petiole len

def measure_petiole(depth, intr, R_bc, t_bc, px_base, px_leaf, *,
                    patch: int = 5) -> dict[str, Any]:
    """Phase-1 semi-auto petiole length from TWO clicked endpoints.

    px_base = (u,v) at the crown/soil (proximal) end; px_leaf = (u,v) at the leaf-blade
    base (distal). Returns length + both base-frame points + per-endpoint depth validity
    (so a top-view failure is visible as low validity at the crown).
    """
    p0 = pixel_to_base(*px_base, depth, intr, R_bc, t_bc, patch=patch)
    p1 = pixel_to_base(*px_leaf, depth, intr, R_bc, t_bc, patch=patch)
    v0 = endpoint_depth_validity(*px_base, depth, intr)
    v1 = endpoint_depth_validity(*px_leaf, depth, intr)
    ok = p0 is not None and p1 is not None
    return {
        "ok": ok,
        "petiole_len_mm": segment_length_3d(p0, p1) if ok else None,
        "p_base_mm": None if p0 is None else p0.tolist(),
        "p_leaf_mm": None if p1 is None else p1.tolist(),
        "depth_valid_base": v0, "depth_valid_leaf": v1,
    }


def measure_petiole_blade(depth, intr, R_bc, t_bc, px_base, px_leaf, px_tip, *,
                          patch: int = 5) -> dict[str, Any]:
    """Petiole + blade + the normalized ratio (LeafJ convention).

    px_base -> px_leaf = petiole (엽병), px_leaf -> px_tip = blade (엽신).
    ratio = petiole_len / blade_len (crops out cultivar/size -> etiolation signal).
    """
    pet = measure_petiole(depth, intr, R_bc, t_bc, px_base, px_leaf, patch=patch)
    p1 = pixel_to_base(*px_leaf, depth, intr, R_bc, t_bc, patch=patch)
    p2 = pixel_to_base(*px_tip, depth, intr, R_bc, t_bc, patch=patch)
    blade = segment_length_3d(p1, p2) if (p1 is not None and p2 is not None) else None
    ratio = (pet["petiole_len_mm"] / blade) if (pet["ok"] and blade and blade > 1e-6) else None
    return {**pet, "blade_len_mm": blade, "petiole_blade_ratio": ratio,
            "p_tip_mm": None if p2 is None else p2.tolist()}


# ---------------------------------------------------------------------- leaf area

def exg_mask(rgb_bgr: np.ndarray, thresh: float = 18.0) -> np.ndarray:
    """Excess-Green plant mask (2G-R-B > thresh). rgb is BGR (cv2)."""
    b = rgb_bgr[..., 0].astype(float)
    g = rgb_bgr[..., 1].astype(float)
    r = rgb_bgr[..., 2].astype(float)
    return (2.0 * g - r - b) > thresh


def leaf_area_cm2(mask: np.ndarray, depth, intr, *, normal=None,
                  view_axis=(0.0, 0.0, 1.0)) -> dict[str, Any]:
    """Real leaf area from a boolean mask + depth.

    Each valid masked pixel covers (z/fx)*(z/fy) mm² on the image plane at its depth
    -> sum = PROJECTED area (cm²). If `normal` is given, also returns a foreshortening-
    corrected TRUE area = projected / cos(angle(normal, view_axis)); with a frontally
    aligned view (normal ∥ view_axis) the correction ->1 and projected==true.
    """
    ds = float(intr.get("depth_scale", 0.001) or 0.001)
    z = _depth_mm(depth, ds)
    fx, fy = float(intr["fx"]), float(intr["fy"])
    m = np.asarray(mask, bool) & (z > 0)
    if not m.any():
        return {"projected_cm2": 0.0, "true_cm2": 0.0, "n_px": 0}
    zz = z[m]
    px_area_mm2 = (zz / fx) * (zz / fy)
    proj_cm2 = float(px_area_mm2.sum() / 100.0)
    true_cm2 = proj_cm2
    if normal is not None:
        n = np.asarray(normal, float); n /= (np.linalg.norm(n) + 1e-12)
        ax = np.asarray(view_axis, float); ax /= (np.linalg.norm(ax) + 1e-12)
        cos = max(abs(float(np.dot(n, ax))), 1e-2)
        true_cm2 = proj_cm2 / cos
    return {"projected_cm2": proj_cm2, "true_cm2": true_cm2, "n_px": int(m.sum())}


# --------------------------------------------------- AUTO petiole endpoints (seg)

def stem_masks(rgb_bgr: np.ndarray, model_path: str, *, conf: float = 0.25,
               imgsz: int = 640, stem_name: str = "stem") -> list[np.ndarray]:
    """Run a YOLO-seg checkpoint on one BGR frame → list of boolean instance masks
    (H,W) for the petiole/stem class. Reuses the same ultralytics API as detector.py.
    If the model has ONE class (single-class stem model) all masks are returned."""
    from ultralytics import YOLO
    model = YOLO(model_path)
    res = model.predict(rgb_bgr, conf=conf, imgsz=imgsz, verbose=False)[0]
    if res.masks is None:
        return []
    names = res.names
    H, W = rgb_bgr.shape[:2]
    out = []
    md = res.masks.data.cpu().numpy()                      # (N, h, w) in [0,1]
    cls = res.boxes.cls.cpu().numpy().astype(int) if res.boxes is not None else np.zeros(len(md), int)
    import cv2
    for m, c in zip(md, cls):
        if len(names) > 1 and str(names.get(int(c), "")).lower() != stem_name.lower():
            continue
        mm = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) > 0.5
        if mm.sum() >= 20:
            out.append(mm)
    return out


def petiole_endpoints_from_mask(mask: np.ndarray, depth, intr, R_bc, t_bc, *,
                                n_bins: int = 12, stride: int = 2) -> dict[str, Any]:
    """AUTO endpoints from ONE petiole/stem mask (no clicks, no skimage).

    Method: PCA on the mask's pixels → principal (long) axis → the two extreme-
    projection pixels are the endpoints. Both are deprojected; the LOWER base-z end
    is the crown/soil (proximal), the higher is the leaf (distal). Also returns a
    curve-aware length: deproject all mask pixels, bin along the 3D principal axis,
    median point per bin → polyline length (handles curved petioles; straight-line
    distance under-reads a curve — that gap is the box→seg evidence in the design).
    """
    ys, xs = np.where(mask)
    if xs.size < 10:
        return {"ok": False}
    px = np.column_stack([xs, ys]).astype(float)          # (u,v)
    c2 = px.mean(0)
    _, _, vh = np.linalg.svd(px - c2, full_matrices=False)
    axis2 = vh[0]                                          # long axis in image
    proj = (px - c2) @ axis2

    def _band_endpoint(low: bool, band_frac: float = 0.08):
        """A robust endpoint: within the extreme band (top/bottom `band_frac` along the
        long axis), pick the MOST-extreme pixel that actually has valid depth. The single
        extreme pixel is often a bare tip with no depth; the band gives a real point."""
        thr = np.percentile(proj, band_frac * 100 if low else (1 - band_frac) * 100)
        sel = proj <= thr if low else proj >= thr
        band = px[sel]
        bp = proj[sel]
        order = np.argsort(bp) if low else np.argsort(-bp)   # most extreme first
        for u, v in band[order]:
            p = pixel_to_base(float(u), float(v), depth, intr, R_bc, t_bc, patch=4)
            if p is not None:
                return np.array([u, v]), p
        return None, None

    e0_px, P0 = _band_endpoint(low=True)
    e1_px, P1 = _band_endpoint(low=False)
    if P0 is None or P1 is None:
        te0, te1 = px[int(np.argmin(proj))], px[int(np.argmax(proj))]
        return {"ok": False, "reason": "endpoint has no depth",
                "depth_valid": [endpoint_depth_validity(*te0, depth, intr),
                                endpoint_depth_validity(*te1, depth, intr)]}
    # orient: crown = lower base-z
    if P0[2] > P1[2]:
        P0, P1, e0_px, e1_px = P1, P0, e1_px, e0_px
    straight = segment_length_3d(P0, P1)
    # curve-aware polyline via 3D-axis binning
    ss = max(1, stride)
    allP = []
    for u, v in zip(xs[::ss], ys[::ss]):
        p = pixel_to_base(float(u), float(v), depth, intr, R_bc, t_bc, patch=2)
        if p is not None:
            allP.append(p)
    curve = straight
    if len(allP) >= n_bins:
        A = np.asarray(allP)
        cc = A.mean(0)
        _, _, vh3 = np.linalg.svd(A - cc, full_matrices=False)
        ax3 = vh3[0]
        t = (A - cc) @ ax3
        edges = np.linspace(t.min(), t.max(), n_bins + 1)
        meds = []
        for i in range(n_bins):
            sel = (t >= edges[i]) & (t <= edges[i + 1])
            if sel.any():
                meds.append(np.median(A[sel], axis=0))
        if len(meds) >= 2:
            M = np.asarray(meds)
            curve = float(np.sum(np.linalg.norm(np.diff(M, axis=0), axis=1)))
    return {
        "ok": True,
        "px_base": [float(e0_px[0]), float(e0_px[1])],
        "px_leaf": [float(e1_px[0]), float(e1_px[1])],
        "p_base_mm": P0.tolist(), "p_leaf_mm": P1.tolist(),
        "straight_len_mm": straight, "curve_len_mm": curve,
        "curviness": (curve / straight) if straight > 1e-6 else 1.0,
        "depth_valid_base": endpoint_depth_validity(*e0_px, depth, intr),
        "depth_valid_leaf": endpoint_depth_validity(*e1_px, depth, intr),
        "n_mask_px": int(xs.size),
    }


def auto_measure_petioles(rgb_bgr, depth, intr, R_bc, t_bc, model_path: str, *,
                          conf: float = 0.25, imgsz: int = 640,
                          max_curviness: float = 2.0, min_depth_valid: float = 0.3
                          ) -> list[dict[str, Any]]:
    """Full auto pass: stem seg → per-instance endpoints + length. One dict per petiole.

    Each result carries a `shape_ok` flag: a clean thin petiole has curviness (curve/
    straight) near 1 and both endpoints depth-supported. A blobby/branchy mask (e.g. an
    adult clump) has curviness >> 1 → shape_ok=False (reject as not-a-clean-petiole). This
    quality flag is what a seedling (separated petioles) should pass and an adult won't.

    NOTE: mixes detection error into the measurement — use for Phase-2/deployment and to
    ACCELERATE GT (auto-propose → human verify), NOT to prove the frontal-alignment claim
    (that needs human-verified endpoints, see design doc)."""
    masks = stem_masks(rgb_bgr, model_path, conf=conf, imgsz=imgsz)
    out = []
    for m in masks:
        r = petiole_endpoints_from_mask(m, depth, intr, R_bc, t_bc)
        if not r.get("ok"):
            continue
        r["shape_ok"] = bool(r["curviness"] <= max_curviness
                             and min(r["depth_valid_base"], r["depth_valid_leaf"]) >= min_depth_valid)
        out.append(r)
    return out


# --------------------------------------------------------------- self-test (CLI)

def _synthetic_roundtrip_test() -> None:
    """Prove the metric pipeline: build a synthetic near-vertical petiole of KNOWN
    length, render it into a top-down and a frontal camera (as depth+pixels), deproject
    from each, and show (a) depth-based length is recovered from BOTH views (no cosθ
    error when both endpoints have depth), while (b) a depth-LESS 2D read collapses under
    the top-down view — and (c) the top-down endpoint depth-validity is what really drops.
    """
    from vision.handeye import look_at_camera_pose
    intr = {"fx": 600.0, "fy": 600.0, "ppx": 320.0, "ppy": 240.0, "depth_scale": 0.001}
    H, W = 480, 640
    # petiole: crown at base, rising 70° from horizontal, length 80mm
    L_true = 80.0
    phi = np.radians(70.0)
    p_base = np.array([300.0, -320.0, 150.0])
    p_leaf = p_base + L_true * np.array([np.cos(phi), 0.0, np.sin(phi)])
    print(f"true petiole length = {L_true:.1f} mm, tilt {np.degrees(phi):.0f}° from horizontal")

    def render_and_measure(C, name):
        R_bc = look_at_camera_pose(C, 0.5 * (p_base + p_leaf))
        # base -> camera:  p_cam = R_bc.T @ (p_base - C)
        depth = np.zeros((H, W), np.uint16)
        px = []
        for P in (p_base, p_leaf):
            pc = R_bc.T @ (P - C)
            z = pc[2]
            u = intr["ppx"] + pc[0] / z * intr["fx"]
            v = intr["ppy"] + pc[1] / z * intr["fy"]
            ui, vi = int(round(u)), int(round(v))
            depth[max(0, vi - 3):vi + 4, max(0, ui - 3):ui + 4] = int(round(z))  # mm patch
            px.append((u, v))
        m = measure_petiole(depth, intr, R_bc, C, px[0], px[1])
        fr = foreshortening_ratio(p_base, p_leaf, view_axis=R_bc[:, 2])
        print(f"  [{name}] depth-3D len = {m['petiole_len_mm']:.1f} mm "
              f"(err {m['petiole_len_mm'] - L_true:+.1f}) | "
              f"2D-projected would read {fr * L_true:.1f} mm ({fr * 100:.0f}% of true) | "
              f"depth-valid crown/leaf = {m['depth_valid_base']:.2f}/{m['depth_valid_leaf']:.2f}")

    render_and_measure(np.array([300.0, -320.0, 600.0]), "TOP-DOWN")
    # frontal: stand off along a horizontal direction facing the petiole plane
    n_seg = np.array([np.sin(phi), 0.0, -np.cos(phi)])   # ⟂ to segment, horizontal-ish
    render_and_measure(0.5 * (p_base + p_leaf) + n_seg * 250.0, "FRONTAL")
    print("\n=> depth recovers true length from BOTH views IF both endpoints have depth.\n"
          "   The top-down FAILS in reality via occlusion + grazing depth dropout, which the\n"
          "   experiment quantifies with depth-validity (this synthetic scene has clean depth).")


def _session_demo(session_dir: str) -> None:
    """Load a real dome session frame-0, fit the plant-region normal, report LIA +
    projected leaf area (no clicks -> whole-plant ExG). Sanity check on real data."""
    import cv2
    import json
    sd = Path(session_dir)
    doc = json.loads((sd / "transforms.json").read_text(encoding="utf-8"))
    intr = intr_from_doc(doc)
    fr = doc["frames"][0]
    depth = cv2.imread(str(sd / fr["depth_file_path"]), cv2.IMREAD_UNCHANGED)
    rgb = cv2.imread(str(sd / fr["file_path"]))
    R_bc, t_bc = frame_transform(fr["transform_matrix"])
    from vision.session_io import _deproject_green
    pc_cam = _deproject_green(depth, rgb, intr, stride=4)
    pts_base = pc_cam @ R_bc.T + t_bc
    n, c = fit_plane_normal(pts_base, orient_up=True)
    area = leaf_area_cm2(exg_mask(rgb), depth, intr, normal=n, view_axis=R_bc[:, 2])
    print(f"session {sd.name} frame0: {pts_base.shape[0]} plant pts")
    print(f"  plant-plane normal {np.round(n,2)}  LIA {leaf_inclination_deg(n):.1f}°")
    print(f"  projected leaf area {area['projected_cm2']:.1f} cm²  "
          f"(foreshort-corrected {area['true_cm2']:.1f} cm²)  n_px {area['n_px']}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 2:
        _session_demo(sys.argv[1])
    else:
        _synthetic_roundtrip_test()
