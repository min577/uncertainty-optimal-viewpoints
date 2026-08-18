"""Depth-FREE multi-view endpoint triangulation for the robot-arm petiole track.

WHY (session 5, 2026-07-04): the D435 IR depth is unusable on strawberry petioles —
the thin, reddish, near-vertical stem returns valid depth on only 1-3% of its pixels
(IR passes through to the wall or is absorbed by dark soil). So per-frame depth
(growth_indices.measure_petiole) cannot measure 엽병장 on a real seedling.

This module measures the SAME endpoints WITHOUT any depth sensor: given the SAME
image point (crown, junction) observed in >=2 views with KNOWN robot poses, intersect
the back-projected rays (least squares) to recover the 3D point, then the petiole
length = distance between two triangulated endpoints. This plays to the robot's real
strength (precise, known eye-in-hand poses) and is immune to IR translucency.

Under COARSE hand-eye calibration the rays don't meet exactly; the spread of the
intersection IS the measurement uncertainty. `triangulate_ci` propagates pose + click
noise by Monte-Carlo into a confidence interval — this is the paper's "propagate
coarse-calib error into a CI" contribution, not a workaround.

Geometry needs PARALLAX: nearly co-located views give an ill-conditioned intersection.
`triangulation_condition` reports it; see `_view_spread_note` for the practical rule
(need >=30-45 deg angular spread / >=150 mm baseline at ~290 mm range for ~5 mm error).

Conventions match growth_indices / handeye:
  camera optical frame = OpenCV (+Z forward, +X right, +Y down).
  a view is (R_bc, t_bc): base<-camera, t_bc = camera centre in base (mm).
  from transforms.json:  R_bc, t_bc = growth_indices.frame_transform(frame["transform_matrix"]).
  pixel ray in base:  d = R_bc @ [(u-ppx)/fx, (v-ppy)/fy, 1].
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from vision import growth_indices as gi


# ------------------------------------------------------------------ ray building

def pixel_ray(u: float, v: float, intr: dict, R_bc: np.ndarray, t_bc: np.ndarray
              ) -> tuple[np.ndarray, np.ndarray]:
    """One image point + a view -> (origin C, unit direction d) of the ray in base mm.

    origin = camera centre (t_bc); direction = the back-projected pixel ray, rotated
    into the base frame and normalised. NO depth used.
    """
    fx, fy = float(intr["fx"]), float(intr["fy"])
    ppx, ppy = float(intr["ppx"]), float(intr["ppy"])
    d_cam = np.array([(u - ppx) / fx, (v - ppy) / fy, 1.0])
    d = np.asarray(R_bc, float) @ d_cam
    d = d / (np.linalg.norm(d) + 1e-12)
    return np.asarray(t_bc, float).copy(), d


# ------------------------------------------------------- least-squares intersection

def triangulate_rays(rays: Sequence[tuple[np.ndarray, np.ndarray]]) -> np.ndarray | None:
    """Closest point (base mm) to a set of rays [(origin, unit dir), ...].

    Minimises sum_i || (I - d_i d_i^T)(X - C_i) ||^2 -> normal equations A X = b with
    A = sum (I - d d^T), b = sum (I - d d^T) C. Needs >=2 rays with real parallax
    (else A is near-singular -> returns None).
    """
    if len(rays) < 2:
        return None
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for C, d in rays:
        d = np.asarray(d, float)
        d = d / (np.linalg.norm(d) + 1e-12)
        P = np.eye(3) - np.outer(d, d)          # projector onto plane ⟂ d
        A += P
        b += P @ np.asarray(C, float)
    # condition: smallest eigenvalue near 0 == all rays parallel (no parallax)
    w = np.linalg.eigvalsh(A)
    if w[0] < 1e-6 * max(w[-1], 1e-9):
        return None
    return np.linalg.solve(A, b)


def triangulate_point(obs: Sequence[tuple[float, float]], intr: dict,
                      views: Sequence[tuple[np.ndarray, np.ndarray]]) -> np.ndarray | None:
    """One endpoint seen as pixels `obs` across `views` [(R_bc, t_bc), ...] -> base 3D mm.

    len(obs) must equal len(views); pass None for a view where the point is not visible
    (that view is skipped). Needs >=2 valid observations.
    """
    rays = []
    for uv, (R_bc, t_bc) in zip(obs, views):
        if uv is None:
            continue
        rays.append(pixel_ray(uv[0], uv[1], intr, R_bc, t_bc))
    return triangulate_rays(rays)


def ray_residuals_mm(point: np.ndarray, obs, intr, views) -> list[float]:
    """Perpendicular distance (mm) from a triangulated point to each contributing ray.
    Large residuals flag a mis-click / bad correspondence / bad pose in that view."""
    out = []
    X = np.asarray(point, float)
    for uv, (R_bc, t_bc) in zip(obs, views):
        if uv is None:
            continue
        C, d = pixel_ray(uv[0], uv[1], intr, R_bc, t_bc)
        out.append(float(np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (X - C))))
    return out


def triangulation_condition(obs, intr, views) -> float:
    """Parallax health in [0,1]: eig_min/eig_max of the normal matrix. ~0 = views too
    co-located (ill-posed, like the current 5-frame dome); higher = well spread."""
    rays = [pixel_ray(uv[0], uv[1], intr, R, t)
            for uv, (R, t) in zip(obs, views) if uv is not None]
    if len(rays) < 2:
        return 0.0
    A = sum((np.eye(3) - np.outer(d, d)) for _, d in rays)
    w = np.linalg.eigvalsh(A)
    return float(max(w[0], 0.0) / max(w[-1], 1e-12))


# ---------------------------------------------------------- Monte-Carlo confidence

def triangulate_ci(obs, intr, views, *, click_px: float = 1.0, pose_mm: float = 3.0,
                   pose_deg: float = 1.0, n: int = 500, seed: int = 0
                   ) -> dict[str, Any]:
    """Triangulate + propagate click & pose (coarse-calib) noise into a CI.

    Perturbs every observation by N(0, click_px) pixels and every view's centre by
    N(0, pose_mm) mm and orientation by ~pose_deg deg, re-triangulates `n` times, and
    returns the point estimate with a per-axis std + a 95% radial interval. The pose
    perturbation is what turns 'our calibration is coarse' into an honest error bar.
    """
    rng = np.random.default_rng(seed)
    base = triangulate_point(obs, intr, views)
    if base is None:
        return {"ok": False, "reason": "degenerate (need >=2 spread views)"}
    samples = []
    for _ in range(n):
        rays = []
        for uv, (R_bc, t_bc) in zip(obs, views):
            if uv is None:
                continue
            up = (uv[0] + rng.normal(0, click_px), uv[1] + rng.normal(0, click_px))
            t_p = np.asarray(t_bc, float) + rng.normal(0, pose_mm, 3)
            R_p = _perturb_rot(np.asarray(R_bc, float), rng, pose_deg)
            rays.append(pixel_ray(up[0], up[1], intr, R_p, t_p))
        X = triangulate_rays(rays)
        if X is not None:
            samples.append(X)
    S = np.asarray(samples)
    d = np.linalg.norm(S - base, axis=1)
    return {
        "ok": True,
        "point_mm": base.tolist(),
        "std_mm": S.std(0).tolist(),
        "radial_p95_mm": float(np.percentile(d, 95)),
        "n_ok": int(S.shape[0]),
    }


def _perturb_rot(R: np.ndarray, rng, deg: float) -> np.ndarray:
    """Right-multiply R by a small random rotation of ~`deg` (Rodrigues)."""
    ax = rng.normal(size=3)
    ax /= (np.linalg.norm(ax) + 1e-12)
    th = np.radians(rng.normal(0, deg))
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    dR = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)
    return R @ dR


# ------------------------------------------------------------------ petiole length

def measure_petiole_triangulated(crown_obs, junction_obs, intr, views, *,
                                 tip_obs=None, **ci_kw) -> dict[str, Any]:
    """엽병장 from multi-view triangulation (NO depth).

    crown_obs / junction_obs / tip_obs = lists of (u,v) (or None per view) for the same
    landmark across `views`. Returns petiole length + a Monte-Carlo CI on the length,
    each endpoint's 3D + ray-residual, and the parallax condition (so a too-clustered
    capture is flagged rather than silently returning a bad number).
    """
    p0 = triangulate_point(crown_obs, intr, views)
    p1 = triangulate_point(junction_obs, intr, views)
    if p0 is None or p1 is None:
        return {"ok": False, "reason": "an endpoint has <2 spread views",
                "condition_crown": triangulation_condition(crown_obs, intr, views),
                "condition_junction": triangulation_condition(junction_obs, intr, views)}
    length = gi.segment_length_3d(p0, p1)
    ci0 = triangulate_ci(crown_obs, intr, views, **ci_kw)
    ci1 = triangulate_ci(junction_obs, intr, views, **ci_kw)
    # length CI via independent endpoint jitter (upper bound; endpoints share pose noise
    # so this is conservative — fine for a reviewer-facing error bar)
    len_p95 = float(np.hypot(ci0.get("radial_p95_mm", 0.0), ci1.get("radial_p95_mm", 0.0)))
    out = {
        "ok": True,
        "petiole_len_mm": length,
        "petiole_len_p95_mm": len_p95,
        "p_crown_mm": p0.tolist(), "p_junction_mm": p1.tolist(),
        "crown_ci": ci0, "junction_ci": ci1,
        "crown_resid_mm": ray_residuals_mm(p0, crown_obs, intr, views),
        "junction_resid_mm": ray_residuals_mm(p1, junction_obs, intr, views),
        "condition_crown": triangulation_condition(crown_obs, intr, views),
        "condition_junction": triangulation_condition(junction_obs, intr, views),
    }
    if tip_obs is not None:
        p2 = triangulate_point(tip_obs, intr, views)
        if p2 is not None:
            blade = gi.segment_length_3d(p1, p2)
            out["blade_len_mm"] = blade
            out["petiole_blade_ratio"] = length / blade if blade > 1e-6 else None
            out["p_tip_mm"] = p2.tolist()
    return out


# ---------------------------------------------------------------- session loading

def load_views(session_dir: str) -> tuple[dict, list[tuple[np.ndarray, np.ndarray]], list[str]]:
    """A transforms.json dome -> (intr, [(R_bc,t_bc),...], [image_path,...]).

    The image paths let a caller (a multi-view clicker) show each view to collect the
    SAME endpoint across frames. Poses reuse growth_indices.frame_transform.
    """
    sd = Path(session_dir)
    doc = json.loads((sd / "transforms.json").read_text(encoding="utf-8"))
    intr = gi.intr_from_doc(doc)
    views, imgs = [], []
    for fr in doc["frames"]:
        views.append(gi.frame_transform(fr["transform_matrix"]))
        imgs.append(str(sd / fr["file_path"]))
    return intr, views, imgs


def view_spread(views: Sequence[tuple[np.ndarray, np.ndarray]]) -> dict[str, float]:
    """Baseline + optical-axis spread of a capture — the go/no-go for triangulation.
    max_baseline_mm and max_axis_angle_deg; see `_view_spread_note` for thresholds."""
    Cs = np.array([np.asarray(t, float) for _, t in views])
    axes = [np.asarray(R, float)[:, 2] for R, _ in views]      # +Z optical axis
    max_b = 0.0
    max_a = 0.0
    for i in range(len(views)):
        for j in range(i + 1, len(views)):
            max_b = max(max_b, float(np.linalg.norm(Cs[i] - Cs[j])))
            c = float(np.clip(np.dot(axes[i], axes[j]), -1, 1))
            max_a = max(max_a, float(np.degrees(np.arccos(c))))
    return {"max_baseline_mm": max_b, "max_axis_angle_deg": max_a, "n_views": len(views)}


_view_spread_note = (
    "Triangulation rule of thumb at ~290 mm range (0.5 px click, 3 mm pose noise): "
    "7deg/35mm baseline -> ~20 mm err (BAD), 15deg/76mm -> ~10 mm, 30deg/150mm -> ~5 mm, "
    "45deg/222mm -> ~4 mm. Aim for >=30-45 deg axis spread AND >=150 mm baseline."
)


# --------------------------------------------------------------- self-test (CLI)

def _synthetic_test() -> None:
    """Build a known petiole, render its endpoints into N views spread over an arc,
    triangulate WITHOUT depth, and show recovered length + CI vs the true 80 mm — for
    both the CURRENT too-clustered capture (~7 deg) and a proper wide arc (~45 deg)."""
    from vision.handeye import look_at_camera_pose
    intr = {"fx": 629.0, "fy": 629.0, "ppx": 647.0, "ppy": 360.0}
    rng = np.random.default_rng(0)

    L_true = 80.0
    phi = np.radians(70.0)                                   # near-vertical petiole
    p_crown = np.array([230.0, -210.0, 250.0])
    p_junc = p_crown + L_true * np.array([np.cos(phi), 0.0, np.sin(phi)])
    center = 0.5 * (p_crown + p_junc)
    R_range = 290.0
    print(f"true petiole = {L_true:.1f} mm, tilt {np.degrees(phi):.0f}deg, range ~{R_range:.0f} mm")
    print(_view_spread_note + "\n")

    def make_views(arc_deg, n=5, pose_mm=3.0, pose_deg=1.0, click_px=0.5):
        views, crown_px, junc_px = [], [], []
        for k in range(n):
            th = np.radians(-arc_deg / 2 + arc_deg * k / (n - 1)) if n > 1 else 0.0
            C = center + R_range * np.array([np.sin(th), 0.0, -np.cos(th)])
            R = look_at_camera_pose(C, center, world_up=(0.0, 1.0, 0.0))
            for P, store in ((p_crown, crown_px), (p_junc, junc_px)):
                pc = R.T @ (P - C)                          # base -> camera (OpenCV)
                u = intr["ppx"] + pc[0] / pc[2] * intr["fx"] + rng.normal(0, click_px)
                v = intr["ppy"] + pc[1] / pc[2] * intr["fy"] + rng.normal(0, click_px)
                store.append((u, v))
            # KNOWN pose handed to triangulation is corrupted = coarse calib
            C_c = C + rng.normal(0, pose_mm, 3)
            R_c = _perturb_rot(R, rng, pose_deg)
            views.append((R_c, C_c))
        return views, crown_px, junc_px

    for arc in (7.0, 15.0, 30.0, 45.0):
        views, crown_px, junc_px = make_views(arc)
        sp = view_spread([(R, t) for R, t in views])
        r = measure_petiole_triangulated(crown_px, junc_px, intr, views,
                                         click_px=0.5, pose_mm=3.0, pose_deg=1.0, n=400)
        err = r["petiole_len_mm"] - L_true
        print(f"arc {arc:4.0f}deg | baseline {sp['max_baseline_mm']:4.0f}mm "
              f"axis-spread {sp['max_axis_angle_deg']:4.1f}deg | "
              f"len {r['petiole_len_mm']:5.1f}mm (err {err:+5.1f}) "
              f"±{r['petiole_len_p95_mm']:4.1f}(p95) | "
              f"cond {r['condition_crown']:.3f} | "
              f"max ray-resid {max(r['crown_resid_mm'] + r['junction_resid_mm']):.1f}mm")
    print("\n=> wide arc (>=30deg) recovers ~80 mm within a few mm; the 7deg (current "
          "capture) is both biased and has a huge CI. NEED a wider taught path.")


def _session_demo(session_dir: str) -> None:
    """Report a real dome's view spread + triangulation health (no endpoints needed)."""
    intr, views, imgs = load_views(session_dir)
    sp = view_spread(views)
    print(f"session {Path(session_dir).name}: {sp['n_views']} views | "
          f"max baseline {sp['max_baseline_mm']:.0f} mm | "
          f"max axis spread {sp['max_axis_angle_deg']:.1f} deg")
    ok = sp["max_axis_angle_deg"] >= 30 and sp["max_baseline_mm"] >= 150
    print(("  OK for triangulation." if ok else
           "  TOO CLUSTERED for reliable triangulation — re-teach a wider path.")
          + " " + _view_spread_note)


if __name__ == "__main__":
    import sys
    try:                                    # Windows console cp949 -> force utf-8 for ± / 한글
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    if len(sys.argv) >= 2:
        _session_demo(sys.argv[1])
    else:
        _synthetic_test()
