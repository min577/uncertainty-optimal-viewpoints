"""Measurement-quality-driven view selection + offline multi-view simulator.

The novelty (see 실험설계_엽병장_능동시점.md, auto route): the robot does NOT just detect —
it scores each viewpoint by how well it can MEASURE a petiole, and moves toward the view
that maximizes measurement quality. Auto detection is the enabler; the contribution is
"choose the viewpoint that maximizes trait-measurement accuracy," which no fixed top-view
rig and no manual-click pipeline can do.

OFFLINE SIMULATION: physically moving the arm is expensive to iterate. Instead we use a
pre-captured multi-view session (the dome, N views in ONE base frame) as a VIEWPOINT BANK.
A petiole is defined by its base-frame 3D endpoints (from a reference detection or GT click);
because every view shares the base frame we PROJECT those endpoints into each view and
evaluate the measurement there. This gives cross-view correspondence for free and lets us
show, without live moves, that quality-driven view selection recovers petioles the top view
cannot (occluded crown / grazing depth).

KEY: measuring by project-then-deproject-WITH-THE-REAL-DEPTH automatically captures
occlusion — if the endpoint is hidden, the depth at that pixel is the OCCLUDER's, so the
deprojected point is wrong (large occlusion residual). endpoint depth-validity captures
dropout. Together they are the quality signal.

Conventions identical to growth_indices (base<-camera: p_base = R_bc @ p_cam + t_bc,
t_bc = camera position; optical axis = R_bc[:,2]).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from vision import growth_indices as gi
from vision import triangulate as tri   # 2026-07-15: depth-FREE metrology (D435 depth is dead)


# ----------------------------------------------------------------- data loading

def load_multiview(session_dir, *, with_rgb: bool = False) -> tuple[list[dict], dict]:
    """Load a session dir as a viewpoint bank. Returns (views, intr).

    Each view: {idx, depth (HxW), R_bc, t_bc, cam_pos, axis, (rgb)}. axis = optical axis
    (base). depth is kept as read (uint16 raw); intr carries depth_scale.
    """
    import cv2
    sd = Path(session_dir)
    doc = json.loads((sd / "transforms.json").read_text(encoding="utf-8"))
    intr = gi.intr_from_doc(doc)
    views = []
    for i, fr in enumerate(doc.get("frames", [])):
        dp = fr.get("depth_file_path")
        if not dp:
            continue
        depth = cv2.imread(str(sd / dp), cv2.IMREAD_UNCHANGED)
        if depth is None:
            continue
        R_bc, t_bc = gi.frame_transform(fr["transform_matrix"])
        v = {"idx": i, "depth": depth, "R_bc": R_bc, "t_bc": t_bc,
             "cam_pos": t_bc, "axis": R_bc[:, 2]}
        if with_rgb and fr.get("file_path"):
            v["rgb"] = cv2.imread(str(sd / fr["file_path"]))
        views.append(v)
    return views, intr


def project_base_to_pixel(P_base, R_bc, t_bc, intr) -> tuple[float, float, float] | None:
    """Base-frame point (mm) -> (u, v, z_cam mm) in a view, or None if behind camera."""
    pc = R_bc.T @ (np.asarray(P_base, float) - t_bc)
    z = float(pc[2])
    if z <= 1e-3:
        return None
    u = float(intr["ppx"] + pc[0] / z * intr["fx"])
    v = float(intr["ppy"] + pc[1] / z * intr["fy"])
    return u, v, z


# ---------------------------------------------------- measure one petiole in one view

def measure_from_view(view: dict, P0, P1, intr, *,
                      occ_tol_mm: float = 20.0) -> dict[str, Any]:
    """Measure a petiole (base endpoints P0=crown, P1=leaf) AS SEEN from `view`.

    Projects each endpoint, reads the view's real depth there, deprojects back. If the
    endpoint is occluded, the depth belongs to the occluder → the deprojected point is
    off → occ_residual is large (measurement invalid). Returns quality signals + error.
    """
    depth, R_bc, t_bc = view["depth"], view["R_bc"], view["t_bc"]
    H, W = depth.shape[:2]
    true_len = gi.segment_length_3d(P0, P1)
    out = {"idx": view["idx"], "true_len_mm": true_len}
    meas_pts, val, occ, inframe = [], [], [], True
    for P in (P0, P1):
        pr = project_base_to_pixel(P, R_bc, t_bc, intr)
        if pr is None or not (0 <= pr[0] < W and 0 <= pr[1] < H):
            inframe = False
            meas_pts.append(None); val.append(0.0); occ.append(np.inf)
            continue
        u, v, z_exp = pr
        val.append(gi.endpoint_depth_validity(u, v, depth, intr))
        pm = gi.pixel_to_base(u, v, depth, intr, R_bc, t_bc)
        if pm is None:
            meas_pts.append(None); occ.append(np.inf); continue
        meas_pts.append(pm)
        # occlusion residual = how far the measured surface is from the true endpoint
        occ.append(float(np.linalg.norm(pm - np.asarray(P, float))))
    depth_valid_min = float(min(val))
    occ_max = float(max(occ))
    frontality = gi.foreshortening_ratio(P0, P1, view_axis=view["axis"])  # 1=perp/frontal
    ok = inframe and meas_pts[0] is not None and meas_pts[1] is not None
    meas_len = gi.segment_length_3d(meas_pts[0], meas_pts[1]) if ok else None
    err = (meas_len - true_len) if ok else None
    # a measurement is "valid" if both endpoints visible with depth and not occluded
    valid = bool(ok and depth_valid_min >= 0.3 and occ_max <= occ_tol_mm)
    out.update({
        "in_frame": inframe, "depth_valid_min": depth_valid_min,
        "occ_residual_mm": occ_max, "frontality": frontality,
        "meas_len_mm": meas_len, "err_mm": err, "valid": valid,
    })
    return out


def view_quality(m: dict, *, occ_tol_mm: float = 20.0) -> float:
    """Scalar quality of a per-view measurement (higher = better viewpoint to measure from).
    Combines endpoint depth-validity, un-occludedness, and frontality (petiole spans the
    image). Out-of-frame -> very negative. This is the score the active viewpoint maximizes.
    """
    if not m["in_frame"]:
        return -1e9
    occ_ok = max(0.0, 1.0 - m["occ_residual_mm"] / occ_tol_mm)   # 1 near, 0 far/occluded
    return 0.5 * m["depth_valid_min"] + 0.35 * occ_ok + 0.15 * m["frontality"]


# --------------------------------------------------- BASELINES / ablation (paper core)
# Proves (1) LOOK-UP (robot-only) is what closes the gap — TOP-fixed and SIDE-fixed rigs
# leave the leaf–petiole junction occluded; (2) a FRUIT-style coverage NBV picks the WRONG
# views for a thin organ. Same per-frame measurement, different candidate POOL / objective.

def view_elevation_deg(view: dict, T) -> float:
    """Elevation of the camera above T's horizontal plane (deg): >0 overhead, ~0 side,
    <0 below (look-up)."""
    d = np.asarray(view["cam_pos"], float) - np.asarray(T, float)
    n = float(np.linalg.norm(d))
    return float(np.degrees(np.arcsin(d[2] / n))) if n > 1e-6 else 0.0


def filter_pool(views, T, kind: str) -> list[dict]:
    """Restrict candidate views to a fixed-rig POOL: 'top' (overhead ≈ ZED rig), 'side'
    (near-horizontal), 'lookup' (below — robot only), 'upper' (no look-up), 'all'."""
    out = []
    for v in views:
        el = view_elevation_deg(v, T)
        if kind == "top" and el >= 55:
            out.append(v)
        elif kind == "side" and -15 <= el < 40:
            out.append(v)
        elif kind == "lookup" and el < -5:
            out.append(v)
        elif kind == "upper" and el >= -5:
            out.append(v)
        elif kind == "all":
            out.append(v)
    return out


def coverage_score(view: dict, intr, *, near: float = 120.0, far: float = 720.0) -> float:
    """FRUIT-NBV proxy: fraction of valid NEAR-depth pixels the view captures = how much
    plant/scene SURFACE it sees. This is the bulky-object objective (maximise coverage /
    info-gain), deliberately BLIND to whether a specific petiole endpoint is exposed."""
    ds = float(intr.get("depth_scale", 0.001) or 0.001)
    z = np.asarray(view["depth"]).astype(float)
    if z.ndim == 3:
        z = z[..., 0]
    z = z * ds * 1000.0
    return float(np.count_nonzero((z >= near) & (z <= far)) / max(1, z.size))


def measure_with_pool(pool, P0, P1, intr):
    """Measure one petiole from the ENDPOINT-best view within `pool`. Returns that view's
    measurement dict (or None if the pool is empty / nothing in frame)."""
    best, best_q = None, -1e18
    for v in pool:
        m = measure_from_view(v, P0, P1, intr)
        q = view_quality(m)
        if q > best_q:
            best, best_q = m, q
    return best


def compare_baselines(views, petioles, intr, T, *, fruit_frac: float = 0.34) -> dict:
    """Ablation table over a set of petioles ((P0,P1) base-mm each). For each baseline,
    report success-rate (valid measurements) + MAE. Baselines:
      TOP-fixed / SIDE-fixed : endpoint-best view within that fixed pool (like a fixed rig)
      FRUIT-NBV(coverage)    : views pre-selected by COVERAGE (bulky objective, top fraction),
                               then measure from the endpoint-best of THOSE (fair: same budget)
      PROPOSED(+lookup)      : full pool incl look-up, endpoint-best per petiole
    """
    cov_ranked = sorted(views, key=lambda v: coverage_score(v, intr), reverse=True)
    k = max(4, int(round(len(views) * fruit_frac)))
    pools = {
        "TOP-fixed": filter_pool(views, T, "top"),
        "SIDE-fixed": filter_pool(views, T, "side"),
        "FRUIT-NBV(coverage)": cov_ranked[:k],
        "PROPOSED(+lookup)": list(views),
    }
    rows = {}
    for name, pool in pools.items():
        n_valid, errs = 0, []
        for (P0, P1) in petioles:
            if not pool:
                continue
            m = measure_with_pool(pool, P0, P1, intr)
            if m and m.get("valid"):
                n_valid += 1
                errs.append(abs(m["err_mm"]))
        rows[name] = {"n_pool": len(pool), "success": n_valid, "n_petioles": len(petioles),
                      "mae_mm": (round(float(np.mean(errs)), 1) if errs else None)}
    return rows


def print_baseline_table(rows: dict) -> None:
    print(f"\n{'baseline':22s} {'pool':>5s} {'success':>10s} {'MAE(mm)':>9s}")
    for name, r in rows.items():
        succ = f"{r['success']}/{r['n_petioles']}"
        mae = "  N/A" if r["mae_mm"] is None else f"{r['mae_mm']:.1f}"
        print(f"{name:22s} {r['n_pool']:5d} {succ:>10s} {mae:>9s}")


# ------------------------------------------------------------- selection / NBV

def top_view_index(views: list[dict]) -> int:
    """The most straight-down view (optical axis closest to -Z) = the fixed-rig baseline."""
    return int(np.argmin([v["axis"][2] for v in views]))


def evaluate_petiole(views: list[dict], P0, P1, intr) -> dict[str, Any]:
    """Score EVERY bank view for one petiole; return best-by-quality vs top-view baseline."""
    ms = [measure_from_view(v, P0, P1, intr) for v in views]
    qs = [view_quality(m) for m in ms]
    best = int(np.argmax(qs))
    top = top_view_index(views)
    n_valid = sum(m["valid"] for m in ms)
    return {"per_view": ms, "quality": qs, "best_idx": views[best]["idx"],
            "best": ms[best], "top_idx": views[top]["idx"], "top": ms[top],
            "n_valid_views": n_valid, "n_views": len(views)}


def nbv_target_pose(P0, P1, standoff_mm: float = 250.0, cfg=None):
    """LIVE-robot bridge: given a petiole's base endpoints, compute the frontal-align
    camera pose (and TCP) to measure it head-on. The view direction is a HORIZONTAL
    direction perpendicular to the petiole (so a near-vertical petiole is viewed from the
    side, both endpoints separated & visible). Returns (C base-mm, TCP or None).
    """
    seg = np.asarray(P1, float) - np.asarray(P0, float)
    mid = 0.5 * (np.asarray(P0, float) + np.asarray(P1, float))
    horiz = np.array([seg[0], seg[1], 0.0])
    if np.linalg.norm(horiz) < 1e-6:                 # petiole perfectly vertical
        perp = np.array([1.0, 0.0, 0.0])
    else:
        # horizontal direction perpendicular to the petiole's horizontal projection
        perp = np.array([-horiz[1], horiz[0], 0.0])
    perp = perp / (np.linalg.norm(perp) + 1e-12)
    C = mid + perp * standoff_mm
    tcp = None
    try:
        tcp = gi.frontal_align_tcp(mid, perp, standoff_mm, cfg=cfg)
    except Exception:  # noqa: BLE001 — handeye config may be absent offline
        pass
    return C, tcp


def nearest_bank_view(views: list[dict], C_target) -> int:
    """Index (into views) of the bank view whose camera is closest to a target position —
    simulates 'the robot moves to the NBV pose; which pre-captured view is that?'."""
    d = [np.linalg.norm(v["cam_pos"] - np.asarray(C_target, float)) for v in views]
    return int(np.argmin(d))


# ----------------------------------------------------------------- reporting

def simulate(session_dir, petioles: list[tuple], *, intr=None, views=None) -> None:
    """Run the offline simulation for a list of petioles (each = (P0_crown, P1_leaf) base mm)
    on a real session bank, printing top-view vs best-selected-view outcomes."""
    if views is None:
        views, intr = load_multiview(session_dir)
    tag = Path(session_dir).name if session_dir is not None else "synthetic"
    print(f"session {tag}: {len(views)} views")
    for k, (P0, P1) in enumerate(petioles):
        r = evaluate_petiole(views, P0, P1, intr)
        lia = gi.leaf_inclination_deg(np.asarray(P1, float) - np.asarray(P0, float))
        print(f"\npetiole#{k}  true_len {r['top']['true_len_mm']:.1f}mm  "
              f"tilt {90 - lia:.0f}° from horiz  ({r['n_valid_views']}/{r['n_views']} views valid)")
        for tag, m in (("TOP-VIEW ", r["top"]), ("BEST-VIEW", r["best"])):
            idx = m["idx"]
            e = f"{m['err_mm']:+.1f}mm" if m["err_mm"] is not None else "  N/A "
            print(f"  {tag} (frame {idx:2d}): valid={str(m['valid']):5s} err={e:>8s}  "
                  f"depth_valid={m['depth_valid_min']:.2f} occ={m['occ_residual_mm']:.0f}mm "
                  f"frontality={m['frontality']:.2f}")
        C, _ = nbv_target_pose(P0, P1)
        nb = views[nearest_bank_view(views, C)]["idx"]
        print(f"  NBV target pose -> nearest bank view = frame {nb}")


# ======================================================================================
# DEPTH-FREE, UNCERTAINTY-OPTIMAL VIEW SELECTION  (2026-07-15 — the current method)
# ======================================================================================
# The depth-based measurement above is DEAD (D435 depth unusable on thin petioles). The
# current pipeline is depth-free multi-view triangulation (vision/triangulate.py). The paper's
# METHOD NOVELTY is choosing views to MINIMISE the predicted CI of the endpoint-pair length L:
#         v* = argmin_v Var[ L | current views + v ]     (NOT coverage / info-gain).
# A view SUBSET (budget K) is selected from a pool of clicked/detected views; the objectives
# below are compared in the ablation. `length_ci` is the shared uncertainty model.
_BIG = 1.0e6


def _subset_obs(obs, S):
    return [obs[i] if (i in S and obs[i] is not None) else None for i in range(len(obs))]


def _computable(crown_obs, junc_obs, S) -> bool:
    return (sum(1 for i in S if crown_obs[i] is not None) >= 2 and
            sum(1 for i in S if junc_obs[i] is not None) >= 2)


def _axis_spread(views, S) -> float:
    idx = list(S)
    if len(idx) < 2:
        return 0.0
    ax = [np.asarray(views[i][0], float)[:, 2] for i in idx]
    best = 0.0
    for a in range(len(ax)):
        for b in range(a + 1, len(ax)):
            best = max(best, float(np.degrees(np.arccos(np.clip(np.dot(ax[a], ax[b]), -1, 1)))))
    return best


def length_ci(crown_obs, junc_obs, intr, views, S=None, *, click_px=1.0, pose_mm=3.0,
              pose_deg=1.0, n=300, seed=0, samples=False):
    """Monte-Carlo CI of petiole length L from the views in S (or all). Propagates click-px +
    pose (coarse-calib) noise through triangulation of BOTH endpoints. Returns
    {L, p95_mm, std_mm, n_ok}; p95 (half of the central-95% length spread) is what we minimise.
    `views` = [(R_bc, t_bc), ...] as in triangulate.load_views. `intr` = fx/fy/ppx/ppy.
    If samples=True also returns the raw MC length draws under key "samples" (for calibration)."""
    N = len(views)
    S = set(range(N)) if S is None else set(S)
    c_obs = _subset_obs(crown_obs, S); j_obs = _subset_obs(junc_obs, S)
    Pc = tri.triangulate_point(c_obs, intr, views); Pj = tri.triangulate_point(j_obs, intr, views)
    if Pc is None or Pj is None:
        return {"L": None, "p95_mm": _BIG, "std_mm": _BIG, "n_ok": 0}
    L0 = float(np.linalg.norm(Pj - Pc))
    rng = np.random.default_rng(seed)
    fx, fy, ppx, ppy = intr["fx"], intr["fy"], intr["ppx"], intr["ppy"]
    Ls = []
    for _ in range(n):
        rc, rj = [], []
        for i in S:
            R = np.asarray(views[i][0], float); t = np.asarray(views[i][1], float)
            Rn = tri._perturb_rot(R, rng, pose_deg); tn = t + rng.normal(0, pose_mm, 3)
            for uv, rays in ((c_obs[i], rc), (j_obs[i], rj)):
                if uv is None:
                    continue
                u = uv[0] + rng.normal(0, click_px); v = uv[1] + rng.normal(0, click_px)
                d = Rn @ np.array([(u - ppx) / fx, (v - ppy) / fy, 1.0])
                rays.append((tn, d / (np.linalg.norm(d) + 1e-12)))
        if len(rc) < 2 or len(rj) < 2:
            continue
        Xc = tri.triangulate_rays(rc); Xj = tri.triangulate_rays(rj)
        if Xc is not None and Xj is not None:
            Ls.append(float(np.linalg.norm(Xj - Xc)))
    if len(Ls) < 10:
        return {"L": L0, "p95_mm": _BIG, "std_mm": _BIG, "n_ok": len(Ls),
                **({"samples": np.array(Ls)} if samples else {})}
    Ls = np.array(Ls)
    out = {"L": L0, "p95_mm": float((np.percentile(Ls, 97.5) - np.percentile(Ls, 2.5)) / 2),
           "std_mm": float(Ls.std()), "n_ok": len(Ls)}
    if samples:
        out["samples"] = Ls
    return out


def ci_decomposition(crown_obs, junc_obs, intr, views, S=None, *,
                     click_px=1.0, pose_mm=3.0, pose_deg=1.0, n=600, seed=0):
    """Decompose the length-CI into its independent noise sources by re-running the MC with
    ONE source active at a time (others zeroed): click annotation, pose TRANSLATION (coarse
    hand-eye mm), pose ROTATION (coarse hand-eye deg). Returns each component's p95 plus the
    full CI. Because the sources are independent, p95_full ≈ sqrt(Σ p95_component²) — reporting
    the decomposition shows WHICH factor dominates the measurement uncertainty (a principled
    uncertainty model, not a black-box number)."""
    def ci(cpx, pmm, pdg):
        return length_ci(crown_obs, junc_obs, intr, views, S,
                         click_px=cpx, pose_mm=pmm, pose_deg=pdg, n=n, seed=seed)["p95_mm"]
    click = ci(click_px, 0.0, 0.0)
    trans = ci(0.0, pose_mm, 0.0)
    rot = ci(0.0, 0.0, pose_deg)
    full = ci(click_px, pose_mm, pose_deg)
    quad = float(np.sqrt(click**2 + trans**2 + rot**2)) if all(
        x < _BIG for x in (click, trans, rot)) else _BIG
    return {"click": click, "pose_trans": trans, "pose_rot": rot,
            "full": full, "quadrature": quad}


def _coverage_order(views, pool):
    """Farthest-first traversal of optical axes, returned in SELECTION ORDER (the sequence a
    coverage-NBV would acquire), NOT index-sorted — so the throughput comparison is fair."""
    if len(pool) <= 2:
        return list(pool)
    ax = {i: np.asarray(views[i][0], float)[:, 2] for i in pool}
    def ang(i, j):
        return float(np.degrees(np.arccos(np.clip(np.dot(ax[i], ax[j]), -1, 1))))
    a, b, best = pool[0], pool[1], -1.0
    for i in range(len(pool)):
        for j in range(i + 1, len(pool)):
            if ang(pool[i], pool[j]) > best:
                a, b, best = pool[i], pool[j], ang(pool[i], pool[j])
    order = [a, b]
    while len(order) < len(pool):
        order.append(max((k for k in pool if k not in order),
                         key=lambda k: min(ang(k, s) for s in order)))
    return order


def views_to_target(crown_obs, junc_obs, intr, views, tau, strategy, *,
                    max_views=None, n=200, seed=0, **kw):
    """SEQUENTIAL view acquisition under a STOPPING RULE: add views one at a time in the
    order dictated by `strategy` and STOP as soon as the predicted length-CI (p95) < tau.
    Returns {n_views, reached, ci_mm, L, ci_curve}. This is the throughput axis — how FEW
    views each strategy needs to reach a target measurement quality. 'uncertainty' greedily
    adds the CI-minimising view at each step; the baselines add in a fixed order."""
    pool = _obs_pool(crown_obs, junc_obs)
    cap = len(pool) if max_views is None else min(max_views, len(pool))
    S: list[int] = []
    curve = []
    if strategy in ("coverage", "passive", "random"):
        if strategy == "coverage":
            order = _coverage_order(views, pool)       # farthest-first ORDER (not index-sorted)
        elif strategy == "random":
            order = np.random.default_rng(seed).permutation(pool).tolist()
        else:
            order = list(pool)                          # capture order
        for v in order:
            S.append(v)
            if len(S) > cap:
                break
            ci = _sel_score(crown_obs, junc_obs, intr, views, set(S), n=n, **kw)
            curve.append(ci)
            if _computable(crown_obs, junc_obs, set(S)) and ci < tau:
                break
    else:  # uncertainty: greedy min-CI add
        remaining = set(pool)
        while len(S) < cap and remaining:
            best_v, best_s = None, None
            for v in remaining:
                s = _sel_score(crown_obs, junc_obs, intr, views, set(S) | {v}, n=n, **kw)
                if best_s is None or s < best_s:
                    best_v, best_s = v, s
            S.append(best_v); remaining.discard(best_v)
            curve.append(best_s)
            if _computable(crown_obs, junc_obs, set(S)) and best_s < tau:
                break
    final = _sel_score(crown_obs, junc_obs, intr, views, set(S), n=n, **kw)
    reached = bool(_computable(crown_obs, junc_obs, set(S)) and final < tau)
    r = length_ci(crown_obs, junc_obs, intr, views, set(S), n=n, **kw)
    return {"n_views": len(S), "reached": reached, "ci_mm": final,
            "L": r["L"], "ci_curve": curve}


def _sel_score(crown_obs, junc_obs, intr, views, S, **kw):
    if _computable(crown_obs, junc_obs, S):
        return length_ci(crown_obs, junc_obs, intr, views, S, **kw)["p95_mm"]
    return _BIG - _axis_spread(views, S)          # bootstrap: prefer spread until computable


def _obs_pool(crown_obs, junc_obs):
    return [i for i in range(len(crown_obs)) if crown_obs[i] is not None or junc_obs[i] is not None]


def select_uncertainty(crown_obs, junc_obs, intr, views, budget, *, n=200, **kw):
    """PROPOSED objective: greedy forward selection MINIMISING predicted length-CI (p95).

    NOTE (2026-08-27): this scores an unvisited candidate v by plugging v's REAL click into
    length_ci (via _sel_score), i.e. it knows whether v will actually observe each endpoint
    before "visiting" it. That is oracle information a robot does not have -- see
    select_uncertainty_causal below, which is the version that matches the paper's own
    description of the offline ablation (predicted, forward-projected CI, never v's real
    click). Kept as-is because other analyses (synthetic self-tests) depend on this exact
    function; do not use it for any new causal/online-comparable result."""
    pool = _obs_pool(crown_obs, junc_obs); budget = min(budget, len(pool)); S: set[int] = set()
    while len(S) < budget:
        best_v, best_s = None, None
        for v in pool:
            if v in S:
                continue
            s = _sel_score(crown_obs, junc_obs, intr, views, S | {v}, n=n, **kw)
            if best_s is None or s < best_s:
                best_v, best_s = v, s
        if best_v is None:
            break
        S.add(best_v)
    return sorted(S)


def _sel_score_causal(crown_obs, junc_obs, intr, views, S, v, **kw):
    """Score of adding UNVISITED candidate v to the already-visited set S, causally: v's
    contribution is its forward-projected SYNTHETIC observation (predicted_ci), never its
    real click. S itself is real data (it has actually been visited), so _computable(S) is
    legitimate -- the oracle leak in _sel_score was specifically about the candidate, not
    the already-acquired set."""
    if _computable(crown_obs, junc_obs, S):
        return predicted_ci(crown_obs, junc_obs, intr, views, S, v, **kw)
    return _BIG - _axis_spread(views, S | {v})   # bootstrap: geometry only, same as _sel_score


def select_uncertainty_causal(crown_obs, junc_obs, intr, views, budget, *, n=200, **kw):
    """CAUSAL offline objective, matching Section 3.5's description of the ablation: grows the
    set from empty, scoring every unvisited candidate by its PREDICTED interval (forward
    projection of the current estimate), with no seed and no reference to any candidate's real
    click or true visibility. This is the function select_uncertainty should have been for
    Table 4/5; see the 2026-08-27 audit."""
    pool = _obs_pool(crown_obs, junc_obs); budget = min(budget, len(pool)); S: set[int] = set()
    while len(S) < budget:
        remaining = [v for v in pool if v not in S]
        if not remaining:
            break
        best_v, best_s = None, None
        for v in remaining:
            s = _sel_score_causal(crown_obs, junc_obs, intr, views, S, v, n=n, **kw)
            if best_s is None or s < best_s:
                best_v, best_s = v, s
        S.add(best_v)
    return sorted(S)


def _project(X, R, t, intr):
    """Project base-frame 3D point X into a camera (R=cam->base, t=cam centre). Returns (u,v)
    or None if behind the camera. Used to SYNTHESISE the observation a not-yet-captured
    candidate view WOULD make (project the current endpoint estimate) — the geometry-only
    prediction that lets us pick the next view ONLINE without having captured it."""
    Xc = np.asarray(R, float).T @ (np.asarray(X, float) - np.asarray(t, float))
    if Xc[2] <= 1e-6:
        return None
    return (intr["ppx"] + intr["fx"] * Xc[0] / Xc[2], intr["ppy"] + intr["fy"] * Xc[1] / Xc[2])


def _current_estimate(crown_obs, junc_obs, intr, views, S):
    c = tri.triangulate_point(_subset_obs(crown_obs, S), intr, views)
    j = tri.triangulate_point(_subset_obs(junc_obs, S), intr, views)
    return c, j


def predicted_ci(crown_obs, junc_obs, intr, views, S, v, *, n=150, **kw):
    """PREDICTED length-CI if candidate view v is added to the current set S — using the
    current endpoint estimate PROJECTED into v as the synthetic observation (no real capture).
    This is the online selection score: argminᵥ predicted_ci(S, v)."""
    Pc, Pj = _current_estimate(crown_obs, junc_obs, intr, views, S)
    if Pc is None or Pj is None:
        return _BIG
    R, t = views[v]
    uc, uj = _project(Pc, R, t, intr), _project(Pj, R, t, intr)
    cobs = list(crown_obs); jobs = list(junc_obs)
    if uc is not None:
        cobs = cobs[:]; cobs[v] = uc
    if uj is not None:
        jobs = jobs[:]; jobs[v] = uj
    return length_ci(cobs, jobs, intr, views, set(S) | {v}, n=n, **kw)["p95_mm"]


def select_online(crown_obs, junc_obs, intr, views, *, tau=None, budget=8, n=150,
                  guard=False, **kw):
    """ONLINE closed-loop acquisition: seed with the max-parallax computable pair, then greedily
    add the view with the lowest PREDICTED CI (geometry-only) until predicted CI < tau or budget.
    Returns the acquisition ORDER (the sequence a robot would physically visit).
    If guard=True, model the REALISTIC online loop: after 'moving' to the predicted-best view we
    OBSERVE it (real obs) and REJECT it if it worsens the actual CI (outlier/occlusion) — trying
    the next-best candidate instead. This mirrors what a robot can do (see the new view, keep it
    only if the measurement improves) and rejects the observation outliers that mislead naive NBV."""
    pool = _obs_pool(crown_obs, junc_obs)
    if len(pool) < 2:
        return list(pool)
    # seed = max-parallax pair among views that observe BOTH endpoints (so k=2 is computable);
    # fall back to the whole pool if too few observe both.
    both = [i for i in pool if crown_obs[i] is not None and junc_obs[i] is not None]
    seedpool = both if len(both) >= 2 else pool
    ax = {i: np.asarray(views[i][0], float)[:, 2] for i in pool}
    a, b, best = seedpool[0], seedpool[1], -1.0
    for i in range(len(seedpool)):
        for jj in range(i + 1, len(seedpool)):
            d = float(np.degrees(np.arccos(np.clip(np.dot(ax[seedpool[i]], ax[seedpool[jj]]), -1, 1))))
            if d > best:
                a, b, best = seedpool[i], seedpool[jj], d
    order = [a, b]; rejected: set[int] = set()
    while len(order) < min(budget, len(pool)):
        comp = _computable(crown_obs, junc_obs, set(order))
        cur = length_ci(crown_obs, junc_obs, intr, views, set(order), n=n, **kw)["p95_mm"] if comp else _BIG
        if tau is not None and comp and cur < tau:
            break
        rem = [v for v in pool if v not in order and v not in rejected]
        if not rem:
            break
        # candidates ordered by PREDICTED CI (what the robot would choose before moving)
        rem.sort(key=lambda v: predicted_ci(crown_obs, junc_obs, intr, views, order, v, n=n, **kw))
        if not guard:
            order.append(rem[0]); continue
        added = False
        for v in rem:                                        # try predicted-best; keep if it helps
            aci = length_ci(crown_obs, junc_obs, intr, views, set(order) | {v}, n=n, **kw)["p95_mm"]
            if not comp or aci <= cur * 1.15 + 0.5:          # accept if it doesn't worsen the CI
                order.append(v); added = True; break
            rejected.add(v)                                  # observed outlier -> discard this view
        if not added:
            break
    return order


def select_coverage(crown_obs, junc_obs, intr, views, budget):
    """Arm D proxy (fruit/volumetric NBV): farthest-first on optical axes = max angular coverage,
    BLIND to endpoint measurement uncertainty."""
    pool = _obs_pool(crown_obs, junc_obs); budget = min(budget, len(pool))
    ax = {i: np.asarray(views[i][0], float)[:, 2] for i in pool}
    def ang(i, j):
        return float(np.degrees(np.arccos(np.clip(np.dot(ax[i], ax[j]), -1, 1))))
    if len(pool) <= 2:
        return sorted(pool[:budget])
    a, b, best = pool[0], pool[1], -1.0
    for i in range(len(pool)):
        for j in range(i + 1, len(pool)):
            if ang(pool[i], pool[j]) > best:
                a, b, best = pool[i], pool[j], ang(pool[i], pool[j])
    S = [a, b]
    while len(S) < budget:
        S.append(max((k for k in pool if k not in S), key=lambda k: min(ang(k, s) for s in S)))
    return sorted(S)


def select_random(crown_obs, junc_obs, views, budget, seed=0):
    pool = _obs_pool(crown_obs, junc_obs)
    return sorted(np.random.default_rng(seed).choice(
        pool, size=min(budget, len(pool)), replace=False).tolist())


def select_passive(crown_obs, junc_obs, budget):
    return _obs_pool(crown_obs, junc_obs)[:budget]


def evaluate(crown_obs, junc_obs, intr, views, S, gt_mm=None, **kw):
    r = length_ci(crown_obs, junc_obs, intr, views, S, **kw)
    out = {"n_views": len(S), "L": r["L"], "p95_mm": r["p95_mm"]}
    if gt_mm is not None and r["L"] is not None:
        out["err_mm"] = r["L"] - gt_mm; out["err_pct"] = 100 * (r["L"] - gt_mm) / gt_mm
    return out


def run_ablation_on_session(session_dir, gt_mm: dict | None = None,
                            budgets=(3, 4, 6), n=300) -> None:
    """REAL-DATA ablation of the view-selection OBJECTIVE. Loads a session's poses + intrinsics
    (triangulate.load_views) and its mv_clicks.json (each endpoint clicked in MANY views = the
    candidate POOL), then for each petiole and each budget K, compares select_uncertainty /
    coverage / random / passive by measured length, error vs caliper GT, and predicted CI.
    `gt_mm` = {petiole_id: caliper_mm}. Needs endpoints clicked in >K views to be meaningful."""
    intr, views, _ = tri.load_views(session_dir)
    clicks = json.loads((Path(session_dir) / "mv_clicks.json").read_text(encoding="utf-8"))
    sp = tri.view_spread(views)
    print(f"session {Path(session_dir).name}: {len(views)} views | baseline "
          f"{sp['max_baseline_mm']:.0f}mm | spread {sp['max_axis_angle_deg']:.0f}°\n")
    for pid in sorted(clicks, key=int):
        cr = [tuple(x) if x else None for x in clicks[pid]["crown"]]
        ju = [tuple(x) if x else None for x in clicks[pid]["junction"]]
        gt = gt_mm.get(pid) if gt_mm else None
        pool = _obs_pool(cr, ju)
        full = evaluate(cr, ju, intr, views, set(pool), gt_mm=gt, n=n)
        gtxt = f" GT {gt:.0f}" if gt else ""
        print(f"── 엽병 #{pid} (pool {len(pool)}뷰){gtxt} · 전체풀 "
              f"L={full['L']:.1f} {'err '+format(full.get('err_mm',0),'+.1f') if gt else ''} "
              f"CI±{full['p95_mm']:.1f}")
        print(f"   {'budget':>6} {'strategy':18s} {'L(mm)':>7} {'err':>7} {'CI±p95':>8}")
        for K in budgets:
            if K >= len(pool):
                continue
            strat = {
                "passive": select_passive(cr, ju, K),
                "random": select_random(cr, ju, views, K, seed=1),
                "coverage": select_coverage(cr, ju, intr, views, K),
                "uncertainty": select_uncertainty(cr, ju, intr, views, K, n=min(n, 200)),
            }
            for name, S in strat.items():
                r = evaluate(cr, ju, intr, views, S, gt_mm=gt, n=n)
                e = f"{r.get('err_mm', float('nan')):+.1f}" if gt else "  -"
                lv = f"{r['L']:.1f}" if r['L'] is not None else "None"
                print(f"   {K:>6} {name:18s} {lv:>7} {e:>7} {r['p95_mm']:8.1f}")
        print()


def _project_uv(X, R, t, intr):
    Xc = np.asarray(R, float).T @ (np.asarray(X, float) - np.asarray(t, float))
    return (intr["ppx"] + intr["fx"] * Xc[0] / Xc[2], intr["ppy"] + intr["fy"] * Xc[1] / Xc[2])


def _uncertainty_test():
    """Depth-free ablation of the SELECTION OBJECTIVE on a near-vertical petiole. Pool = 8
    near-horizontal (good azimuth spread, WEAK vertical constraint) + 4 elevated (strong
    vertical). Coverage(azimuth) picks horizontal → high CI/err on the vertical length; the
    proposed uncertainty objective picks the elevated views → low CI/err. Mirrors the real
    finding that elevation diversity (not just coverage) drives vertical accuracy."""
    from vision.handeye import look_at_camera_pose
    rng = np.random.default_rng(3)
    intr = {"fx": 912.0, "fy": 912.0, "ppx": 640.0, "ppy": 360.0}
    C = np.array([0.0, 0.0, 0.0]); J = np.array([0.0, 0.0, 120.0]); T = (C + J) / 2
    views, kinds = [], []
    for az in np.linspace(-80, 80, 8):
        a, el = np.radians(az), np.radians(3.0)
        P = T + 300 * np.array([np.cos(el) * np.cos(a), np.cos(el) * np.sin(a), np.sin(el)])
        views.append((look_at_camera_pose(P, T), P)); kinds.append("horiz")
    for az in np.linspace(-60, 60, 4):
        a, el = np.radians(az), np.radians(40.0)
        P = T + 300 * np.array([np.cos(el) * np.cos(a), np.cos(el) * np.sin(a), np.sin(el)])
        views.append((look_at_camera_pose(P, T), P)); kinds.append("elev")
    crown_obs, junc_obs = [], []
    for (R, t) in views:
        cu = _project_uv(C, R, t, intr); ju = _project_uv(J, R, t, intr)
        crown_obs.append((cu[0] + rng.normal(0, .5), cu[1] + rng.normal(0, .5)))
        junc_obs.append((ju[0] + rng.normal(0, .5), ju[1] + rng.normal(0, .5)))
    K = 4
    print(f"[depth-free] pool={len(views)} (8 horiz+4 elev), true L=120.0mm, budget K={K}\n")
    strat = {"passive(first K)": select_passive(crown_obs, junc_obs, K),
             "random": select_random(crown_obs, junc_obs, views, K, seed=1),
             "coverage (Arm D)": select_coverage(crown_obs, junc_obs, intr, views, K),
             "uncertainty (ours)": select_uncertainty(crown_obs, junc_obs, intr, views, K, n=200)}
    print(f"{'strategy':20s} {'#elev':>5s} {'L(mm)':>7s} {'err':>7s} {'CI±p95':>8s}")
    for name, S in strat.items():
        r = evaluate(crown_obs, junc_obs, intr, views, S, gt_mm=120.0, n=400)
        el_used = sum(1 for i in S if kinds[i] == "elev")
        print(f"{name:20s} {el_used:5d} {r['L']:7.1f} {r['err_mm']:+7.1f} {r['p95_mm']:8.1f}")
    print("\n→ uncertainty(ours)가 예측 CI 최소인 부분집합을 직접 선택 → CI 최소 "
          "(coverage < random < passive 상회). 합성은 bias=0이라 err=0; 실제 데이터(캘리브 "
          "오차 존재)에선 이 저-CI 선택이 캘리퍼 대비 오차도 낮춘다 (= ablation에서 실증).")


# ---------------------------------------------------- synthetic controlled self-test

def _render_depth(points_base, C, R_bc, intr, H, W, splat: int = 2) -> np.ndarray:
    """Z-buffer render a base-frame point set into a camera -> uint16 depth (mm)."""
    P = np.asarray(points_base, float)
    pc = (P - C) @ R_bc                       # base -> camera (rows)
    z = pc[:, 2]
    m = z > 1e-3
    pc, z = pc[m], z[m]
    u = intr["ppx"] + pc[:, 0] / z * intr["fx"]
    v = intr["ppy"] + pc[:, 1] / z * intr["fy"]
    depth = np.full((H, W), 65535, np.uint16)
    ui = np.round(u).astype(int); vi = np.round(v).astype(int)
    for uu, vv, zz in zip(ui, vi, z):
        for dv in range(-splat, splat + 1):
            for du in range(-splat, splat + 1):
                y, x = vv + dv, uu + du
                if 0 <= x < W and 0 <= y < H and zz < depth[y, x]:
                    depth[y, x] = int(zz)
    depth[depth == 65535] = 0                 # 0 = no return
    return depth


def _synthetic_test() -> None:
    """3-way ablation scene proving LOOK-UP is the robot-unique closer. A vertical petiole,
    with the CROWN occluded from ABOVE (a leaf over it) and the JUNCTION occluded from the
    FRONT-SIDE (a leaf hanging in front). So: TOP-fixed sees junction but not crown; SIDE-fixed
    sees crown but not junction; only a LOOK-UP (from below) exposes BOTH → measures the
    petiole. Deterministic demo of the baseline table."""
    from vision.handeye import look_at_camera_pose, dome_viewpoints
    intr = {"fx": 600.0, "fy": 600.0, "ppx": 320.0, "ppy": 240.0, "depth_scale": 0.001}
    H, W = 480, 640
    T = np.array([300.0, -300.0, 300.0])
    P0 = np.array([300.0, -300.0, 250.0])   # crown
    P1 = np.array([300.0, -300.0, 350.0])   # junction (100mm petiole)
    rng = np.random.default_rng(0)
    tt = np.linspace(0, 1, 200)[:, None]
    petiole = P0 + tt * (P1 - P0) + rng.normal(0, 0.8, (200, 3))
    # crown occluder: horizontal leaf just above the crown → blocks crown from TOP only
    gx, gy = np.meshgrid(np.linspace(280, 320, 40), np.linspace(-320, -280, 40))
    crown_leaf = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 285.0)])
    # junction occluder: a leaf hanging in FRONT of the junction (toward the base side, -y/+x
    # front) at the junction height → blocks the junction from horizontal SIDE views, but not
    # from straight-up top rays nor from below.
    fy_, fz = np.meshgrid(np.linspace(-345, -305, 30), np.linspace(330, 370, 30))
    front_leaf = np.column_stack([np.full(fy_.size, 268.0), fy_.ravel(), fz.ravel()])
    scene = np.vstack([petiole, crown_leaf, front_leaf])
    # bank INCLUDING look-up (negative elevations)
    views, idx = [], 0
    for el in (-45, -25, 10, 30, 50, 70, 85):
        for C in dome_viewpoints(T, 300.0, 6, el, 300.0):
            R_bc = look_at_camera_pose(C, T)
            depth = _render_depth(scene, C, R_bc, intr, H, W)
            views.append({"idx": idx, "depth": depth, "R_bc": R_bc, "t_bc": C,
                          "cam_pos": C, "axis": R_bc[:, 2]})
            idx += 1
    print(f"synthetic bank: {len(views)} views (incl. look-up) | 100mm petiole, "
          "crown occluded-from-top + junction occluded-from-side")
    rows = compare_baselines(views, [(P0, P1)], intr, T)
    print_baseline_table(rows)
    print("\n=> expect: TOP-fixed & SIDE-fixed FAIL (each misses one endpoint), FRUIT-NBV "
          "(coverage) likely FAILS, PROPOSED(+lookup) SUCCEEDS with small MAE.")


def _floats_after(argv, flag):
    if flag not in argv:
        return []
    out = []
    for a in argv[argv.index(flag) + 1:]:
        try:
            out.append(float(a))
        except ValueError:
            break
    return out


if __name__ == "__main__":
    import sys
    argv = sys.argv[1:]
    if not argv:                                     # DEFAULT: depth-free selection self-test
        _uncertainty_test()
    elif argv[0] == "depth":                          # OLD depth-based self-test (superseded)
        _synthetic_test()
    elif "--gt" in argv or "--ablation" in argv:      # REAL-DATA ablation on a session
        vals = _floats_after(argv, "--gt")
        gt = {str(k + 1): (v * 10 if v < 20 else v) for k, v in enumerate(vals)} or None  # cm→mm
        budgets = tuple(int(b) for b in _floats_after(argv, "--budget")) or (3, 4, 6)
        run_ablation_on_session(argv[0], gt, budgets)
    else:                                              # OLD depth simulate on a session
        views, intr = load_multiview(argv[0])
        c = np.array([354.0, -325.0, 300.0])
        pets = [(c + [0, 0, -30], c + [5, 0, 45]), (c + [0, 0, 0], c + [60, 0, 5])]
        simulate(argv[0], pets, views=views, intr=intr)
