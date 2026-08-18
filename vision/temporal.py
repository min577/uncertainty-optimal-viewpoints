"""Cross-session per-organ correspondence for time-series plant phenotyping.

The thesis ANALYSIS LAYER. Given the SAME plant captured at multiple sessions by the
robot's FIXED, repeatable viewpoints, match the same organ (leaf / branch) across
sessions so we can measure per-organ growth and detect new-organ emergence.

The novel matching cue = the per-organ **CO-VISIBILITY SIGNATURE**: which of the
fixed, repeatable viewpoints actually see the organ (and how much). Because the robot
replays the same taught path, this signature is stable across sessions and discriminates
organs that skeleton topology + raw 3D position alone confuse (e.g. similar-height
leaves on a rosette such as bok choy). Organs are matched by Hungarian assignment with
birth/death dummies — a "birth" (an organ in session t+1 with no match in t) = a new
organ = leaf emergence (엽출현).

Pure numpy + scipy. Sits on top of vision/skeleton.py (which supplies the per-session
skeleton, geodesic field and growing-point detection). Here an "organ" is just a set of
3D points (one per leaf/branch); the descriptors + matching are what this module adds.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


# --------------------------------------------------------------- co-visibility
def _subsample(P: np.ndarray, max_pts: int) -> np.ndarray:
    """Evenly thin a point set to <= max_pts (keeps the visibility loop fast on real
    voxel clouds without changing the gross signature)."""
    P = np.asarray(P, dtype=float)
    if len(P) <= max_pts:
        return P
    idx = np.linspace(0, len(P) - 1, max_pts).round().astype(int)
    return P[idx]


def organ_covisibility(organ_pts: list[np.ndarray], cam_positions: np.ndarray, *,
                       occ_radius_mm: float = 8.0, max_pts: int = 24) -> np.ndarray:
    """Per-organ co-visibility signature against a FIXED set of camera positions.

    Returns an (n_organs, n_views) array; entry [o, v] = how strongly camera v sees
    organ o = (mean front-facing factor) × (un-occluded fraction):
      · front-facing factor = max(0, cos∠) between the organ's outward direction and the
        view direction — a SMOOTH viewing-angle profile (peaks at the view that faces the
        organ head-on), so two organs at different gross directions get distinct vectors;
      · un-occluded fraction = fraction of the organ's points NOT blocked by another
        organ along the ray to the camera (the genuine co-visibility / occlusion part).
    The signature depends on each organ's GROSS direction + mutual occlusion, so it is
    stable under the small per-session tip bending that makes raw 3D tip position
    unreliable — that stability (only available because the viewpoints repeat) is the
    discriminative power this feature contributes.
    """
    n = len(organ_pts)
    V = len(cam_positions)
    cams = np.asarray(cam_positions, dtype=float)
    vis = np.zeros((n, V), dtype=float)
    sub = [_subsample(P, max_pts) for P in organ_pts]        # thinned for speed
    cents = [P.mean(0) if len(P) else np.zeros(3) for P in sub]
    plant_c = np.mean([c for c in cents], axis=0) if n else np.zeros(3)
    for o in range(n):
        P = sub[o]
        if len(P) == 0:
            continue
        # Gross outward direction from the organ's INNER half (near the attachment),
        # which barely moves under tip bending → a stable facing direction. (Using the
        # full centroid would swing with the tip and make the signature noisy.)
        order = np.argsort(np.linalg.norm(P - plant_c, axis=1))
        inner = P[order[: max(2, len(P) // 2)]].mean(0)
        outward = inner - plant_c
        nrm = float(np.linalg.norm(outward))
        outward = outward / nrm if nrm > 1e-6 else np.array([1.0, 0.0, 0.0])
        oth = [sub[j] for j in range(n) if j != o and len(sub[j])]
        others = np.vstack(oth).astype(float) if oth else np.empty((0, 3))
        for vi, c in enumerate(cams):
            d_cam = c - cents[o]
            dn = float(np.linalg.norm(d_cam))
            if dn < 1e-6:
                continue
            face = max(0.0, float(outward @ (d_cam / dn)))    # smooth front-facing weight
            if face <= 0.0:
                continue                                       # camera behind the organ
            seen = 0
            for p in P:
                dirp = c - p
                L = float(np.linalg.norm(dirp))
                if L < 1e-6:
                    seen += 1
                    continue
                u = dirp / L
                if len(others):
                    w = others - p
                    t = w @ u
                    between = (t > 1e-3) & (t < L)         # projects onto p->c segment
                    if np.any(between):
                        perp = np.linalg.norm(w[between] - np.outer(t[between], u), axis=1)
                        if np.any(perp < occ_radius_mm):
                            continue                       # blocked by another organ
                seen += 1
            vis[o, vi] = face * (seen / len(P))
    return vis


# ------------------------------------------------------------------ descriptors
def organ_topology(organ_pts: np.ndarray, root_xyz: np.ndarray) -> dict:
    """Topology/geometry of one organ relative to the plant root.

    geo    = distance from root to the organ's attachment (≈ geodesic position along
             the stem — stable across sessions even as the organ bends/grows),
    tip    = farthest point from root, length = |tip - attach|.
    """
    P = np.asarray(organ_pts, dtype=float)
    root = np.asarray(root_xyz, dtype=float)
    d = np.linalg.norm(P - root, axis=1)
    attach = P[int(np.argmin(d))]
    tip = P[int(np.argmax(d))]
    return {"geo": float(np.linalg.norm(attach - root)),
            "tip": tip, "attach": attach,
            "length": float(np.linalg.norm(tip - attach))}


def _view_dir_bins(cam_positions: np.ndarray, plant_center: np.ndarray,
                   n_az: int, n_el: int) -> np.ndarray:
    """Bin each camera by the DIRECTION from the plant centre to that camera
    (azimuth × elevation). Returns a bin index per camera in [0, n_az*n_el)."""
    d = np.asarray(cam_positions, float) - np.asarray(plant_center, float)
    r = np.linalg.norm(d, axis=1) + 1e-9
    az = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 360.0
    el = np.clip(np.degrees(np.arcsin(np.clip(d[:, 2] / r, -1.0, 1.0))), 0.0, 90.0)
    ai = np.clip((az / (360.0 / n_az)).astype(int), 0, n_az - 1)
    ei = np.clip((el / (90.0 / n_el)).astype(int), 0, n_el - 1)
    return ai * n_el + ei


def canonicalize_covis(raw_vis: np.ndarray, cam_positions: np.ndarray,
                       plant_center: np.ndarray, n_az: int = 12, n_el: int = 3) -> np.ndarray:
    """Re-index a per-CAMERA visibility matrix (n_organs × n_cams) into a fixed
    per-DIRECTION grid (n_organs × n_az*n_el), averaging the cameras that fall in each
    azimuth×elevation bin. This makes the signature COMPARABLE ACROSS SESSIONS even when
    the exact camera poses differ (so identical-pose replay is NOT required) — the key to
    using co-visibility for cross-session organ matching."""
    bins = _view_dir_bins(cam_positions, plant_center, n_az, n_el)
    n_org = raw_vis.shape[0]
    nb = n_az * n_el
    out = np.zeros((n_org, nb), dtype=float)
    cnt = np.zeros(nb, dtype=float)
    for c, b in enumerate(bins):
        out[:, b] += raw_vis[:, c]
        cnt[b] += 1.0
    cnt[cnt == 0] = 1.0
    return out / cnt


def organ_descriptors(organ_pts: list[np.ndarray], root_xyz: np.ndarray,
                      cam_positions: np.ndarray, *, plant_center=None,
                      n_az: int = 12, n_el: int = 3, **covis_kw) -> list[dict]:
    """Full per-organ descriptor: topology + DIRECTION-canonical co-visibility signature.

    The co-visibility is binned by viewing direction relative to `plant_center` (defaults
    to the organ-centroid mean), so two sessions captured with DIFFERENT camera poses
    still produce comparable signatures — you do NOT need to replay an identical path.
    """
    raw = organ_covisibility(organ_pts, cam_positions, **covis_kw)
    if plant_center is None:
        cs = [np.asarray(P, float).mean(0) for P in organ_pts if len(P)]
        plant_center = np.mean(cs, axis=0) if cs else np.zeros(3)
    covis = canonicalize_covis(raw, cam_positions, plant_center, n_az, n_el)
    out = []
    for o, P in enumerate(organ_pts):
        d = organ_topology(P, root_xyz)
        d["covis"] = covis[o]
        out.append(d)
    return out


# --------------------------------------------------------------------- matching
def _pair_cost(a: dict, b: dict, use_covis: bool, w: dict) -> float:
    c = w["geo"] * abs(a["geo"] - b["geo"]) + w["tip"] * float(np.linalg.norm(a["tip"] - b["tip"]))
    if use_covis:
        ca, cb = a["covis"], b["covis"]
        na, nb = float(np.linalg.norm(ca)), float(np.linalg.norm(cb))
        cos = float(ca @ cb / (na * nb)) if na > 1e-6 and nb > 1e-6 else 0.0
        c += w["covis"] * (1.0 - cos)
    return c


def match_organs(A: list[dict], B: list[dict], *, use_covis: bool = True,
                 weights: dict | None = None, birth_cost: float | None = None) -> dict:
    """Match organs of session A to session B (Hungarian) with birth/death dummies.

    Returns {"matches": [(i,j),...], "births": [j,...], "deaths": [i,...]}.
    births = organs new in B (no match in A) = emergence; deaths = gone from A.
    use_covis=False drops the co-visibility term (the topology+spatial baseline).
    """
    w = {"geo": 1.0, "tip": 0.05, "covis": 60.0, **(weights or {})}
    nA, nB = len(A), len(B)
    real = (np.array([[_pair_cost(a, b, use_covis, w) for b in B] for a in A], dtype=float)
            .reshape(nA, nB) if nA and nB else np.empty((nA, nB)))
    if birth_cost is None:
        birth_cost = float(np.median(real) * 1.5) if real.size else 1.0
    BIG = 1e6
    N = nA + nB
    C = np.full((N, N), BIG, dtype=float)
    if nA and nB:
        C[:nA, :nB] = real
    for i in range(nA):
        C[i, nB + i] = birth_cost                    # A_i -> its death dummy
    for j in range(nB):
        C[nA + j, j] = birth_cost                    # birth dummy -> B_j
    C[nA:, nB:] = 0.0                                 # dummy<->dummy free
    ri, ci = linear_sum_assignment(C)
    matches, births, deaths = [], [], []
    for i, j in zip(ri.tolist(), ci.tolist()):
        if i < nA and j < nB:
            matches.append((i, j))
        elif i < nA:
            deaths.append(i)
        elif j < nB:
            births.append(j)
    return {"matches": matches, "births": sorted(births), "deaths": sorted(deaths)}
