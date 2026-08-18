"""Topological growing-point (shoot-apex / 생장점) detection on a fused plant cloud.

This is the core contribution of the thesis direction (see
C:\\Users\\admin\\.claude\\plans\\groovy-dreaming-moth.md):

    fused base-frame cloud  →  voxel centroids (phenotype.voxel_downsample)
    →  curve-skeleton GRAPH  →  geodesic field d_g from the base/root
    →  topological PERSISTENCE of the terminals (elder-rule merge tree)
    →  composite score S(v)  →  ranked growing point(s), one per primary stem.

Why this and not "YOLO + keypoints": the growing point is defined STRUCTURALLY
(the maximally-persistent distal terminal of the plant skeleton), not by
appearance — so the same math applies to strawberry runners, tomato/cucumber/
pepper main stems, etc. (appearance-agnostic → cross-species). Persistence is
1-Lipschitz stable w.r.t. the function it is computed on, which is what prunes
leaf-tip / tendril / depth-noise spurs and gives provable robustness vs the naive
"highest point" heuristic.

Multi-view view-consistency (C_view) — the robot's unique leverage — lives in a
separate function (`view_consistency`) that needs the raw per-view poses; the
topology-only path here is fully headless-testable on a synthetic cloud.

Pure numpy + stdlib heapq. No scipy / sklearn / open3d.
"""

from __future__ import annotations

import heapq
from typing import Any

import numpy as np

# Reuse the existing cloud-op surface rather than reinventing it.
from .handeye import HandEyeConfig, load_handeye_config
from .phenotype import voxel_downsample, project_base_to_pixel  # noqa: F401


# --------------------------------------------------------------- skeleton graph

def build_graph(cents: np.ndarray, k: int = 8, max_edge_mm: float | None = None
                ) -> list[list[tuple[int, float]]]:
    """k-nearest-neighbour graph over voxel centroids (symmetric adjacency list).

    Each entry adj[i] = list of (j, dist_mm). Edges longer than `max_edge_mm` are
    dropped so the graph does not bridge across real gaps (e.g. leaf-to-stem
    jumps); pass None to keep all kNN edges. Brute-force kNN (O(n^2)) — fine for
    the few-thousand voxels a single plant produces.
    """
    n = cents.shape[0]
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    if n < 2:
        return adj
    kk = min(k, n - 1)
    # pairwise distances in manageable row-blocks to bound memory
    seen: set[tuple[int, int]] = set()
    block = 512
    for s in range(0, n, block):
        e = min(n, s + block)
        d2 = np.sum((cents[s:e, None, :] - cents[None, :, :]) ** 2, axis=2)
        # nearest kk+1 (incl. self) per row
        idx = np.argpartition(d2, kk, axis=1)[:, : kk + 1]
        for r in range(e - s):
            i = s + r
            for j in idx[r]:
                j = int(j)
                if j == i:
                    continue
                dist = float(np.sqrt(d2[r, j]))
                if max_edge_mm is not None and dist > max_edge_mm:
                    continue
                a, b = (i, j) if i < j else (j, i)
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                adj[i].append((j, dist))
                adj[j].append((i, dist))
    return adj


def connected_component(adj: list[list[tuple[int, float]]], root: int) -> np.ndarray:
    """Boolean mask of nodes reachable from `root` (BFS over the adjacency list)."""
    n = len(adj)
    seen = np.zeros(n, dtype=bool)
    if n == 0:
        return seen
    stack = [root]
    seen[root] = True
    while stack:
        cur = stack.pop()
        for j, _ in adj[cur]:
            if not seen[j]:
                seen[j] = True
                stack.append(j)
    return seen


def root_node(cents: np.ndarray) -> int:
    """Base/root = lowest (min-Z) centroid near the cloud's XY centre.

    The plant grows UP from its base in the robot base frame (+Z up), so the
    geodesic field should emanate from the bottom of the main stem. We pick the
    lowest point among those within the central XY half-radius to avoid latching
    onto a low drooping leaf at the periphery.
    """
    if cents.shape[0] == 0:
        raise ValueError("empty cloud")
    cxy = cents[:, :2].mean(axis=0)
    r = np.linalg.norm(cents[:, :2] - cxy, axis=1)
    central = r <= max(np.percentile(r, 50.0), 1e-6)
    cand = np.nonzero(central)[0]
    return int(cand[np.argmin(cents[cand, 2])])


# ------------------------------------------------------------------- geodesics

def geodesic_field(adj: list[list[tuple[int, float]]], root: int) -> np.ndarray:
    """Dijkstra shortest-path length (mm) from `root` to every node.

    Unreachable nodes (different component) get +inf.
    """
    n = len(adj)
    dist = np.full(n, np.inf)
    if n == 0:
        return dist
    dist[root] = 0.0
    pq: list[tuple[float, int]] = [(0.0, root)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist


# ----------------------------------------------------------------- persistence

def terminal_persistence(adj: list[list[tuple[int, float]]], f: np.ndarray
                         ) -> list[dict[str, Any]]:
    """0-dim persistence of the local maxima of `f` on the graph (elder rule).

    Treat f as a Morse-like function and sweep a threshold from high to low over
    the SUPERLEVEL sets {f >= t}. Components are born at local maxima of f and
    merge at saddles; the younger component (lower peak) dies at the merge with
    persistence = f(peak) - f(saddle). The global maximum never dies → infinite
    persistence (that is the dominant stem apex).

    For f = geodesic distance from the root, local maxima are exactly the distal
    stem/leaf tips, and persistence measures how much DEEPER a tip is than the
    junction where its branch rejoins a deeper branch — i.e. real growing points
    score high, short leaf/tendril spurs score low and prune automatically.

    Returns a list of dicts (one per local maximum):
        {"node": int, "birth": f(peak), "death": f(saddle)|−inf,
         "persistence": birth-death (inf for the global max)}
    sorted by persistence descending.
    """
    n = len(adj)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: f[i], reverse=True)  # high f first
    parent = list(range(n))
    peak = list(range(n))      # representative (highest-f node) of each set
    processed = np.zeros(n, dtype=bool)
    out: list[dict[str, Any]] = []

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u in order:
        if not np.isfinite(f[u]):
            continue
        nbr_roots = []
        for v, _ in adj[u]:
            if processed[v]:
                nbr_roots.append(find(v))
        processed[u] = True
        nbr_roots = list(dict.fromkeys(nbr_roots))  # unique, keep order
        if not nbr_roots:
            # u is a local maximum → birth of a new component
            parent[u] = u
            peak[u] = u
            continue
        # u is a regular point or a saddle: attach u, then merge components.
        # elder rule: the component with the HIGHER peak survives.
        cur = find(u) if processed[u] and parent[u] != u else None
        comps = nbr_roots
        # attach u to the first neighbour component
        parent[u] = comps[0]
        survivor = comps[0]
        for r in comps[1:]:
            ps, pr = peak[survivor], peak[r]
            if f[ps] >= f[pr]:
                elder, younger = survivor, r
            else:
                elder, younger = r, survivor
            # younger peak dies here at saddle u
            out.append({
                "node": int(peak[younger]),
                "birth": float(f[peak[younger]]),
                "death": float(f[u]),
                "persistence": float(f[peak[younger]] - f[u]),
            })
            parent[younger] = elder
            survivor = elder
            peak[survivor] = elder
        # ensure u points into survivor and survivor's peak recorded
        parent[u] = survivor

    # the surviving global-max component: infinite persistence
    roots = {find(i) for i in range(n) if np.isfinite(f[i])}
    for r in roots:
        out.append({
            "node": int(peak[r]),
            "birth": float(f[peak[r]]),
            "death": float("-inf"),
            "persistence": float("inf"),
        })
    out.sort(key=lambda d: d["persistence"], reverse=True)
    return out


# --------------------------------------------------- local geometry of a tip

def _descend_path(adj: list[list[tuple[int, float]]], f: np.ndarray,
                  start: int, seg_len_mm: float) -> list[int]:
    """Walk from `start` toward the root by steepest decrease in f (geodesic),
    until ~`seg_len_mm` of skeleton has been traversed. Returns the node path."""
    path = [start]
    cur = start
    traveled = 0.0
    guard = 0
    while traveled < seg_len_mm and guard < 10000:
        guard += 1
        nbrs = [(f[j], j, w) for j, w in adj[cur] if f[j] < f[cur]]
        if not nbrs:
            break
        _, nxt, w = min(nbrs)
        traveled += w
        path.append(nxt)
        cur = nxt
    return path


def terminal_tortuosity(adj: list[list[tuple[int, float]]], f: np.ndarray,
                        cents: np.ndarray, node: int, seg_len_mm: float) -> float:
    """Tortuosity of the terminal segment = path_length / chord_length − 1.

    0 ≈ a straight extension (a growing apex pushes straight out); large values
    ≈ a curling tendril / coiled runner / drooping leaf tip. This is what tells a
    true shoot apex apart from a strawberry runner tip that has high persistence
    but curls — persistence alone cannot make that distinction.
    """
    path = _descend_path(adj, f, node, seg_len_mm)
    if len(path) < 3:
        return 0.0
    P = cents[path]
    chord = float(np.linalg.norm(P[0] - P[-1]))
    plen = float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))
    if chord < 1e-6:
        return 0.0
    return max(0.0, plen / chord - 1.0)


def local_thickness(cents: np.ndarray, node: int, radius_mm: float) -> float:
    """Cross-sectional thickness near `node` = 2nd PCA extent of nearby points.

    A growing apex is the youngest, thinnest tissue → small thickness. Reuses the
    same PCA-extent idea as phenotype.cluster_pca_dims but on a local ball.
    """
    d = np.linalg.norm(cents - cents[node], axis=1)
    ball = cents[d <= radius_mm]
    if ball.shape[0] < 3:
        return 0.0
    X = ball - ball.mean(axis=0)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    proj = X @ Vt.T
    ext = proj.max(axis=0) - proj.min(axis=0)
    return float(ext[1])  # 2nd axis = width of the local segment


# ------------------------------------------------ multi-view view-consistency

def view_consistency(cand_xyz_mm, views: list[dict], cfg: HandEyeConfig | None = None, *,
                     depth_tol_mm: float = 20.0, win: int = 4,
                     ) -> dict[str, Any]:
    """C_view: fraction of calibrated views in which a candidate point is a real,
    visible surface point — the disambiguation a 2D-only / single-cloud method
    cannot do, and which needs registered multi-view of the SAME plant.

    For each view (needs `tcp`, `intrinsics`, `depth` z16): project the candidate
    with `project_base_to_pixel`; if it lands in-frame, read the local depth
    window. The candidate is SUPPORTED in that view when some observed depth lies
    within `depth_tol_mm` of the projected z (the point sits on the observed
    surface). It is OCCLUDED (neutral, not counted against) when the nearest
    surface is clearly in front. A phantom floating in empty space projects onto
    background/empty depth in most views → low C_view.

    Returns {"c_view": frac in [0,1], "n_in_bounds", "n_support", "n_occluded"}.
    """
    if cfg is None:
        cfg = load_handeye_config()
    cand = np.asarray(cand_xyz_mm, dtype=float)
    in_bounds = 0
    support = 0
    occluded = 0
    for vw in views:
        tcp = vw.get("tcp"); intr = vw.get("intrinsics"); depth = vw.get("depth")
        if tcp is None or intr is None or depth is None:
            continue
        pr = project_base_to_pixel(cand, tcp, intr, cfg)
        if pr is None:
            continue
        u, v, z = pr
        d = np.asarray(depth)
        h, w = d.shape
        ui, vi = int(round(u)), int(round(v))
        if not (0 <= ui < w and 0 <= vi < h):
            continue
        in_bounds += 1
        ds = float(intr.get("depth_scale", 0.001) or 0.001)
        patch = d[max(0, vi - win): vi + win + 1, max(0, ui - win): ui + win + 1].astype(float) * ds * 1000.0
        valid = patch[patch > 0]
        if valid.size == 0:
            continue  # projected onto a depth hole / empty background
        if bool(np.any(np.abs(valid - z) <= depth_tol_mm)):
            support += 1
        elif float(valid.min()) < z - depth_tol_mm:
            occluded += 1  # something in front: neutral
    frac = (support / in_bounds) if in_bounds else 0.0
    return {"c_view": round(float(frac), 3), "n_in_bounds": int(in_bounds),
            "n_support": int(support), "n_occluded": int(occluded)}


def _persistence_candidates(cents: np.ndarray, voxel_mm: float, k: int,
                            max_edge_mult: float) -> tuple[list[dict[str, Any]], float]:
    """Run graph→geodesic→persistence and return ALL local-maxima candidates with
    raw geodesic-persistence (no curvature/C_view/score). Helper shared by the
    detector and the visibility fibered-barcode PoC. Returns (candidates, dmax)."""
    if cents.shape[0] < 5:
        return [], 1.0
    adj = build_graph(cents, k=k, max_edge_mm=max_edge_mult * voxel_mm)
    root = root_node(cents)
    f = geodesic_field(adj, root)
    finite = np.isfinite(f)
    if finite.sum() < 5:
        return [], 1.0
    dmax = float(f[finite].max()) or 1.0
    cands = []
    for m in terminal_persistence(adj, f):
        v = m["node"]
        if not finite[v]:
            continue
        pers = m["persistence"]
        cands.append({
            "node": int(v), "xyz_mm": cents[v].tolist(),
            "geodesic_mm": float(f[v]),
            "persistence_mm": (dmax if not np.isfinite(pers) else float(pers)),
            "is_dominant": bool(not np.isfinite(pers)),
        })
    return cands, dmax


def compute_node_visibility(cents: np.ndarray, views: list[dict],
                            cfg: HandEyeConfig | None = None, **kw) -> np.ndarray:
    """Per-node multi-view visibility λ in [0,1] (calls view_consistency per node).
    This is the SECOND filtration axis of the proposed bifiltration."""
    if cfg is None:
        cfg = load_handeye_config()
    return np.array([view_consistency(cents[i], views, cfg, **kw)["c_view"]
                     for i in range(cents.shape[0])], dtype=float)


def fibered_barcode_visibility(cents: np.ndarray, node_vis: np.ndarray,
                               track_xyz: dict[str, Any], lambdas, *,
                               voxel_mm: float = 4.0, k: int = 8,
                               max_edge_mult: float = 3.0, match_tol_mm: float = 25.0
                               ) -> dict[str, list[tuple[float, float]]]:
    """Fibered barcode of the (geodesic × visibility) bifiltration, sliced along
    the VISIBILITY axis. For each visibility threshold λ in `lambdas`, restrict the
    skeleton to nodes with visibility ≥ λ, recompute geodesic persistence, and read
    off each tracked feature's persistence → its "vine" π(λ).

    A genuinely-observed growing point keeps a long vine across the whole λ axis;
    a poorly-observed / phantom feature's vine collapses once λ exceeds its
    visibility. This is the 2-parameter signature that 1-parameter (geodesic-only,
    λ=0) persistence cannot expose — the core of the proposed contribution.

    `track_xyz` = {name: [x,y,z] mm}. Returns {name: [(λ, persistence_mm), ...]}.
    """
    vines: dict[str, list[tuple[float, float]]] = {n: [] for n in track_xyz}
    for lam in lambdas:
        mask = node_vis >= lam
        sub = cents[mask]
        cands, _ = _persistence_candidates(sub, voxel_mm, k, max_edge_mult)
        for name, txyz in track_xyz.items():
            t = np.asarray(txyz, dtype=float)
            # a feature at a location is represented by its STRONGEST (max-persistence)
            # terminal within match_tol — not merely the nearest voxel.
            near = [c for c in cands
                    if float(np.linalg.norm(np.asarray(c["xyz_mm"]) - t)) <= match_tol_mm]
            best = max(near, key=lambda c: c["persistence_mm"]) if near else None
            vines[name].append((float(lam), float(best["persistence_mm"]) if best else 0.0))
    return vines


def detect_growing_points(cents: np.ndarray, *, voxel_mm: float = 4.0, k: int = 8,
                          max_edge_mult: float = 3.0, min_persistence_mm: float = 20.0,
                          alpha: float = 1.0, beta: float = 0.5, gamma: float = 0.5,
                          delta: float = 0.5, epsilon: float = 0.5,
                          curv_ref: float = 0.3, seg_len_mult: float = 6.0,
                          views: list[dict] | None = None, cfg: HandEyeConfig | None = None,
                          max_points: int = 3) -> dict[str, Any]:
    """Rank growing points on a fused/voxelised plant cloud.

    Composite score per local-max candidate v (each term in [0,1]):
        S(v) = alpha * persistence(v)/d_g_max     persistence of v's branch (robust)
             + beta  * d_g(v)/d_g_max             distal = apex-like
             - gamma * min(1, tortuosity(v)/curv_ref)   curling tendril/leaf = NOT apex
             + delta * (1 - thickness_norm(v))    thin youngest tissue = apex-like
             + epsilon * C_view(v)                multi-view surface support (robot leverage)

    Candidates below `min_persistence_mm` are pruned as spurs. If `views` (raw
    per-view {tcp,intrinsics,depth}) are given, the C_view term is included and
    each candidate carries its `c_view`; otherwise epsilon is dropped. Returns
    ranked growing points with base-frame xyz (mm) and full score breakdown.
    """
    out: dict[str, Any] = {"ok": False, "growing_points": [], "n_voxels": int(cents.shape[0])}
    if cents.shape[0] < 5:
        out["error"] = "too few points"
        return out
    if views is not None and cfg is None:
        cfg = load_handeye_config()
    adj = build_graph(cents, k=k, max_edge_mm=max_edge_mult * voxel_mm)
    root = root_node(cents)
    f = geodesic_field(adj, root)
    finite = np.isfinite(f)
    if finite.sum() < 5:
        out["error"] = "skeleton graph disconnected at root"
        out["root"] = root
        return out
    dmax = float(f[finite].max()) or 1.0
    maxima = terminal_persistence(adj, f)
    seg_len = seg_len_mult * voxel_mm

    thick = {m["node"]: local_thickness(cents, m["node"], 2.5 * voxel_mm)
             for m in maxima if finite[m["node"]]}
    tref = float(np.median([t for t in thick.values() if t > 0]) or 1.0)

    cands = []
    for m in maxima:
        v = m["node"]
        if not finite[v]:
            continue
        pers = m["persistence"]
        pers_eff = dmax if not np.isfinite(pers) else pers   # global max = dominant
        if np.isfinite(pers) and pers < min_persistence_mm:
            continue
        depth_term = float(f[v]) / dmax
        thick_term = 1.0 - min(1.0, (thick.get(v, 0.0) / tref)) if tref > 0 else 0.0
        # measure tortuosity over the WHOLE branch (tip back to its merge saddle ≈
        # persistence mm); a fixed short window misses a large-radius curl.
        seg_v = max(pers_eff, seg_len)
        curv = terminal_tortuosity(adj, f, cents, v, seg_v)
        curv_term = min(1.0, curv / curv_ref) if curv_ref > 0 else 0.0
        score = (alpha * (pers_eff / dmax) + beta * depth_term
                 - gamma * curv_term + delta * thick_term)
        c = {
            "xyz_mm": [round(float(x), 1) for x in cents[v]],
            "node": int(v),
            "persistence_mm": (float("inf") if not np.isfinite(pers) else round(float(pers), 1)),
            "geodesic_mm": round(float(f[v]), 1),
            "thickness_mm": round(float(thick.get(v, 0.0)), 1),
            "tortuosity": round(float(curv), 3),
            "is_dominant": bool(not np.isfinite(pers)),
        }
        if views is not None:
            cv = view_consistency(cents[v], views, cfg)
            c["c_view"] = cv["c_view"]
            c["c_view_views"] = cv["n_in_bounds"]
            score += epsilon * cv["c_view"]
        c["score"] = round(float(score), 4)
        cands.append(c)
    cands.sort(key=lambda c: c["score"], reverse=True)
    out["ok"] = True
    out["root_xyz_mm"] = [round(float(x), 1) for x in cents[root]]
    out["geodesic_max_mm"] = round(dmax, 1)
    out["growing_points"] = cands[:max_points]
    out["n_candidates"] = len(cands)
    return out


def segment_organs(cents: np.ndarray, *, voxel_mm: float = 7.0, k: int = 8,
                   max_edge_mult: float = 3.0, min_persistence_mm: float = 18.0
                   ) -> tuple[np.ndarray, dict[str, Any]]:
    """Split a plant point cloud into per-organ (leaf/branch) instances via a GEODESIC
    WATERSHED — the organ-segmentation step the temporal tracker needs (connected-
    components merges touching leaves; this separates them at the skeleton ridges).

    Build the kNN graph + geodesic field f from the root; each leaf is a BASIN of f
    whose peak is a distal tip (local max). Every node gradient-ASCENDS f to its tip, so
    nodes split at the saddles between leaves. Tips with low 0-dim persistence (short
    spurs / noise) are merged into the nearest persistent tip, so each kept tip = one
    leaf. Returns (labels[n] in 0..L-1 (-1 = disconnected), info).

    NOTE: build_graph is O(n^2); pass a COARSE cloud (few thousand points, voxel ~7mm).
    """
    n = cents.shape[0]
    if n < 5:
        return np.full(n, -1, dtype=int), {"n_leaves": 0}
    adj = build_graph(cents, k=k, max_edge_mm=max_edge_mult * voxel_mm)
    root = root_node(cents)
    f = geodesic_field(adj, root)
    finite = np.isfinite(f)

    # gradient-ascent parent = neighbour with strictly highest f (-1 if local max)
    up = np.full(n, -1, dtype=int)
    for i in range(n):
        if not finite[i]:
            continue
        bf, bj = f[i], -1
        for j, _ in adj[i]:
            if finite[j] and f[j] > bf:
                bf, bj = f[j], j
        up[i] = bj

    # resolve each node's peak (its local max) by iterative ascent with memoisation
    peak = np.full(n, -1, dtype=int)
    for i in range(n):
        if not finite[i] or peak[i] != -1:
            continue
        path, x = [], i
        while up[x] != -1 and peak[x] == -1:
            path.append(x)
            x = up[x]
        pk = peak[x] if peak[x] != -1 else x      # x is a local max or already resolved
        for y in path:
            peak[y] = pk
        if peak[i] == -1:
            peak[i] = pk

    # keep tips that are persistent (real leaves) or the dominant apex (inf persistence)
    pers = {m["node"]: m["persistence"] for m in terminal_persistence(adj, f)}
    maxima = sorted({int(peak[i]) for i in range(n) if finite[i]})
    kept = [m for m in maxima
            if (not np.isfinite(pers.get(m, 0.0))) or pers.get(m, 0.0) >= min_persistence_mm]
    if not kept:
        kept = [int(max(maxima, key=lambda m: f[m]))]
    kept_xyz = cents[kept]

    # map every local max → index of the nearest KEPT tip (merge short spurs)
    rep = {}
    for m in maxima:
        if m in kept:
            rep[m] = kept.index(m)
        else:
            rep[m] = int(np.argmin(np.linalg.norm(kept_xyz - cents[m], axis=1)))
    labels = np.full(n, -1, dtype=int)
    for i in range(n):
        if finite[i]:
            labels[i] = rep[int(peak[i])]
    info = {"root": int(root), "tip_nodes": kept, "n_leaves": len(kept),
            "geodesic_max_mm": float(f[finite].max()) if finite.any() else 0.0}
    return labels, info
