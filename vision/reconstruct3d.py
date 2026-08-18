"""Local multi-view 3D reconstruction with Open3D — runs on the PC, no LLM.

The user's "밑그림 + 채우기" made concrete:
  1. each view's RGBD → point cloud in the robot BASE frame, placed with the COARSE
     hand-eye as the INITIAL pose;
  2. ICP pose refinement so the overlapping plant regions snap together — this corrects
     the coarse calibration WITHOUT a checkerboard (calibration-free fusion);
  3. TSDF volume integration (the 밑그림 that each view fills in) → a triangle mesh;
  4. crop to the plant, save a coloured .ply.

Only the reachable viewing angles are captured, so the result is a PARTIAL surface
(front + sides), not a full 360° model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .handeye import HandEyeConfig, load_handeye_config
from .phenotype import tcp_to_base_cam_transform


def _cam_to_world_m(tcp, cfg: HandEyeConfig) -> np.ndarray:
    """4x4 camera→base transform in METERS from the coarse hand-eye + TCP pose."""
    R, t = tcp_to_base_cam_transform(tcp, cfg)        # mm
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=float) / 1000.0    # mm → m
    return T


def _rgbd_and_intr(view, o3d, depth_trunc_m):
    intr = view["intrinsics"]
    depth = np.ascontiguousarray(np.asarray(view["depth"]).astype(np.uint16))
    rgb = np.ascontiguousarray(np.asarray(view["rgb"]).astype(np.uint8))
    ds = float(intr.get("depth_scale", 0.001) or 0.001)
    o3d_intr = o3d.camera.PinholeCameraIntrinsic(
        int(intr["width"]), int(intr["height"]),
        float(intr["fx"]), float(intr["fy"]), float(intr["ppx"]), float(intr["ppy"]))
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        o3d.geometry.Image(rgb), o3d.geometry.Image(depth),
        depth_scale=1.0 / ds, depth_trunc=float(depth_trunc_m),
        convert_rgb_to_intensity=False)
    return rgbd, o3d_intr


def _multiway_register(pcds, o3d, voxel_m: float):
    """Open3D multiway registration (pose-graph optimization, Choi2015) — the official
    Reconstruction-System recipe. Returns one 4x4 correction per cloud (applied on top
    of the coarse hand-eye placement) + stats. More robust than chained pairwise ICP:
    it globally optimizes all pairwise alignments and prunes bad loop closures."""
    reg = o3d.pipelines.registration
    max_coarse = voxel_m * 15.0
    max_fine = voxel_m * 1.5
    p2pl = reg.TransformationEstimationPointToPlane()

    def _pair(src, dst):
        c = reg.registration_icp(src, dst, max_coarse, np.eye(4), p2pl)
        f = reg.registration_icp(src, dst, max_fine, c.transformation, p2pl)
        info = reg.get_information_matrix_from_point_clouds(src, dst, max_fine, f.transformation)
        return f.transformation, info, float(f.fitness)

    pg = reg.PoseGraph()
    odom = np.identity(4)
    pg.nodes.append(reg.PoseGraphNode(odom))
    n = len(pcds)
    n_edges = 0
    for sid in range(n):
        for tid in range(sid + 1, n):
            try:
                T, info, fit = _pair(pcds[sid], pcds[tid])
            except Exception:  # noqa: BLE001
                continue
            if tid == sid + 1:                      # odometry edge (always)
                odom = T @ odom
                pg.nodes.append(reg.PoseGraphNode(np.linalg.inv(odom)))
                pg.edges.append(reg.PoseGraphEdge(sid, tid, T, info, uncertain=False))
                n_edges += 1
            elif fit > 0.3:                         # loop-closure edge (only if decent)
                pg.edges.append(reg.PoseGraphEdge(sid, tid, T, info, uncertain=True))
                n_edges += 1
    while len(pg.nodes) < n:                         # safety: a missing odometry pair
        pg.nodes.append(reg.PoseGraphNode(np.identity(4)))
    opt = reg.GlobalOptimizationOption(
        max_correspondence_distance=max_fine, edge_prune_threshold=0.25, reference_node=0)
    reg.global_optimization(pg, reg.GlobalOptimizationLevenbergMarquardt(),
                            reg.GlobalOptimizationConvergenceCriteria(), opt)
    corrections = [np.asarray(pg.nodes[i].pose) for i in range(n)]
    return corrections, {"method": "multiway-posegraph", "edges": n_edges, "nodes": n}


def reconstruct_mesh(views: list[dict], target_base_xyz_mm=None,
                     cfg: HandEyeConfig | None = None, *, voxel_m: float = 0.004,
                     depth_trunc_m: float = 0.6, crop_radius_m: float = 0.18,
                     sdf_trunc_m: float = 0.02, do_icp: bool = True,
                     out_dir: str | Path | None = None) -> dict[str, Any]:
    """Fuse the cached RGBD views into a coloured mesh. Returns a JSON-friendly dict
    plus private `_verts`/`_cols` (Nx3) for a 2D preview by the caller."""
    import open3d as o3d
    if cfg is None:
        cfg = load_handeye_config()

    usable = [v for v in views if v.get("depth") is not None
              and v.get("intrinsics") is not None and v.get("tcp") is not None
              and v.get("rgb") is not None]
    if not usable:
        return {"ok": False, "error": "no usable views (need depth+rgb+intrinsics+tcp)"}

    # --- per-view point clouds in the base frame (coarse hand-eye), cropped to plant ---
    pcds: list[Any] = []
    rgbds: list[Any] = []
    intrs: list[Any] = []
    cam2world: list[np.ndarray] = []
    bbox = None
    if target_base_xyz_mm is not None:
        c = np.asarray(target_base_xyz_mm, dtype=float) / 1000.0
        bbox = o3d.geometry.AxisAlignedBoundingBox(c - crop_radius_m, c + crop_radius_m)
    for v in usable:
        rgbd, o3d_intr = _rgbd_and_intr(v, o3d, depth_trunc_m)
        pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, o3d_intr)  # camera frame, m
        T = _cam_to_world_m(v["tcp"], cfg)
        pcd.transform(T)                                # → base frame
        if bbox is not None:
            pcd = pcd.crop(bbox)                         # focus ICP on the plant
        if len(pcd.points) < 50:
            continue
        pcd = pcd.voxel_down_sample(voxel_m)
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_m * 3, max_nn=30))
        pcds.append(pcd); rgbds.append(rgbd); intrs.append(o3d_intr)
        cam2world.append(T)
    if not pcds:
        return {"ok": False, "error": "no points after crop — check target/crop_radius"}

    # --- pose refinement: Open3D MULTIWAY registration (pose graph, Choi2015) ---
    correction = [np.eye(4) for _ in pcds]
    reg_stats: dict[str, Any] = {"method": "coarse-only (no ICP)"}
    if do_icp and len(pcds) >= 2:
        try:
            correction, reg_stats = _multiway_register(pcds, o3d, voxel_m)
        except Exception as e:  # noqa: BLE001 — keep coarse poses if optimization fails
            reg_stats = {"method": "coarse-only", "error": str(e)}

    # --- TSDF integrate with refined poses → mesh (the 밑그림 fill) ---
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_m, sdf_trunc=sdf_trunc_m,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    for i, rgbd in enumerate(rgbds):
        cam2world_ref = correction[i] @ cam2world[i]
        extrinsic = np.linalg.inv(cam2world_ref)        # world→camera for o3d
        volume.integrate(rgbd, intrs[i], extrinsic)
    mesh = volume.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    if bbox is not None and len(mesh.vertices) > 0:
        mesh = mesh.crop(bbox)

    # also fuse the cropped clouds (for a dense preview + fallback if mesh is sparse)
    fused = o3d.geometry.PointCloud()
    for i, pcd in enumerate(pcds):
        p = o3d.geometry.PointCloud(pcd); p.transform(correction[i])
        fused += p
    fused = fused.voxel_down_sample(voxel_m)

    verts = np.asarray(mesh.vertices)
    cols = np.asarray(mesh.vertex_colors)
    if verts.shape[0] < 30:                              # mesh too thin → use the cloud
        verts = np.asarray(fused.points)
        cols = np.asarray(fused.colors)

    out = Path(out_dir) if out_dir else Path(__file__).resolve().parent.parent / "data" / "clouds"
    out.mkdir(parents=True, exist_ok=True)
    stem = "mesh3d"
    mesh_path = None
    try:
        mp = out / f"{stem}.ply"
        if len(mesh.triangles) > 0:
            o3d.io.write_triangle_mesh(str(mp), mesh)
        else:
            o3d.io.write_point_cloud(str(mp), fused)
        mesh_path = str(mp)
    except Exception as e:  # noqa: BLE001
        mesh_path = f"(save failed: {e})"

    return {
        "ok": True,
        "n_views_used": len(pcds),
        "n_vertices": int(len(mesh.vertices)),
        "n_triangles": int(len(mesh.triangles)),
        "n_cloud_points": int(len(fused.points)),
        "registration": reg_stats,
        "voxel_mm": round(voxel_m * 1000.0, 1),
        "ply_path": mesh_path,
        # base-frame mm for the 2D preview (caller renders with the existing helper)
        "_verts": (verts * 1000.0) if verts.size else verts,
        "_cols": cols,
    }
