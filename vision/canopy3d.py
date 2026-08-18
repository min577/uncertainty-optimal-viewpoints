"""캐노피 3D 지표 — 3D Drought Index 후보.

설계 원칙 두 가지. 둘 다 이 촬영 기하에서 나온 제약이다.

1) **닫힌 형상을 전제하는 양을 피한다.** 반구 시점이 고도 35~80도만 보므로 캐노피
   아랫면은 관측되지 않는다. 진짜 부피나 3D solidity 는 식물이 아니라 "내가 어디서
   봤는가"를 재게 된다. 대신 국소량(잎 각도), 수직 분포, 수평 투영(2D)을 쓴다.

2) **점 개수 가중을 피하고 분위수/면적 가중을 쓴다.** 점 밀도는 깊이 커버리지에
   좌우되고, 깊이 커버리지는 잎 각도에 좌우된다 — 즉 재려는 신호가 가중치에 들어가는
   순환이 생긴다. 실제로 두 번 연속 스캔에서 bbox 는 342 vs 253mm 로 26% 흔들렸지만
   반경 p95 는 122 vs 119mm 로 안정적이었다.

모든 길이 단위는 mm.
"""

from __future__ import annotations

import numpy as np


def _knn_normals(P: np.ndarray, k: int = 12) -> np.ndarray:
    """국소 PCA 법선. scipy cKDTree 사용, 없으면 격자 근사로 대체."""
    from scipy.spatial import cKDTree
    tree = cKDTree(P)
    _, idx = tree.query(P, k=min(k, len(P)))
    N = np.empty_like(P)
    for i, ids in enumerate(idx):
        Q = P[ids] - P[ids].mean(0)
        # 가장 작은 고윳값의 고유벡터 = 국소 평면 법선
        w, v = np.linalg.eigh(Q.T @ Q)
        N[i] = v[:, 0]
    # 부호를 위쪽으로 통일 (잎 윗면만 관측되므로)
    flip = N[:, 2] < 0
    N[flip] *= -1.0
    return N


def leaf_inclination(P: np.ndarray, k: int = 12) -> dict:
    """잎 경사각(LIA) 분포. 0도=수평(처짐), 90도=수직(직립).

    팽압이 빠지면 잎이 처지므로 LIA 가 내려간다 — 가뭄의 가장 직접적인 기하 신호.
    """
    if len(P) < k + 1:
        return {}
    N = _knn_normals(P, k)
    lia = np.degrees(np.arccos(np.clip(np.abs(N[:, 2]), 0, 1)))
    return {
        "lia_mean": float(lia.mean()),
        "lia_median": float(np.median(lia)),
        "lia_p10": float(np.percentile(lia, 10)),
        "lia_p90": float(np.percentile(lia, 90)),
        "lia_iqr": float(np.percentile(lia, 75) - np.percentile(lia, 25)),
        # 수평비율: 처진 잎의 비율 (LIA<20도). 팽압 손실의 직접 지표
        "horizontal_frac": float((lia < 20).mean()),
        # 직립비율
        "erect_frac": float((lia > 60).mean()),
    }


def vertical_structure(P: np.ndarray, center_xy, bin_mm: float = 10.0) -> dict:
    """수직 구조. 아랫면이 안 보여도 견디는 계열 — 반구는 위를 잘 본다."""
    z = P[:, 2]
    out = {
        "canopy_top_z": float(np.percentile(z, 99)),
        "canopy_z_mean": float(z.mean()),
        "canopy_z_median": float(np.median(z)),
        "canopy_z_p10": float(np.percentile(z, 10)),
    }
    # z 프로파일: 10mm 구간별 점 수 -> 시간x높이 히트맵의 한 열이 된다
    lo, hi = np.percentile(z, [1, 99])
    edges = np.arange(lo, hi + bin_mm, bin_mm)
    hist, _ = np.histogram(z, bins=edges)
    if hist.sum() > 0:
        centers = 0.5 * (edges[:-1] + edges[1:])
        w = hist / hist.sum()
        mu = float((centers * w).sum())
        out["z_profile_centroid"] = mu
        out["z_profile_skew"] = float(((centers - mu) ** 3 * w).sum() /
                                      max(((centers - mu) ** 2 * w).sum() ** 1.5, 1e-9))
    out["z_profile"] = hist.tolist()
    out["z_profile_edges"] = edges.tolist()
    return out


def horizontal_spread(P: np.ndarray, center_xy, cell_mm: float = 2.0) -> dict:
    """수평 퍼짐과 2D 컴팩트니스.

    2D solidity 를 쓴다 — 선행연구의 solidity 를 top-view 기하로 옮긴 것으로,
    3D solidity 보다 훨씬 안정적이다(닫힌 표면을 요구하지 않으므로).
    """
    r = np.hypot(P[:, 0] - center_xy[0], P[:, 1] - center_xy[1])
    out = {
        "radial_p50": float(np.percentile(r, 50)),
        "radial_p95": float(np.percentile(r, 95)),
        "radial_p99": float(np.percentile(r, 99)),
    }
    # 발자국(footprint): xy 평면에 2mm 격자로 래스터화한 점유 면적
    xy = P[:, :2]
    ij = np.floor((xy - xy.min(0)) / cell_mm).astype(int)
    occupied = len(set(map(tuple, ij)))
    foot = occupied * cell_mm ** 2
    out["footprint_mm2"] = float(foot)
    try:
        from scipy.spatial import ConvexHull
        h = ConvexHull(xy)
        out["footprint_hull_mm2"] = float(h.volume)          # 2D 에서 volume=면적
        out["solidity_2d"] = float(foot / h.volume) if h.volume > 0 else None
    except Exception:  # noqa: BLE001
        pass
    out["compactness"] = float(foot / (np.pi * out["radial_p95"] ** 2)) \
        if out["radial_p95"] > 0 else None
    return out


def digital_biomass(P: np.ndarray, center_xy, cell_mm: float = 2.0) -> dict:
    """발자국 면적 x 캐노피 높이. 고전적이지만 싸고 견고하며 선행연구와 바로 이어진다."""
    hs = horizontal_spread(P, center_xy, cell_mm)
    z = P[:, 2]
    height = float(np.percentile(z, 99) - np.percentile(z, 1))
    return {"height_mm": height,
            "digital_biomass_mm3": float(hs["footprint_mm2"] * height)}


def convex_hull_volume(P: np.ndarray) -> dict:
    """볼록껍질 부피. 크롭 경계가 hull 을 정하지 않는지 반드시 확인할 것."""
    try:
        from scipy.spatial import ConvexHull
        h = ConvexHull(P)
        return {"hull_volume_mm3": float(h.volume), "hull_area_mm2": float(h.area)}
    except Exception:  # noqa: BLE001
        return {}


def all_indices(P: np.ndarray, center_xy) -> dict:
    """모든 지표를 한 번에. z_profile 같은 배열은 요약에서 빼고 싶으면 호출부에서 제거."""
    out = {"n_points": int(len(P))}
    out.update(leaf_inclination(P))
    out.update(vertical_structure(P, center_xy))
    out.update(horizontal_spread(P, center_xy))
    out.update(digital_biomass(P, center_xy))
    out.update(convex_hull_volume(P))
    return out


def compare(a: dict, b: dict, skip=("z_profile", "z_profile_edges")) -> list[tuple]:
    """두 세션의 지표를 비교해 (이름, a, b, 상대차%) 리스트를 반환.

    같은 식물을 연속 2회 찍은 결과라면 이 상대차가 곧 **노이즈 바닥**이다.
    시간에 따른 변화는 이보다 커야 '변했다'고 말할 수 있다.
    """
    rows = []
    for k in a:
        if k in skip or k not in b:
            continue
        va, vb = a[k], b[k]
        if not isinstance(va, (int, float)) or va is None or vb is None:
            continue
        denom = max(abs(va), abs(vb), 1e-9)
        rows.append((k, va, vb, 100.0 * abs(va - vb) / denom))
    rows.sort(key=lambda r: r[3])
    return rows
