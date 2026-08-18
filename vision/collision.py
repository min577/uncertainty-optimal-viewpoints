"""Lightweight predictive collision checking for the Fairino FR5 (no ROS / MoveIt).

The FR5 is kinematically a UR5-class 6R arm. From its standard Denavit-Hartenberg
parameters we compute every joint-frame origin (forward kinematics for ALL links,
not just the TCP), model each link as a capsule (line segment + radius), and test
a candidate joint configuration for

  * self-collision   — non-adjacent link capsules getting too close, and
  * environment      — any capsule dipping below the table plane or into the pot
                       cylinder (the plant the camera orbits).

`path_ok(q0, q1)` samples the straight joint-space interpolation MoveJ will follow
and checks every intermediate configuration, so a planned move that would swing a
link through the table is rejected BEFORE it is sent. Everything is pure numpy, so
it runs on the existing Windows stack with no extra native dependencies.

Units: joint angles in DEGREES (matching the controller), lengths in MM.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# ---- FR5 standard DH (Fairino User Manual, Table 2.4-5) -----------------------
#   joint:  a (mm)   d (mm)   alpha (rad)
_DH = [
    (0.0,    152.0,  np.pi / 2),   # J1
    (-425.0,   0.0,  0.0),         # J2
    (-395.0,   0.0,  0.0),         # J3
    (0.0,    102.0,  np.pi / 2),   # J4
    (0.0,    102.0, -np.pi / 2),   # J5
    (0.0,    100.0,  0.0),         # J6 (flange)
]

# Per-link capsule radii (mm). Generous — conservative (rather false-positive than
# miss). Index = segment between origin[i] and origin[i+1]; last is the camera stub.
_LINK_R = [78.0, 70.0, 58.0, 52.0, 50.0, 48.0, 55.0]


def _dh_T(theta: float, a: float, d: float, alpha: float) -> np.ndarray:
    ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.0,      sa,       ca,      d],
        [0.0,     0.0,      0.0,    1.0],
    ], dtype=float)


def link_origins(q_deg) -> list[np.ndarray]:
    """Forward kinematics for ALL joint frames. Returns 7 origin points (mm) in the
    robot base frame: O0 (base) .. O6 (flange)."""
    q = np.radians(np.asarray(q_deg, dtype=float))
    T = np.eye(4)
    origins = [T[:3, 3].copy()]
    for i, (a, d, alpha) in enumerate(_DH):
        T = T @ _dh_T(q[i], a, d, alpha)
        origins.append(T[:3, 3].copy())
    return origins, T   # also return flange transform for camera-stub direction


def _seg_seg_dist(p1, q1, p2, q2) -> float:
    """Minimum distance between segments p1q1 and p2q2 (clamped)."""
    d1 = q1 - p1; d2 = q2 - p2; r = p1 - p2
    a = float(d1 @ d1); e = float(d2 @ d2); f = float(d2 @ r)
    if a <= 1e-9 and e <= 1e-9:
        return float(np.linalg.norm(p1 - p2))
    if a <= 1e-9:
        s = 0.0; t = float(np.clip(f / e, 0.0, 1.0))
    else:
        c = float(d1 @ r)
        if e <= 1e-9:
            t = 0.0; s = float(np.clip(-c / a, 0.0, 1.0))
        else:
            b = float(d1 @ d2); denom = a * e - b * b
            s = float(np.clip((b * f - c * e) / denom, 0.0, 1.0)) if denom > 1e-9 else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0; s = float(np.clip(-c / a, 0.0, 1.0))
            elif t > 1.0:
                t = 1.0; s = float(np.clip((b - c) / a, 0.0, 1.0))
    cp1 = p1 + d1 * s; cp2 = p2 + d2 * t
    return float(np.linalg.norm(cp1 - cp2))


@dataclass
class Environment:
    """Obstacles around the arm, in the robot base frame (mm)."""
    table_z: float = 0.0                 # everything below this plane is the table
    pot_xy: tuple[float, float] | None = None   # pot centre (x, y)
    pot_radius: float = 90.0             # pot footprint radius + margin
    pot_top_z: float = 400.0             # pot+plant top (cylinder upper bound)
    margin: float = 15.0                 # extra safety clearance added everywhere


@dataclass
class CollisionModel:
    env: Environment = field(default_factory=Environment)
    link_r: list[float] = field(default_factory=lambda: list(_LINK_R))
    cam_len: float = 120.0               # camera body sticking out past the flange (mm)
    # camera radius for SELF-collision — leaner than link_r[6] (which is fattened for
    # plant/table clearance). The fat env radius false-positives against the naturally
    # close wrist links; this leaner value still catches a fold toward the forearm.
    cam_self_r: float = 60.0
    # base column + shoulder are mounted AT the table — never flag them against it
    table_skip_links: tuple[int, ...] = (0, 1)
    # Self-collision is optional (off by default): only realistic FOLD-BACK pairs —
    # the distal links / camera folding into the base & upper arm. Pairs that are
    # merely 2 apart in the compact wrist (e.g. 2-4) are naturally close → excluded.
    self_enabled: bool = False
    # FOLD-BACK pairs: distal links / camera folding into the base, upper arm, forearm.
    # NOTE: pairs (3,6)/(4,6) [camera vs J4/J5 links] are EXCLUDED — the wrist is so
    # compact that the camera stub sits a ~constant ~100-140mm from those links in EVERY
    # pose, so they can't discriminate a fold from a normal look-at (permanent false
    # positive). The fold-back that swung the ZED into J4 is instead caught by (2,6): when
    # the wrist folds the camera toward the FOREARM, cam↔forearm drops from ~175mm to
    # ~103mm — a real signal (with cam_self_r, not the fat env radius).
    self_pairs: tuple[tuple[int, int], ...] = (
        (0, 4), (0, 5), (0, 6),
        (1, 5), (1, 6),
        (2, 6),
    )

    def _capsules(self, q_deg):
        """List of (p0, p1, radius) capsules for configuration q. Index 0..5 are the
        DH links; index 6 is the camera stub beyond the flange."""
        origins, Tf = link_origins(q_deg)
        caps = []
        for i in range(6):
            caps.append((origins[i], origins[i + 1], self.link_r[i]))
        # camera stub: from the flange along its +Z (optical axis direction)
        tip = origins[6] + Tf[:3, 2] * self.cam_len
        caps.append((origins[6], tip, self.link_r[6]))
        return caps

    def self_collision(self, q_deg):
        caps = self._capsules(q_deg)
        def _r(k):                       # lean radius for the camera, fat env radius else
            return self.cam_self_r if k == 6 else caps[k][2]
        for i, j in self.self_pairs:
            d = _seg_seg_dist(caps[i][0], caps[i][1], caps[j][0], caps[j][1])
            if d < _r(i) + _r(j) + self.env.margin:
                return f"self[{i}-{j}]"
        return None

    def env_collision(self, q_deg):
        e = self.env
        caps = self._capsules(q_deg)
        for idx, (p0, p1, r) in enumerate(caps):
            rr = r + e.margin
            # sample along the capsule axis
            for t in np.linspace(0.0, 1.0, 9):
                p = p0 + (p1 - p0) * t
                if idx not in self.table_skip_links and p[2] - rr < e.table_z:
                    return f"table(link{idx})"                  # dips below the table
                if e.pot_xy is not None:
                    dxy = float(np.hypot(p[0] - e.pot_xy[0], p[1] - e.pot_xy[1]))
                    if dxy < e.pot_radius + rr and p[2] < e.pot_top_z + rr:
                        return f"pot(link{idx})"
        return None

    def check(self, q_deg):
        """Return None if q is collision-free, else a short reason string. Environment
        (table/pot) is always checked; self-collision only if enabled."""
        if self.self_enabled:
            r = self.self_collision(q_deg)
            if r is not None:
                return r
        return self.env_collision(q_deg)

    def path_ok(self, q0_deg, q1_deg, steps: int = 12):
        """Check the straight joint interpolation from q0 to q1 (what MoveJ follows).
        Returns (ok: bool, reason: str|None) — reason names the first colliding state."""
        q0 = np.asarray(q0_deg, dtype=float); q1 = np.asarray(q1_deg, dtype=float)
        for s in range(steps + 1):
            q = q0 + (q1 - q0) * (s / steps)
            r = self.check(q)
            if r is not None:
                return False, f"{r}@{int(100 * s / steps)}%"
        return True, None

    def selftest(self, forward_kin_fn, q_deg) -> dict[str, Any]:
        """Validate our DH FK against the controller's GetForwardKin at q. If the
        flange position disagrees by more than the threshold, the model is untrust-
        worthy (wrong base frame / joint signs) and collision checks should be
        disabled. Returns {ok, pos_err_mm, dh_tcp, ctrl_tcp}."""
        origins, _ = link_origins(q_deg)
        dh_flange = origins[6]
        try:
            ctrl = forward_kin_fn(list(q_deg))           # [x,y,z,rx,ry,rz]
            err = float(np.linalg.norm(dh_flange - np.array(ctrl[:3])))
        except Exception as ex:  # noqa: BLE001
            return {"ok": False, "error": str(ex)}
        thr = float(os.environ.get("COLLISION_SELFTEST_MM", 40.0))
        return {"ok": err <= thr, "pos_err_mm": round(err, 1),
                "dh_flange": [round(v, 1) for v in dh_flange],
                "ctrl_tcp_xyz": [round(v, 1) for v in ctrl[:3]], "threshold_mm": thr}
