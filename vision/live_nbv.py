# -*- coding: utf-8 -*-
"""LIVE closed-loop viewpoint selection: the arm actually moves to v*.

Section 4.8 characterizes the policy by REPLAYING it over views already captured; the Limitations
say a live run remains to be done. This is that run. The selection rule is unchanged
(vision.view_selection.predicted_ci, the same function Section 4.8 uses), so the only difference
from the replay is that the image at the chosen viewpoint is acquired after the choice, by driving
the arm there.

Why this is safe: every candidate is a waypoint of the operator-taught path, stored with the joint
configuration the arm actually reached during teaching (data/paths/<name>.json). Visiting a
policy-chosen subset therefore replays joint targets the arm has already held, in a different
order.

    validate headless first (no robot, no camera; uses a captured session):
        .venv/Scripts/python.exe -m vision.live_nbv --replay data/greenhouse_v1 --petiole 1

    then the real thing:
        .venv/Scripts/python.exe -m vision.live_nbv --path 온실_V1 --poses data/greenhouse_v1 \
            --out data/live_p1 --live

Output: <out>/live_log.json with, per acquisition, the CI predicted before moving and the CI
obtained after, plus the captured frames.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

import numpy as np

from vision import triangulate as tri
from vision import view_selection as vs

PATHS = Path("data/paths")
N_MC = 300          # scoring the achieved CI, as in Section 4.4
N_PRED = 150        # scoring a candidate, as in vision.online_full
RESID_WARN = 10.0   # mm; the paper's own sessions sit at 0.5-5 mm per endpoint

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


# ----------------------------------------------------------------- geometry helpers
def _axis(views, i):
    """Optical axis of view i in the base frame."""
    R = np.asarray(views[i][0], float)
    return R @ np.array([0.0, 0.0, 1.0])


def _widest_from(views, a, candidates):
    """Candidate whose optical axis subtends the widest angle with view a. This is the seed rule
    of Algorithm 1 in the only form available before any endpoint has been triangulated."""
    va = _axis(views, a)
    return max(candidates, key=lambda j: float(np.arccos(
        np.clip(np.dot(va, _axis(views, j)), -1.0, 1.0))))


def _max_residual(obs, intr, views, S):
    """Largest distance from the triangulated point to any of its own rays.

    On the paper's own sessions this sits between 0.5 and 5 mm. A value an order of magnitude
    above that means the clicks in different views are not on the same physical point, which is
    what happens when the operator loses track of which petiole is which. It is silent in the
    reported length, so it is checked here at every acquisition instead.
    """
    idx = [i for i in S if obs[i]]
    if len(idx) < 2:
        return None
    P = tri.triangulate_point([tuple(obs[i]) if (obs[i] and i in S) else None
                               for i in range(len(obs))], intr, views)
    if P is None:
        return None
    worst = 0.0
    for i in idx:
        R = np.asarray(views[i][0], float)
        t = np.asarray(views[i][1], float)
        u, v = obs[i]
        d = R @ np.array([(u - intr["ppx"]) / intr["fx"], (v - intr["ppy"]) / intr["fy"], 1.0])
        d /= np.linalg.norm(d)
        w = np.asarray(P, float) - t
        worst = max(worst, float(np.linalg.norm(w - np.dot(w, d) * d)))
    return worst


def _ci(cr, ju, intr, views, S):
    r = vs.length_ci(cr, ju, intr, views, set(S), n=N_MC)
    return (None if r["L"] is None else float(r["L"]),
            None if r["p95_mm"] >= vs._BIG else float(r["p95_mm"]))


# ----------------------------------------------------------------- observation sources
class ReplaySource:
    """Headless validation: serve the stored click of each view, as if just acquired."""

    def __init__(self, sdir: Path, pid: str):
        c = json.loads((sdir / "mv_clicks.json").read_text(encoding="utf-8"))[pid]
        self.cr = [tuple(x) if x else None for x in c["crown"]]
        self.ju = [tuple(x) if x else None for x in c["junction"]]

    def visit(self, v):
        return self.cr[v], self.ju[v]

    def close(self):
        pass


class ReplayMultiSource:
    """Headless validation of the plant-level loop: serve every petiole's stored click."""

    def __init__(self, sdir: Path, pids):
        c = json.loads((sdir / "mv_clicks.json").read_text(encoding="utf-8"))
        self.pids = list(pids)
        self.cr = {p: [tuple(x) if x else None for x in c[p]["crown"]] for p in self.pids}
        self.ju = {p: [tuple(x) if x else None for x in c[p]["junction"]] for p in self.pids}

    def visit_multi(self, v):
        return [(self.cr[p][v], self.ju[p][v]) for p in self.pids]

    def close(self):
        pass


class LiveSource:
    """Drive the arm to a waypoint, capture, and have the operator click the two endpoints."""

    def __init__(self, wps, out: Path, vel: float, confirm: bool, settle: float = 2.0,
                 n_petioles: int = 1):
        import os                                       # noqa: PLC0415
        # the Fairino SDK is vendored, not installed; server.py and smoke_test.py do the same
        backend = Path(__file__).resolve().parent.parent
        vendor = backend / "vendor" / "fairino-python-sdk" / "windows"
        for p in (str(backend), str(vendor)):
            if p not in sys.path:
                sys.path.insert(0, p)
        from fairino import Robot                       # noqa: PLC0415
        from robot_tools import RobotConn               # noqa: PLC0415
        from vision.camera import RealSenseD405         # noqa: PLC0415

        host = os.environ.get("FR5_HOST", "192.168.57.2")
        print(f"connecting to FR5 at {host}")
        self.robot = RobotConn(ip=host, rpc=Robot.RPC(host))
        snap = self.robot.get_safety_snapshot()
        print(f"  joints {[round(j,1) for j in self.robot.get_joints()]}")
        print(f"  safety {snap}")
        if not snap.get("ok_for_motion"):
            raise SystemExit("robot is not motion-ready (e-stop / drag / safety). Aborting.")
        self.cam = RealSenseD405()
        self.cam.start()
        self.wps, self.out, self.vel, self.confirm = wps, out, vel, confirm
        self.settle = settle
        self.n_petioles = n_petioles
        (out / "images").mkdir(parents=True, exist_ok=True)

    def _wait_still(self, max_ms=8000.0, thresh=1.4, min_ms=350.0, poll=0.08):
        """Wait until the SCENE stops moving, not just the arm.

        The rig stands on a mobile cart, so an arm move sets the pot swaying; a fixed delay is
        not enough and a frame taken mid-wobble puts the plant somewhere it is not, which shows
        up as rays that miss each other by tens of millimetres. This is the same poll-until-still
        rule the capture pipeline uses (ToolExecutor._wait_still in robot_tools.py).
        """
        import cv2                                        # noqa: PLC0415
        prev, elapsed, stable = None, 0.0, 0
        while elapsed * 1000.0 < max_ms:
            cb, _d, _f = self.cam.get_frames()
            if cb is not None:
                g = cv2.resize(cv2.cvtColor(cb, cv2.COLOR_BGR2GRAY),
                               (160, 90)).astype(np.float32)
                if prev is not None:
                    if float(np.mean(np.abs(g - prev))) < thresh:
                        stable += 1
                    else:
                        stable = 0
                    if stable >= 2 and elapsed * 1000.0 >= min_ms:
                        return elapsed * 1000.0
                prev = g
            time.sleep(poll)
            elapsed += poll
        return elapsed * 1000.0

    def visit(self, v):
        w = self.wps[v]
        q = [float(x) for x in w["joints_deg"]]
        # Recompute desc_pos from the CURRENT forward kinematics, not the tcp_pose stored in
        # the path file at teach time: MoveJ takes both a joint target and a task-space target,
        # and if they disagree (e.g. the tool/DH calibration has drifted since teaching) the
        # controller can resolve the pair differently per waypoint, landing at a different actual
        # pose than the recorded transforms.json assumes. _tool_replay_path_and_capture in
        # robot_tools.py already does this; the live loop must match it exactly.
        tcp = self.robot.forward_kin(q)
        print(f"  -> waypoint {v}: joints {[round(x,1) for x in q]}")
        if self.confirm:
            input("     press Enter to move (Ctrl-C to abort) ")
        rc = self.robot.move_j(q, tcp, vel=self.vel)
        if rc != 0:
            raise SystemExit(f"MoveJ returned {rc} at waypoint {v}")
        ms = self._wait_still(max_ms=self.settle * 1000.0)
        print(f"     scene still after {ms:.0f} ms")
        color, _, _ = self.cam.get_frames()
        if color is None:
            raise SystemExit(f"no frame at waypoint {v}")
        import cv2                                        # noqa: PLC0415
        p = self.out / "images" / f"frame_{v:04d}.png"
        cv2.imwrite(str(p), color)
        return self._click(color, v)

    def visit_multi(self, v):
        """One move, one frame, then every tracked petiole is clicked in that frame."""
        color = self._go_and_capture(v)
        return [self._click(color, v, f"petiole {i + 1}") for i in range(self.n_petioles)]

    def _go_and_capture(self, v):
        w = self.wps[v]
        q = [float(x) for x in w["joints_deg"]]
        # See the comment in visit() above: recompute desc_pos, don't trust the stored tcp_pose.
        tcp = self.robot.forward_kin(q)
        print(f"  -> waypoint {v}: joints {[round(x,1) for x in q]}")
        if self.confirm:
            input("     press Enter to move (Ctrl-C to abort) ")
        rc = self.robot.move_j(q, tcp, vel=self.vel)
        if rc != 0:
            raise SystemExit(f"MoveJ returned {rc} at waypoint {v}")
        ms = self._wait_still(max_ms=self.settle * 1000.0)
        print(f"     scene still after {ms:.0f} ms")
        color, _, _ = self.cam.get_frames()
        if color is None:
            raise SystemExit(f"no frame at waypoint {v}")
        import cv2                                        # noqa: PLC0415
        cv2.imwrite(str(self.out / "images" / f"frame_{v:04d}.png"), color)
        return color

    @staticmethod
    def _click(color_bgr, v, who="the petiole"):
        import cv2                                        # noqa: PLC0415
        import matplotlib                                 # noqa: PLC0415
        # Only force an interactive backend if pyplot has not been imported yet; switching
        # afterwards can fail, and failing here would leave the arm parked mid-run.
        if "matplotlib.pyplot" not in sys.modules:
            try:
                matplotlib.use("TkAgg")
            except Exception:                              # noqa: BLE001
                pass
        import matplotlib.pyplot as plt                   # noqa: PLC0415
        from pick_multiview import _pick_points_on        # noqa: PLC0415

        # One window per petiole, and the convention of pick_multiview: click the crown then the
        # junction, or click nothing if the petiole is not usable in this view. Two points or none,
        # so a single click can never be mistaken for the wrong endpoint.
        rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
        _, pts = _pick_points_on(
            plt, rgb, 2, ["crown", "junction"],
            f"view {v} - {who}: click CROWN then JUNCTION, or nothing if not visible, then Enter")
        if len(pts) >= 2:
            return tuple(pts[0]), tuple(pts[1])
        return None, None

    def close(self):
        try:
            self.cam.stop()
        except Exception:                                  # noqa: BLE001
            pass
        try:
            self.robot.stop_motion()
        except Exception:                                  # noqa: BLE001
            pass


# ----------------------------------------------------------------- the loop
def run(src, intr, views, n_views, tau, budget, first, quiet=False):
    say = (lambda *a, **k: None) if quiet else print
    cr = [None] * n_views
    ju = [None] * n_views
    S, log, rejected = [], [], set()

    def acquire(v, pred):
        c, j = src.visit(v)
        cr[v], ju[v] = c, j
        S.append(v)
        L, ci = _ci(cr, ju, intr, views, S)
        rc = _max_residual(cr, intr, views, S)
        rj = _max_residual(ju, intr, views, S)
        worst = max([x for x in (rc, rj) if x is not None], default=None)
        log.append({"k": len(S), "view": v,
                    "pred_ci_mm": None if pred is None else round(pred, 3),
                    "ci_mm": None if ci is None else round(ci, 3),
                    "L_mm": None if L is None else round(L, 3),
                    "max_ray_residual_mm": None if worst is None else round(worst, 2),
                    "crown_seen": c is not None, "junction_seen": j is not None})
        say(f"     k={len(S)} view={v}  predicted "
            f"{'   n/a' if pred is None else f'{pred:6.2f}'}  ->  achieved "
            f"{'   n/a' if ci is None else f'{ci:6.2f}'} mm"
            f"   ray residual {'  n/a' if worst is None else f'{worst:5.1f}'} mm")
        if worst is not None and worst > RESID_WARN:
            say(f"     !! residual {worst:.0f} mm is far above the 0.5-5 mm seen on good data.")
            say(f"     !! the clicks in different views are probably not on the same petiole.")
            say(f"     !! stop with Ctrl-C and restart rather than finishing a bad run.")
        return ci

    say("\nseeding")
    acquire(first, None)
    acquire(_widest_from(views, first, [i for i in range(n_views) if i != first]), None)

    # Bootstrap. The seed has to be geometric, because before any triangulation there is nothing
    # else to go on, so it can land on views that do not show the endpoints; the variance
    # objective is undefined until both endpoints carry two observations. Until then, keep
    # spreading the views apart, which is the max-parallax rule of Section 3.8 acting as the
    # bootstrap. That is the same division of labour the ablation finds: geometry at the smallest
    # budgets, the objective once an estimate exists.
    def _estimable():
        return sum(1 for v in S if cr[v]) >= 2 and sum(1 for v in S if ju[v]) >= 2

    while len(S) < budget and not _estimable():
        cand = [v for v in range(n_views) if v not in S and v not in rejected]
        if not cand:
            break
        nxt = max(cand, key=lambda j: min(
            float(np.arccos(np.clip(np.dot(_axis(views, j), _axis(views, k)), -1.0, 1.0)))
            for k in S))
        say("  bootstrap: no estimate yet, widening the baseline")
        acquire(nxt, None)

    ci = _ci(cr, ju, intr, views, S)[1]
    while len(S) < budget and (ci is None or ci > tau):
        cand = [v for v in range(n_views) if v not in S and v not in rejected]
        if not cand:
            say("  no candidates left"); break
        scored = sorted(((vs.predicted_ci(cr, ju, intr, views, S, v, n=N_PRED), v) for v in cand))
        pred, v = scored[0]
        if pred >= vs._BIG:
            say("  no candidate yields a computable prediction"); break
        before = ci
        ci = acquire(v, pred)
        # the guard of Algorithm 1: an acquired view that worsens the interval is dropped
        if before is not None and ci is not None and ci > before:
            say(f"     rejected (interval worsened {before:.2f} -> {ci:.2f})")
            S.pop(); cr[v] = ju[v] = None; rejected.add(v)
            log[-1]["rejected"] = True
            ci = before
    return cr, ju, S, log, ci


def run_multi(src, intr, views, n_views, n_pet, tau, budget, first, quiet=False,
              seed=None):
    """Plant-level loop: one move, one frame, every tracked petiole clicked in it.

    This is what a robot measuring a plant actually does, and it is the level at which the pose
    budget is paid (Section 4.3): the views are a shared resource, so the next one is chosen for
    the petioles that have not yet reached the target rather than for one petiole at a time.
    """
    say = (lambda *a, **k: None) if quiet else print
    cr = [[None] * n_views for _ in range(n_pet)]
    ju = [[None] * n_views for _ in range(n_pet)]
    S, log, rejected = [], [], set()

    def cis():
        return [_ci(cr[i], ju[i], intr, views, S)[1] for i in range(n_pet)]

    def total(cs):
        return sum(vs._BIG if c is None else c for c in cs)

    def acquire(v, pred):
        for i, (c, j) in enumerate(src.visit_multi(v)):
            cr[i][v], ju[i][v] = c, j
        S.append(v)
        cs = cis()
        ls = [_ci(cr[i], ju[i], intr, views, S)[0] for i in range(n_pet)]
        res = []
        for i in range(n_pet):
            a = _max_residual(cr[i], intr, views, S)
            b = _max_residual(ju[i], intr, views, S)
            res.append(max([x for x in (a, b) if x is not None], default=None))
        log.append({"k": len(S), "view": v,
                    "pred_sum_ci_mm": None if pred is None else round(pred, 3),
                    "ci_mm": [None if c is None else round(c, 3) for c in cs],
                    "L_mm": [None if x is None else round(x, 3) for x in ls],
                    "max_ray_residual_mm": [None if r is None else round(r, 2) for r in res],
                    "seen": [cr[i][v] is not None for i in range(n_pet)]})
        say("     k=%d view=%-3d seen %s  CI %s  resid %s" % (
            len(S), v, "".join("*" if cr[i][v] else "." for i in range(n_pet)),
            " ".join("  n/a" if c is None else f"{c:5.1f}" for c in cs),
            " ".join("  n/a" if r is None else f"{r:5.0f}" for r in res)))
        bad = [i + 1 for i, r in enumerate(res) if r is not None and r > RESID_WARN]
        if bad:
            say(f"     !! petiole(s) {bad}: ray residual far above the 0.5-5 mm of good data.")
            say(f"     !! you are probably clicking a different petiole in different views.")
            say(f"     !! stop with Ctrl-C and restart rather than finishing a bad run.")
        return cs

    say("\nseeding")
    if seed:
        # Operator-supplied seed. The bootstrap below searches blind on camera geometry alone,
        # which is the cost Section 4.8 quantifies; naming two views in which the crown is visible
        # is what the visibility trigger of Section 3.6 would do automatically, and it is declared
        # as such rather than folded into the policy.
        for v in seed:
            acquire(v, None)
    else:
        acquire(first, None)
        acquire(_widest_from(views, first, [i for i in range(n_views) if i != first]), None)

    while len(S) < budget and any(c is None for c in cis()):
        cand = [v for v in range(n_views) if v not in S and v not in rejected]
        if not cand:
            break
        say("  bootstrap: %d of %d petioles still have no estimate"
            % (sum(1 for c in cis() if c is None), n_pet))
        acquire(max(cand, key=lambda j: min(
            float(np.arccos(np.clip(np.dot(_axis(views, j), _axis(views, k)), -1.0, 1.0)))
            for k in S)), None)

    cs = cis()
    while len(S) < budget and any(c is None or c > tau for c in cs):
        unfinished = [i for i, c in enumerate(cs) if c is None or c > tau]
        cand = [v for v in range(n_views) if v not in S and v not in rejected]
        if not cand:
            say("  no candidates left"); break
        scored = sorted(((sum(vs.predicted_ci(cr[i], ju[i], intr, views, S, v, n=N_PRED)
                              for i in unfinished), v) for v in cand))
        pred, v = scored[0]
        if pred >= vs._BIG:
            say("  no candidate yields a computable prediction"); break
        before = total(cs)
        cs = acquire(v, pred)
        if total(cs) > before:                       # the guard of Algorithm 1, at plant level
            say("     rejected (total interval worsened)")
            S.pop()
            for i in range(n_pet):
                cr[i][v] = ju[i][v] = None
            rejected.add(v)
            log[-1]["rejected"] = True
            cs = cis()
    return cr, ju, S, log, cis()


def batch(tau, budget, first):
    """Run the causal protocol over every petiole of both cohorts, from stored views.

    This is the honest counterpart of Section 4.8. vision.online_full seeds from the views already
    known to observe both endpoints and never offers the policy a view that turned out to show
    nothing; a robot has neither privilege. Here the seed is geometric and every waypoint is a
    candidate, so the cost of finding the petiole is charged to the loop.
    """
    import csv
    ABL = Path("data/ablation")
    cohorts = [("laboratory", sorted(p for p in ABL.glob("plant*")
                                     if (p / "mv_clicks.json").exists())),
               ("greenhouse", sorted(p for p in Path("data").glob("greenhouse_*")
                                     if (p / "mv_clicks.json").exists()))]
    rows = []
    for cname, sessions in cohorts:
        for sdir in sessions:
            intr, views, _ = tri.load_views(str(sdir))
            clicks = json.loads((sdir / "mv_clicks.json").read_text(encoding="utf-8"))
            for pid in sorted(clicks, key=int):
                src = ReplaySource(sdir, pid)
                cr, ju, S, log, ci = run(src, intr, views, len(views), tau, budget, first, quiet=True)
                hit = next((s["k"] for s in log
                            if s["ci_mm"] is not None and s["ci_mm"] <= tau
                            and not s.get("rejected")), None)
                boot = sum(1 for s in log if s["pred_ci_mm"] is None)
                rows.append({"cohort": cname, "plant": sdir.name, "petiole": pid,
                             "n_views": len(views), "visited": len(S), "bootstrap": boot,
                             "views_to_tau": hit if hit else "",
                             "final_ci_mm": "" if ci is None else round(ci, 3)})
            print(f"  {sdir.name:20s} {len(clicks):2d} petioles", flush=True)
    out = ABL / "_live_protocol.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"\n-> {out}  ({len(rows)} petioles)\n")
    print("=== causal protocol (no hindsight in the seed or the candidate set) ===")
    for cname, _ in cohorts:
        sub = [r for r in rows if r["cohort"] == cname]
        got = [r for r in sub if r["views_to_tau"] != ""]
        ks = [int(r["views_to_tau"]) for r in got]
        bs = [r["bootstrap"] for r in sub]
        print(f"  {cname:<11} petioles {len(sub):3d} | reached tau {len(got):3d} "
              f"({100*len(got)/len(sub):3.0f}%) | median views to tau "
              f"{np.median(ks) if ks else float('nan'):.1f} | median bootstrap views "
              f"{np.median(bs):.1f}")
    print("\n  Section 4.8 (replay, hindsight seed): laboratory 55% / greenhouse 80%, median 2 views")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true",
                    help="run the causal protocol over both cohorts from stored views")
    ap.add_argument("--path", help="teach path name under data/paths (e.g. 온실_V1)")
    ap.add_argument("--poses", help="session dir whose transforms.json gives the candidate poses")
    ap.add_argument("--replay", help="validate headless against this captured session instead")
    ap.add_argument("--petiole", default="1", help="petiole id, replay mode only")
    ap.add_argument("--pids", help="comma-separated petiole ids, replay + --petioles only")
    ap.add_argument("--out", default="data/live_run")
    ap.add_argument("--tau", type=float, default=5.0)
    ap.add_argument("--budget", type=int, default=8)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--seed", help="comma-separated view indices to start from, e.g. 3,17; "
                                   "stands in for the Section 3.6 visibility trigger")
    ap.add_argument("--vel", type=float, default=15.0, help="MoveJ speed percent")
    ap.add_argument("--settle", type=float, default=8.0,
                    help="max seconds to wait for the scene to stop moving after a move")
    ap.add_argument("--petioles", type=int, default=1,
                    help="track this many petioles in one pass: one move, one frame, all of them clicked")
    ap.add_argument("--live", action="store_true", help="required to actually move the arm")
    ap.add_argument("--no-confirm", action="store_true")
    a = ap.parse_args()

    if a.all:
        batch(a.tau, a.budget, a.first)
        return

    pose_dir = Path(a.replay or a.poses or "")
    if not (pose_dir / "transforms.json").exists():
        raise SystemExit("need --replay <session> or --poses <session> with a transforms.json")
    intr, views, _ = tri.load_views(str(pose_dir))
    n_views = len(views)

    multi = a.petioles > 1
    if a.replay:
        if multi:
            allc = json.loads((Path(a.replay) / "mv_clicks.json").read_text(encoding="utf-8"))
            pids = (a.pids.split(",") if a.pids else sorted(allc, key=int)[:a.petioles])
            src = ReplayMultiSource(Path(a.replay), pids)
            print("tracking petioles", pids)
        else:
            src = ReplaySource(Path(a.replay), a.petiole)
        out = Path(a.out)
    else:
        if not a.live:
            raise SystemExit("refusing to move the arm without --live")
        wps = json.loads((PATHS / f"{a.path}.json").read_text(encoding="utf-8"))["waypoints"]
        if len(wps) != n_views:
            raise SystemExit(f"path has {len(wps)} waypoints but poses have {n_views} views")
        out = Path(a.out)
        src = LiveSource(wps, out, a.vel, not a.no_confirm, a.settle, a.petioles)

    t0 = time.time()
    try:
        if multi:
            seed = [int(x) for x in a.seed.split(",")] if a.seed else None
            cr, ju, S, log, ci = run_multi(src, intr, views, n_views, a.petioles,
                                           a.tau, a.budget, a.first, seed=seed)
        else:
            cr, ju, S, log, ci = run(src, intr, views, n_views, a.tau, a.budget, a.first)
    finally:
        src.close()

    out.mkdir(parents=True, exist_ok=True)
    doc = {"mode": "replay" if a.replay else "live", "path": a.path, "poses": str(pose_dir),
           "tau": a.tau, "budget": a.budget, "views_visited": S,
           "petioles": a.petioles,
           "final_ci_mm": ([None if c is None else round(c, 3) for c in ci] if multi
                           else (None if ci is None else round(ci, 3))),
           "reached_tau": ([bool(c is not None and c <= a.tau) for c in ci] if multi
                           else bool(ci is not None and ci <= a.tau)),
           "seconds": round(time.time() - t0, 1), "steps": log,
           "clicks": {"crown": cr, "junction": ju}}
    (out / "live_log.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False),
                                       encoding="utf-8")
    if multi:
        ok = sum(1 for x in doc["reached_tau"] if x)
        print(f"\nvisited {len(S)} of {n_views} views in {doc['seconds']}s for {a.petioles} "
              f"petioles; {ok} of {a.petioles} reached the {a.tau} mm target")
        for i, (c, t) in enumerate(zip(doc["final_ci_mm"], doc["reached_tau"]), 1):
            print(f"   petiole {i}: interval {c} mm  {'MET' if t else 'not met'}")
    else:
        print(f"\nvisited {len(S)} of {n_views} views in {doc['seconds']}s; "
              f"final interval {doc['final_ci_mm']} mm; "
              f"target {'MET' if doc['reached_tau'] else 'not met'}")
    print(f"-> {out / 'live_log.json'}")


if __name__ == "__main__":
    main()
