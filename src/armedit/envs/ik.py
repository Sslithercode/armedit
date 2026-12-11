"""Inverse kinematics and the waypoint-following expert shared by the scripted SO-100 experts.

A waypoint expert is a pure function of the observation: it picks a Cartesian waypoint for the grip
point from the situation (`waypoint`, task-specific), solves IK for it (position + fingers pointing
down), and returns the clipped joint-target step toward it, so a memoryless MLP can copy it.
"""
from __future__ import annotations

import mujoco
import numpy as np


class WaypointExpert:
    """IK on the arm's first four joints from a fixed nominal pose, plus the rate-limited step toward
    the solution. Subclasses implement `waypoint(o) -> (phase, p | None, jaw)`; p None = go home.

    Attributes kept under their old names (m, d, site, tip, lo, hi) so experts that subclass the old
    ScriptedExpert and swap in their own model keep working."""

    NOMINAL = np.array([0.0, -1.33, 1.74, 1.15, 0.0, 0.0])   # fingers down over the middle of the workspace

    def __init__(self, model: mujoco.MjModel, home, action_scale):
        self.m = model
        self.d = mujoco.MjData(self.m)
        self.site = self.m.site("grip").id
        self.tip = self.m.site("finger_tip").id
        self.lo, self.hi = self.m.jnt_range[:6, 0], self.m.jnt_range[:6, 1]
        self.home = np.array(home, dtype=np.float64)
        self.action_scale = np.array(action_scale, dtype=np.float64)

    def goal_q(self, p, w_down=1.0):
        """Joint angles that put the grip point at p, solved from the same nominal pose every time, so the
        answer is a smooth function of p (and never drifts into an awkward elbow configuration)."""
        q0 = self.NOMINAL.copy()
        q0[0] = np.arctan2(-p[0], -p[1])          # face the target first (the arm points along -y at 0)
        return self.ik(q0, p, iters=60, w_down=w_down)

    def ik(self, q0, p, iters=25, w_down=1.0):
        d = self.d
        q = q0.copy()
        for _ in range(iters):
            d.qpos[:6] = q
            mujoco.mj_kinematics(self.m, d)
            mujoco.mj_comPos(self.m, d)
            gp, tp = d.site_xpos[self.site], d.site_xpos[self.tip]
            Jg, Jt = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
            mujoco.mj_jacSite(self.m, d, Jg, None, self.site)
            mujoco.mj_jacSite(self.m, d, Jt, None, self.tip)
            # fingers point down: tip directly below grip -> (tip - grip).xy = 0
            e = np.concatenate([p - gp, -w_down * 0.5 * (tp[:2] - gp[:2])])
            J = np.vstack([Jg[:, :4], w_down * 0.5 * (Jt[:2, :4] - Jg[:2, :4])])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(5), e)
            q[:4] = np.clip(q[:4] + dq, self.lo[:4], self.hi[:4])
            if np.linalg.norm(e) < 1e-4:
                break
        return q

    def waypoint(self, o):
        raise NotImplementedError

    def act(self, o):
        q, ctrl, g = o[0:6], o[6:12], o[12:15]
        ph, p, jaw = self.waypoint(o)
        if p is None:
            tgt = self.home.copy()
        else:
            # fingers must point down to grasp; while carrying, reach matters more than orientation
            tgt = self.goal_q(p, w_down=0.3 if ph == "carry" else 1.0)
        tgt[4] = 0.0 if p is not None else tgt[4]       # wrist roll held at 0 (the cube is symmetric enough)
        tgt[5] = jaw
        a = (tgt - ctrl) / self.action_scale            # move the commands toward the goal, rate-limited
        return np.clip(a, -1, 1).astype(np.float32)
