"""Where the arm is: the robot model's forward kinematics and the coordinates people measure in.

Model frame: metres, base origin at (0, 0), the robot faces -y and its left is +x. Mat: cm to the robot's left (L) and
forward of the shoulder axis (F). Sheet: cm left of the centre line, out from the base's front face, and up."""
from __future__ import annotations

import mujoco
import numpy as np

from armedit.hardware import HardwareError
from armedit.robots.base import RobotProfile


class Kin:
    def __init__(self, profile: RobotProfile):
        if profile.hardware is None:
            raise HardwareError(f"robot {profile.name!r} has no real-arm support")
        self.profile, self.hw = profile, profile.hardware
        self.m = profile.spec().compile()
        self.d = mujoco.MjData(self.m)
        self.n = len(profile.sim_joints)
        self.lo, self.hi = self.m.jnt_range[:self.n, 0].copy(), self.m.jnt_range[:self.n, 1].copy()
        self._grip = self.m.site("grip").id
        self._jaw = self.m.body(profile.grasp_body).id

    def fk(self, q):
        """(grip point, fixed jaw position, fixed jaw rotation) at joint angles q."""
        self.d.qpos[:self.n] = q
        mujoco.mj_kinematics(self.m, self.d)
        return (self.d.site_xpos[self._grip].copy(), self.d.xpos[self._jaw].copy(),
                self.d.xmat[self._jaw].reshape(3, 3).copy())

    def grip(self, q):
        return self.fk(q)[0]

    def tip(self, q):
        """The very tip of the fixed jaw."""
        _, p, r = self.fk(q)
        return p + r @ np.array(self.hw.fixed_tip)

    def mat_to_sim(self, L_cm, F_cm):
        return np.array([L_cm / 100.0, self.hw.pivot_y - F_cm / 100.0])

    def sim_to_mat(self, x, y):
        return x * 100.0, (self.hw.pivot_y - y) * 100.0

    def sheet(self, p):
        return p[0] * 100.0, (self.hw.base_front_y - p[1]) * 100.0, p[2] * 100.0
