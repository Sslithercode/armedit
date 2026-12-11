"""The sorting task on the physical arm, giving the network the same 23 inputs as the sim (So100SortEnv).

    joint angles q      read from the servos, converted with the JointMap
    joint targets c     kept here: start at the measured pose, each step adds ACTION_SCALE * action
    grip xyz            forward kinematics of the measured angles in the MuJoCo model
    block xyz           where the block was put (a mat position); once held it moves with the jaw
    block_is_red        given (orange counts as red)
    holding             estimated with the sim's grasp rule (jaw commanded closed, jaw nearly closed, block
                        within 2 cm of the grip) plus a real check: the jaw stopped on the block rather than
                        closing fully. Released when the jaw opens past the sim's release angle.
    rel xyz             block - grip

Safety: commanded targets are clipped to the model's joint limits, and a step whose commanded pose would put the
grip point below Z_MIN is not sent for the four positioning joints. LeRobot additionally caps how far any
single command may move a servo (RealArm max_step_*).
"""
import time

import mujoco
import numpy as np

from physical.arm_io import sleep_until
from physical.common import (ACTION_SCALE, BLOCK_HALF, DT, GRASP_JAW, GRASP_RADIUS, HOME, JAW_ON_BLOCK_DEFAULT,
                             JAW_OPEN, MAX_STEPS, RELEASE_JAW, build_model, zone_of)

Z_MIN = 0.010          # lowest commanded grip height (the network grasps at about 1.7 cm)
SETTLE_STEPS = 15      # steps after release before the outcome is read
GRIP_SQUEEZE = 0.10    # rad (~3 % gripper): the jaw is never sent further closed than this past where it is.
                       # LeRobot's gripper protection trips at ~22-25 % load (about 4 % past contact on a block)
                       # and then drops the grip to ~10 %: the block slid out. 2 % past contact held at 12 % load.


class PhysicalSortEnv:
    def __init__(self, arm, block_xy, red, jaw_on_block=None, assume_grasp=False, slow=1.0, max_steps=MAX_STEPS):
        self.arm, self.red, self.assume_grasp = arm, bool(red), assume_grasp
        self.block0 = np.array([block_xy[0], block_xy[1], BLOCK_HALF])
        self.jaw_on_block = JAW_ON_BLOCK_DEFAULT if jaw_on_block is None else jaw_on_block
        self.period = DT * slow
        self.max_steps = max_steps
        self.m = build_model()
        self.d = mujoco.MjData(self.m)
        self.lo, self.hi = self.m.jnt_range[:6, 0].copy(), self.m.jnt_range[:6, 1].copy()
        self.grip_site = self.m.site("grip").id
        self.jaw_body = self.m.body("Fixed_Jaw").id

    # ------------------------------------------------------------ kinematics
    def _fk(self, q):
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.d)
        return (self.d.site_xpos[self.grip_site].copy(), self.d.xpos[self.jaw_body].copy(),
                self.d.xmat[self.jaw_body].reshape(3, 3).copy())

    def grip(self):
        return self._fk(self.q)[0]

    def block(self):
        if not self.holding:
            return self.block_pos.copy()
        _, jp, jr = self._fk(self.q)
        return jp + jr @ self.block_rel

    def obs(self):
        g, b = self.grip(), self.block()
        return np.concatenate([self.q, self.ctrl, g, b, [float(self.red), float(self.holding)], b - g]
                              ).astype(np.float32)

    # ------------------------------------------------------------ motion
    def _tick(self):
        if self.arm.realtime:
            self._deadline += self.period
            sleep_until(self._deadline)

    def move_to(self, target, seconds=3.0):
        """Straight-line move in joint space from the measured pose, then hold."""
        q0 = self.arm.read_q()
        n = max(1, int(seconds / DT))
        self._deadline = time.perf_counter()
        for i in range(1, n + 1):
            self.arm.send_q(q0 + (target - q0) * i / n)
            if self.arm.realtime:
                self._deadline += DT
                sleep_until(self._deadline)
        for _ in range(int(0.5 / DT)):   # let the servos arrive
            self.arm.send_q(target)
            if self.arm.realtime:
                self._deadline += DT
                sleep_until(self._deadline)

    def hold(self):
        """Command the measured pose (stop moving)."""
        self.arm.send_q(self.arm.read_q())

    # ------------------------------------------------------------ episode
    def reset(self, go_home=True):
        if go_home:
            home = HOME.copy()
            home[5] = JAW_OPEN
            self.move_to(home)
        self.q = self.arm.read_q()
        self.ctrl = self.q.copy()
        self.block_pos = self.block0.copy()
        self.block_rel = np.zeros(3)
        self.holding = self.ever_held = False
        self.release_t = None
        self.t = self.blocked = 0
        self.jaw_hist = []
        self._deadline = time.perf_counter()
        return self.obs(), {}

    def _grasp_ok(self):
        jaw, jaw_cmd = self.q[5], self.ctrl[5]
        if jaw_cmd >= GRASP_JAW or np.linalg.norm(self.block() - self.grip()) >= GRASP_RADIUS:
            return False
        if self.assume_grasp:           # air run: no block in the jaw, pretend it is there
            return jaw < 0.45
        # the jaw stopped on the block: inside the block-width window and no longer closing (still for 3 steps),
        # so a jaw sweeping through the window on its way to fully closed does not count
        h = self.jaw_hist[-4:]
        settled = len(h) == 4 and max(h) - min(h) < np.radians(2.0)
        return settled and self.jaw_on_block - 0.10 < jaw < max(0.45, self.jaw_on_block + 0.15)

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
        new = np.clip(self.ctrl + ACTION_SCALE * a, self.lo, self.hi)
        if self._fk(new)[0][2] < Z_MIN:
            new[:4] = self.ctrl[:4]
            self.blocked += 1
        self.ctrl = new
        sent = new.copy()
        sent[5] = max(new[5], self.q[5] - GRIP_SQUEEZE)   # firm, but under the gripper's overload protection
        self.arm.send_q(sent)
        self._tick()
        self.q = self.arm.read_q()
        self.jaw_hist.append(self.q[5])

        if not self.holding and self._grasp_ok():
            _, jp, jr = self._fk(self.q)
            self.block_rel = jr.T @ (self.block_pos - jp)
            self.holding = self.ever_held = True
        elif self.holding and self.q[5] > RELEASE_JAW:
            b = self.block()
            self.holding = False
            self.block_pos = np.array([b[0], b[1], BLOCK_HALF])   # it drops onto the flat mat
            self.release_t = self.t
        self.t += 1

        term, outcome = False, None
        if self.release_t is not None and self.t - self.release_t >= SETTLE_STEPS:
            term = True
            z = zone_of(self.block_pos[:2])
            target = "left" if self.red else "right"
            outcome = "success" if z == target else "wrong_bin" if z else "dropped"
        trunc = self.t >= self.max_steps and not term
        if trunc:
            outcome = "timeout"
        info = {"outcome": outcome, "holding": self.holding, "blocked": self.blocked,
                "landed": zone_of(self.block_pos[:2]) if self.release_t is not None else None}
        return self.obs(), float(outcome == "success"), term, trunc, info
