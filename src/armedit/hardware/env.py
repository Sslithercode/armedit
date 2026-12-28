"""The sorting task on the real arm: the network's 23 inputs, rebuilt from what the arm reports.

    joint angles     from the servos, through the joint map
    joint targets    kept here: start at the measured pose, each step adds action_scale * action
    grip xyz         forward kinematics of the measured angles
    block xyz        where the block was put; once held it moves with the jaw; let go, it drops straight down
    block_is_red     given (orange counts as red)
    holding          the simulation's grasp rule plus a real check: the jaw stopped on the block, not fully closed

Gate is the one way a joint target reaches the arm."""
from __future__ import annotations

import time

import numpy as np

from armedit.envs.base import JAW_SQUEEZED
from armedit.hardware import HardwareError
from armedit.hardware.arm import sleep_until
from armedit.hardware.kinematics import Kin
from armedit.registry import get_robot

Z_MIN = 0.010          # lowest commanded grip height, m (the network grasps at about 1.7 cm)
SQUEEZE_PERCENT = 2.9  # the jaw is never sent further closed than this past where it is, in servo percent (0.10 rad on
                       # the arm this was measured on). LeRobot's gripper protection trips at ~22-25 % load (about 4 %
                       # past contact on a block) and then drops the grip to ~10 %, so the block slides out; 2 % past
                       # contact held at 12 % load.
SAG = np.radians(10)   # a body joint this close to its target is holding it: gravity, not a move under way
SETTLE_STEPS = 15      # steps after the release before the outcome is read


class Gate:
    """Checks every joint target before it is sent. `last` is the target in force (None: nothing sent yet).

    The servos have no integral term, so a loaded arm rests a few degrees below its target. Taking the measured pose as
    the next target would lower it by that much again, so holding and new moves start from the target in force."""

    def __init__(self, arm, kin: Kin):
        self.arm, self.kin = arm, kin
        self.last, self.blocked = None, 0
        self.jaw = None            # the jaw target in force: `last` has the one asked for, before the squeeze limit

    def start(self, q):
        self.last, self.blocked, self.jaw = np.array(q, dtype=float), 0, None

    def pose(self, q_now):
        """Where the arm is being held: the target in force for each body joint near it, else the measured angle."""
        ref = self.last if self.last is not None else self.arm.goal_q()
        q = np.array(q_now, dtype=float)
        if ref is not None:
            near = np.abs(np.asarray(ref)[:5] - q[:5]) < SAG
            q[:5][near] = np.asarray(ref)[:5][near]
        return q

    def _send(self, body_and_jaw, q_now):
        sent = np.array(body_and_jaw, dtype=float)
        sent[5] = max(sent[5], q_now[5] - SQUEEZE_PERCENT * abs(self.arm.jmap.jaw_k))
        self.arm.send_q(sent)
        self.jaw = sent[5]

    def send(self, target, q_now):
        """Send `target` (clipped to the joint limits); one that would lower the grip below Z_MIN keeps the positioning
        joints where they were. Returns the target in force."""
        target = np.asarray(target, dtype=float)
        if not (np.isfinite(target).all() and np.isfinite(q_now).all()):
            raise HardwareError("a joint target or reading is not a number; nothing was sent")
        # a joint that starts outside the model's limits may come back at the move's own pace, never go further out
        new = np.clip(target, np.minimum(self.kin.lo, self.last), np.maximum(self.kin.hi, self.last))
        z = self.kin.grip(new)[2]
        if z < Z_MIN and z < self.kin.grip(self.last)[2]:
            new[:4] = self.last[:4]
            self.blocked += 1
        self.last = new.copy()
        self._send(new, q_now)
        return new

    def check_path(self, q0, target):
        """Refuse a straight joint-space move that dips the grip into the table (from wherever it starts)."""
        z = [self.kin.grip(q0 + (target - q0) * s)[2] for s in np.linspace(0, 1, 50)]
        if min(z) < min(Z_MIN, z[0]) - 0.002:
            raise HardwareError(f"the straight move there would take the grip down to {min(z) * 100:.1f} cm, into the "
                                f"table; turn the torque off (`armedit hardware relax`), lift the arm by hand, try again")

    def hold(self):
        """Stay here, with the jaw's grip as it is. Nothing to do if nothing was sent."""
        if self.last is None:
            return
        q = self.arm.read_q()
        if np.isfinite(q).all():
            # keep squeezing a block exactly as hard; do not go on closing or opening
            jaw = q[5] if self.jaw is None else min(self.jaw, q[5])
            self.last = np.r_[self.pose(q)[:5], jaw]
            self._send(self.last, q)


class SortHardwareEnv:
    INPUTS = ("q_rot", "q_pitch", "q_elbow", "q_wpitch", "q_wroll", "q_jaw", "c_rot", "c_pitch", "c_elbow", "c_wpitch",
              "c_wroll", "c_jaw", "grip_x", "grip_y", "grip_z", "block_x", "block_y", "block_z", "block_is_red", "holding",
              "rel_x", "rel_y", "rel_z")

    def __init__(self, spec, arm, block_cm, red, jaw_on_block=None, assume_grasp=False, slow=1.0, max_steps=None):
        if tuple(spec.inputs) != self.INPUTS:
            raise HardwareError(f"{spec.key}: its inputs are not the ones the real arm can rebuild")
        if not slow >= 1:
            raise HardwareError("--slow must be 1 or more: the arm never runs faster than the simulation")
        self.spec, self.arm, self.hw = spec, arm, spec.hardware
        self.robot = get_robot(spec.robot)
        self.kin = Kin(self.robot)
        self.gate = Gate(arm, self.kin)
        self.red, self.assume_grasp = bool(red), assume_grasp
        self.half = self.hw["block_zone"]["half"]
        self.block0 = np.array([*self.kin.mat_to_sim(*block_cm), self.half])
        self.jaw_on_block = self.robot.hardware.jaw_ref["block"] if jaw_on_block is None else jaw_on_block
        self.action_scale = np.array(self.robot.action_scale)
        self.dt = self.robot.frame_skip * self.kin.m.opt.timestep
        self.period = self.dt * slow
        self.max_steps = max_steps or self.hw["max_steps"]
        self.home_q = np.array([*self.robot.home[:5], self.robot.jaw["open"]])
        self.q = self.ctrl = None
        self.holding, self.t = False, 0
        self._deadline = 0.0

    # ------------------------------------------------------------ state
    def in_zone(self):
        """Is the block where the network was trained to find it?"""
        (x0, x1), (y0, y1) = self.hw["block_zone"]["x"], self.hw["block_zone"]["y"]
        return x0 - 1e-3 <= self.block0[0] <= x1 + 1e-3 and y0 - 1e-3 <= self.block0[1] <= y1 + 1e-3

    def zone_of(self, xy):
        """The bin a block resting at xy is in, or None."""
        for name, c in self.hw["bins"].items():
            if np.abs(np.asarray(xy) - c).max() < self.hw["bin_half"]:
                return name
        return None

    def target_bin(self):
        return "left" if self.red else "right"

    def grip(self):
        return self.kin.grip(self.q)

    def block(self):
        if not self.holding:
            return self.block_pos.copy()
        _, p, r = self.kin.fk(self.q)
        return p + r @ self.block_rel

    def obs(self):
        g, b = self.grip(), self.block()
        return np.concatenate([self.q, self.ctrl, g, b, [float(self.red), float(self.holding)], b - g]).astype(np.float32)

    def tick(self, period=None):
        if self.arm.realtime:
            # a late step (a slow read) is not made up for by rushing the next ones
            self._deadline = max(self._deadline + (period or self.period), time.perf_counter())
            sleep_until(self._deadline)

    def start_clock(self):
        self._deadline = time.perf_counter()

    # ------------------------------------------------------------ episode
    def reset(self):
        self.q = self.arm.read_q()
        self.ctrl = self.q.copy()
        self.gate.start(self.q)
        self.block_pos, self.block_rel = self.block0.copy(), np.zeros(3)
        self.holding, self.release_t, self.t, self.jaw_hist = False, None, 0, []
        self.start_clock()
        return self.obs()

    def _grasp_ok(self):
        jaw = self.q[5]
        if self.ctrl[5] >= self.robot.jaw["grasp"] or \
                np.linalg.norm(self.block() - self.grip()) >= self.robot.grasp_radius:
            return False
        if self.assume_grasp:           # air run: no block, pretend it is there
            return jaw < JAW_SQUEEZED
        # the jaw stopped on the block: inside the block-width window and still for 3 steps, so a jaw sweeping through
        # the window on its way to fully closed does not count
        h = self.jaw_hist[-4:]
        settled = len(h) == 4 and max(h) - min(h) < np.radians(2.0)
        return settled and self.jaw_on_block - 0.10 < jaw < max(JAW_SQUEEZED, self.jaw_on_block + 0.15)

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
        self.ctrl = self.gate.send(self.ctrl + self.action_scale * a, self.q)
        self.tick()
        self.q = self.arm.read_q()
        self.jaw_hist.append(self.q[5])
        if not self.holding and self._grasp_ok():
            _, p, r = self.kin.fk(self.q)
            self.block_rel = r.T @ (self.block_pos - p)
            self.holding = True
        elif self.holding and self.q[5] > self.robot.jaw["release"]:
            b = self.block()
            self.holding = False
            self.block_pos = np.array([b[0], b[1], self.half])
            self.release_t = self.t
        self.t += 1

        landed = self.zone_of(self.block_pos[:2]) if self.release_t is not None else None
        term = self.release_t is not None and self.t - self.release_t >= SETTLE_STEPS
        trunc = self.t >= self.max_steps and not term
        outcome = None
        if term:
            outcome = "success" if landed == self.target_bin() else "wrong_bin" if landed else "dropped"
        elif trunc:
            outcome = "timeout"
        return self.obs(), float(outcome == "success"), term, trunc, \
            {"outcome": outcome, "holding": self.holding, "blocked": self.gate.blocked, "landed": landed}

    def sim_twin(self):
        """The task's simulation with the arm at home and the block at the same place."""
        from armedit.hardware.arm import place_block
        sim = self.spec.make_env()
        sim.reset(seed=0, options={"red": self.red})
        sim.d.qpos[:6] = sim.d.ctrl[:6] = self.home_q
        place_block(sim, self.block0[:2], self.red)
        return sim
