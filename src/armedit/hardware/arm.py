"""The arm the real-arm loop talks to. Every arm speaks LeRobot units on the wire (read_raw / send_raw) and model joint
angles through a JointMap (read_q / send_q). FakeArm is the task's simulation standing in for the hardware, behind a
made-up joint map, so the conversions are exercised the same way."""
from __future__ import annotations

import time

import numpy as np

from armedit.hardware.joint_map import JointMap


class Arm:
    realtime = True          # False: no waiting between steps
    jmap: JointMap | None

    def connect(self): ...
    def close(self): ...

    def read_raw(self, n=1) -> dict:
        raise NotImplementedError

    def send_raw(self, values: dict):
        raise NotImplementedError

    def torque_off(self):
        raise NotImplementedError

    def goal_q(self):
        """The target the servos are holding right now, if known: it differs from read_q by the arm's sag."""
        return None

    def read_q(self):
        return self.jmap.to_sim(self.read_raw())

    def send_q(self, q):
        self.send_raw(self.jmap.to_robot(q))


def place_block(sim, xy, red):
    """Put the simulated block at xy, square to the arm, coloured by `red`."""
    import mujoco
    a = sim.block_qadr
    z = sim.d.qpos[a + 2]
    sim.is_red = bool(red)
    sim.d.qpos[a:a + 7] = [xy[0], xy[1], z, 1, 0, 0, 0]
    mujoco.mj_forward(sim.m, sim.d)


class FakeArm(Arm):
    realtime = False

    def __init__(self, spec, true_map: JointMap, jmap: JointMap | None = None, red=True, noise_deg=0.0, seed=0):
        """true_map plays the real servos' unknown relation to the model; jmap is what the loop believes."""
        self.sim = spec.make_env()
        self.sim.reset(seed=seed, options={"red": red})
        self.true_map, self.jmap, self.noise = true_map, jmap, noise_deg
        self.rng = np.random.default_rng(seed)

    def place(self, xy, red=None):
        place_block(self.sim, xy, self.sim.is_red if red is None else red)

    def set_pose(self, q):
        """Hold the arm in a pose, as a person would."""
        import mujoco
        self.sim.d.qpos[:6] = self.sim.d.ctrl[:6] = q
        mujoco.mj_forward(self.sim.m, self.sim.d)

    def read_raw(self, n=1):
        r = self.true_map.to_robot(self.sim.d.qpos[:6])
        return {m: v + self.rng.normal(0, self.noise) for m, v in r.items()} if self.noise else r

    def send_raw(self, values):
        q = self.true_map.to_sim(values)
        self.sim.step(np.clip((q - self.sim.d.ctrl[:6]) / self.sim.action_scale, -1, 1))

    def torque_off(self):
        pass


def sleep_until(deadline):
    while (left := deadline - time.perf_counter()) > 0:
        time.sleep(min(left, 0.002))
