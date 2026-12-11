"""Pieces shared by the SO-100 tasks: scene objects, observation names and helpers, metric helpers,
the perception-noise env base (stack, transport) and the scripted pick-up (sort, stack, transport)."""
from __future__ import annotations

import mujoco
import numpy as np

from armedit.envs.base import ArmEnv
from armedit.envs.ik import WaypointExpert
from armedit.robots.so100 import PROFILE

JAW_OPEN, JAW_CLOSED = PROFILE.jaw["open"], PROFILE.jaw["closed"]

# the arm part of every SO-100 task observation: joint angles, then joint targets
ARM_OBS = (["q_rot", "q_pitch", "q_elbow", "q_wpitch", "q_wroll", "q_jaw"] +
           ["c_rot", "c_pitch", "c_elbow", "c_wpitch", "c_wroll", "c_jaw"])

BLOCK_HALF = 0.0125


# ---------------------------------------------------------------- scene


def add_block(spec: mujoco.MjSpec, name="block", pos=(0, -0.25, BLOCK_HALF), half=BLOCK_HALF, mass=0.03,
              rgba=(0.85, 0.1, 0.1, 1)):
    """A free-floating cube `name` with joint `<name>_free` and geom `<name>_geom`."""
    blk = spec.worldbody.add_body(name=name, pos=list(pos))
    blk.add_freejoint(name=f"{name}_free")
    blk.add_geom(name=f"{name}_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[half] * 3, mass=mass,
                 rgba=list(rgba), friction=[1, 0.005, 0.0001])
    return blk


def add_bin(spec: mujoco.MjSpec, name, center, half, wall, rgba):
    """An open square tray: a thin floor plate and four walls, as body `bin_<name>`."""
    cx, cy = center
    b = spec.worldbody.add_body(name=f"bin_{name}", pos=[cx, cy, 0])
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[half, half, 0.002], pos=[0, 0, 0.002], rgba=rgba)
    for sx, sy, hx, hy in [(1, 0, 0.003, half), (-1, 0, 0.003, half), (0, 1, half, 0.003), (0, -1, half, 0.003)]:
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, hy, wall / 2],
                   pos=[sx * half, sy * half, wall / 2], rgba=rgba)
    return b


def set_free_pose(d: mujoco.MjData, qadr: int, xyz, yaw: float):
    """Position and yaw (about z) of a free joint whose qpos starts at qadr."""
    d.qpos[qadr:qadr + 3] = xyz
    d.qpos[qadr + 3:qadr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]


# ---------------------------------------------------------------- observations and metrics


def index(obs_names):
    return {n: k for k, n in enumerate(obs_names)}


def col(idx, name):
    return lambda o: o[:, idx[name]]


def moves(a):
    return np.atleast_2d(np.asarray(a, dtype=float))


def jaw_activity(a):
    return float(np.abs(moves(a)[:, 5]).mean())


def arm_effort(a):
    return float(np.abs(moves(a)[:, :5]).mean())


# ---------------------------------------------------------------- perception noise (stack, transport)

NOISE_STD = 0.003            # metres, per axis, per step: what a camera / tag tracker would give


class PerceivedEnv(ArmEnv):
    """An ArmEnv whose observation contains perceived object positions with Gaussian noise (NOISE_DIM
    values, fresh every step); joint angles and the grip point come from the encoders and are exact.

    Subclasses implement _obs(noise) (the observation for a given noise vector) and call
    draw_noise(rng) where the old envs drew it: at the end of reset_task and at the start of task_step,
    so the RNG is consumed in the same order. clean_obs() is the observation without noise (scripted
    experts act on it)."""

    NOISE_DIM = 6

    def __init__(self, robot, render_mode=None, noise_std=NOISE_STD):
        self.noise_std = noise_std
        self._noise = np.zeros(self.NOISE_DIM)
        super().__init__(robot, render_mode)

    def _obs(self, noise) -> np.ndarray:
        raise NotImplementedError

    def draw_noise(self, rng: np.random.Generator):
        self._noise = rng.normal(0, self.noise_std, self.NOISE_DIM) if self.noise_std else np.zeros(self.NOISE_DIM)

    def observe(self):
        return self._obs(self._noise)

    def obs(self):          # old name
        return self.observe()

    def clean_obs(self):
        return self._obs(np.zeros(self.NOISE_DIM))


# ---------------------------------------------------------------- scripted experts: the shared pick-up


class PickExpert(WaypointExpert):
    """A waypoint expert whose first job is to pick up the block: line up over it at PRE_Z, descend with
    the jaw open, close at GRASP_DZ above its centre; if low and off to the side, rise or align first.
    Subclasses use pick_phase / pick_waypoint for the not-holding part of their phase logic."""

    PRE_Z, GRASP_DZ = 0.07, 0.004

    def __init__(self, model):
        super().__init__(model, PROFILE.home, PROFILE.action_scale)

    def pick_phase(self, g, b):
        xy = np.linalg.norm(g[:2] - b[:2])
        if g[2] > self.PRE_Z - 0.015:                 # high: line up over the block, then go down
            return "approach" if xy > 0.01 else "descend"
        if xy > 0.03:                                  # low and far from the block: go up first
            return "rise"
        if xy > 0.008:                                 # low and slightly off: correct sideways at this height
            return "align"
        if g[2] > b[2] + self.GRASP_DZ + 0.006:
            return "descend"
        return "close"

    def pick_waypoint(self, ph, g, b):
        """(p, jaw) for a pick phase (approach, rise, align, descend, close)."""
        if ph == "approach":
            return np.array([b[0], b[1], self.PRE_Z]), JAW_OPEN
        if ph == "rise":
            return np.array([g[0], g[1], self.PRE_Z]), JAW_OPEN
        if ph == "align":
            return np.array([b[0], b[1], g[2]]), JAW_OPEN
        if ph == "descend":
            return np.array([b[0], b[1], b[2] + self.GRASP_DZ]), JAW_OPEN
        if ph == "close":
            return np.array([b[0], b[1], b[2] + self.GRASP_DZ]), JAW_CLOSED
        raise ValueError(ph)


def perceived_parts(o):
    """grip, perceived block, perceived second object, holding: the layout of the 28-dim stack and
    transport observations (after ARM_OBS)."""
    return o[12:15], o[15:18], o[18:21], o[21] > 0.5
