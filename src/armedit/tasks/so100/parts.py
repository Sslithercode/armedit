"""Pieces shared by the SO-100 tasks: scene objects, observation names and helpers, metric helpers."""
from __future__ import annotations

import mujoco
import numpy as np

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
