"""Task adapter: SO-100 arm transport over a wall in MuJoCo (arm/so100_transport.py): pick up the block on
the robot's right, carry it over a wall that runs straight out from the robot, and set it down on the
target pad on the robot's left. ReLU MLP policy (28 -> 256 -> 256 -> 6, tanh output) trained by copying a
scripted expert, with perception noise on the block and pad positions (arm/train_bc.py --task transport).

Actions are joint-target changes (Rotation, Pitch, Elbow, Wrist_Pitch, Wrist_Roll, Jaw).
Episode return is 1 when the block ends on the pad, else 0, so mean return = success rate.
Outcomes: success, hit_wall (the block or arm touched the wall), timeout.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "arm"))
sys.path.insert(0, str(ROOT / ".claude" / "skills" / "arm-edit-agent" / "scripts"))
from so100_transport import (ACTIONS as _ACTIONS, OBS_NAMES, PAD_HALF, WALL_H, WALL_T, WALL_Y,  # noqa: E402
                             So100TransportEnv)
from armedit.policy import load_torch  # noqa: E402

NAME = "so100_transport"
DESCRIPTION = ("An SO-100 robot arm picks up a red block on its right, lifts it, carries it over a 4 cm wall that "
               "runs straight out from the robot along the middle of the table, and sets it down on a green "
               "target pad on its left. It reaches over the block, lowers with the gripper pointing down, closes "
               "the jaw, lifts, carries the block across above the wall, lowers it onto the pad, opens the jaw, "
               "backs away upward and returns to its home pose. Block and pad positions come from noisy "
               "perception. The wall is fixed: x = 0, y from -0.34 to -0.13, 4 cm tall, 1 cm thick.")

ACTIONS = list(_ACTIONS)
INPUTS = list(OBS_NAMES)
SUCCESS_RETURN = 0.5          # return is 1 (block on the pad) or 0
MODEL = ROOT / "models" / "so100_transport_bc.pt"

_i = {n: k for k, n in enumerate(OBS_NAMES)}


def _col(name):
    return lambda o: o[:, _i[name]]


VARIABLES = {
    # raw observation (block and pad positions are perceived, with noise)
    **{n: (_col(n), "continuous") for n in OBS_NAMES if n != "holding"},
    "holding": (lambda o: (o[:, _i["holding"]] > 0.5).astype(int), "binary"),
    # derived
    "grip_block_xy": (lambda o: np.hypot(o[:, _i["rel_x"]], o[:, _i["rel_y"]]), "continuous"),
    "block_target_xy": (lambda o: np.hypot(o[:, _i["to_target_x"]], o[:, _i["to_target_y"]]), "continuous"),
    "grip_over_wall_z": (lambda o: o[:, _i["grip_z"]] - WALL_H, "continuous"),
    "grip_wall_dx": (lambda o: o[:, _i["grip_x"]], "continuous"),          # signed distance from the wall's plane (x = 0)
    "grip_near_wall": (lambda o: ((np.abs(o[:, _i["grip_x"]]) < 0.04) & (o[:, _i["grip_y"]] > WALL_Y[0])
                                  & (o[:, _i["grip_y"]] < WALL_Y[1])).astype(int), "binary"),
    "block_on_pad": (lambda o: ((np.abs(o[:, _i["to_target_x"]]) < PAD_HALF) & (np.abs(o[:, _i["to_target_y"]]) < PAD_HALF)
                                & (o[:, _i["block_z"]] < 0.025)).astype(int), "binary"),
    "jaw_open": (lambda o: (o[:, _i["q_jaw"]] > 0.5).astype(int), "binary"),
}


def _moves(a):
    return np.atleast_2d(np.asarray(a, dtype=float))


METRICS = {
    "jaw_activity": lambda a: float(np.abs(_moves(a)[:, 5]).mean()),
    "arm_effort": lambda a: float(np.abs(_moves(a)[:, :5]).mean()),
}


def make_env():
    return So100TransportEnv()


def load_policy():
    return load_torch(MODEL)


def outcome(last_reward, terminated, truncated, info):
    return info.get("outcome") or ("timeout" if truncated else "terminated")
