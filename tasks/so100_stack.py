"""Task adapter: SO-100 arm stacking in MuJoCo (arm/so100_stack.py): pick up the red block and stack it on
the blue base block. ReLU MLP policy (28 -> 256 -> 256 -> 6, tanh output) trained by copying a scripted
expert, with perception noise on the block positions (arm/train_bc.py --task stack).

Actions are joint-target changes (Rotation, Pitch, Elbow, Wrist_Pitch, Wrist_Roll, Jaw).
Episode return is 1 when the block ends stacked on the base, else 0, so mean return = success rate.
Outcomes: success, toppled (base knocked over or pushed), timeout.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "arm"))
sys.path.insert(0, str(ROOT / ".claude" / "skills" / "arm-edit-agent" / "scripts"))
from so100_stack import ACTIONS as _ACTIONS, BASE_HALF, OBS_NAMES, So100StackEnv  # noqa: E402
from armedit.policy import load_torch  # noqa: E402

NAME = "so100_stack"
DESCRIPTION = ("An SO-100 robot arm picks up a small red block from the table and stacks it on top of a larger "
               "blue base block. It reaches over the red block, lowers with the gripper pointing down, closes "
               "the jaw, lifts, carries the block over the base, lowers it onto the base's top, opens the jaw, "
               "backs away upward and returns to its home pose. Block positions come from noisy perception.")

ACTIONS = list(_ACTIONS)
INPUTS = list(OBS_NAMES)
SUCCESS_RETURN = 0.5          # return is 1 (stacked) or 0
MODEL = ROOT / "models" / "so100_stack_bc.pt"

_i = {n: k for k, n in enumerate(OBS_NAMES)}


def _col(name):
    return lambda o: o[:, _i[name]]


VARIABLES = {
    # raw observation (block and base positions are perceived, with noise)
    **{n: (_col(n), "continuous") for n in OBS_NAMES if n != "holding"},
    "holding": (lambda o: (o[:, _i["holding"]] > 0.5).astype(int), "binary"),
    # derived
    "grip_block_xy": (lambda o: np.hypot(o[:, _i["rel_x"]], o[:, _i["rel_y"]]), "continuous"),
    "block_base_xy": (lambda o: np.hypot(o[:, _i["over_x"]], o[:, _i["over_y"]]), "continuous"),
    "grip_over_base_z": (lambda o: o[:, _i["grip_z"]] - (o[:, _i["base_z"]] + BASE_HALF), "continuous"),
    "block_on_base": (lambda o: ((np.abs(o[:, _i["over_x"]]) < BASE_HALF) & (np.abs(o[:, _i["over_y"]]) < BASE_HALF)
                                 & (np.abs(o[:, _i["over_z"]]) < 0.01)).astype(int), "binary"),
    "jaw_open": (lambda o: (o[:, _i["q_jaw"]] > 0.5).astype(int), "binary"),
}


def _moves(a):
    return np.atleast_2d(np.asarray(a, dtype=float))


METRICS = {
    "jaw_activity": lambda a: float(np.abs(_moves(a)[:, 5]).mean()),
    "arm_effort": lambda a: float(np.abs(_moves(a)[:, :5]).mean()),
}


def make_env():
    return So100StackEnv()


def load_policy():
    return load_torch(MODEL)


def outcome(last_reward, terminated, truncated, info):
    return info.get("outcome") or ("timeout" if truncated else "terminated")
