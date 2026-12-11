"""Task adapter: SO-100 arm sorting blocks by color in MuJoCo (arm/so100_sort.py), with a ReLU MLP
policy (23 -> 256 -> 256 -> 6, tanh output) trained by copying a scripted expert (arm/train_bc.py).

Actions are joint-target changes (Rotation, Pitch, Elbow, Wrist_Pitch, Wrist_Roll, Jaw).
Episode return is 1 for a block in the correct bin, else 0, so mean return = success rate.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "arm"))
sys.path.insert(0, str(ROOT / ".claude" / "skills" / "arm-edit-agent" / "scripts"))
from so100_sort import ACTIONS as _ACTIONS, BIN, BIN_HALF, OBS_NAMES, So100SortEnv  # noqa: E402
from armedit.policy import load_torch  # noqa: E402

NAME = "so100_sort"
DESCRIPTION = ("An SO-100 robot arm picks up a block from the table and drops it into a bin by color: "
               "red blocks go in the left bin, blue blocks in the right bin. It reaches over the block, "
               "lowers with the gripper pointing down, closes the jaw, lifts, carries the block over the "
               "bin, opens the jaw, and returns to its home pose.")

ACTIONS = list(_ACTIONS)
INPUTS = list(OBS_NAMES)
SUCCESS_RETURN = 0.5          # return is 1 (correct bin) or 0; "damaging" = success rate below 50%
MODEL = ROOT / "models" / "so100_sort_bc.pt"

_i = {n: k for k, n in enumerate(OBS_NAMES)}


def _col(name):
    return lambda o: o[:, _i[name]]


def _dist(o, a, b):
    return np.linalg.norm(o[:, [_i[a + "_x"], _i[a + "_y"]]] - np.asarray(b)[None, :], axis=1)


def _tgt(o):
    red = o[:, _i["block_is_red"]] > 0.5
    return np.where(red[:, None], np.asarray(BIN["left"])[None, :], np.asarray(BIN["right"])[None, :])


VARIABLES = {
    # raw observation
    **{n: (_col(n), "continuous") for n in OBS_NAMES if n not in ("block_is_red", "holding")},
    "block_is_red": (lambda o: (o[:, _i["block_is_red"]] > 0.5).astype(int), "binary"),
    "holding": (lambda o: (o[:, _i["holding"]] > 0.5).astype(int), "binary"),
    # derived
    "grip_block_xy": (lambda o: np.hypot(o[:, _i["rel_x"]], o[:, _i["rel_y"]]), "continuous"),
    "grip_block_dist": (lambda o: np.linalg.norm(o[:, [_i["rel_x"], _i["rel_y"], _i["rel_z"]]], axis=1), "continuous"),
    "grip_to_left_bin": (lambda o: _dist(o, "grip", BIN["left"]), "continuous"),
    "grip_to_right_bin": (lambda o: _dist(o, "grip", BIN["right"]), "continuous"),
    "block_in_left_bin": (lambda o: ((np.abs(o[:, _i["block_x"]] - BIN["left"][0]) < BIN_HALF) &
                                     (np.abs(o[:, _i["block_y"]] - BIN["left"][1]) < BIN_HALF)).astype(int), "binary"),
    "block_in_right_bin": (lambda o: ((np.abs(o[:, _i["block_x"]] - BIN["right"][0]) < BIN_HALF) &
                                      (np.abs(o[:, _i["block_y"]] - BIN["right"][1]) < BIN_HALF)).astype(int), "binary"),
    "jaw_open": (lambda o: (o[:, _i["q_jaw"]] > 0.5).astype(int), "binary"),
    # relative to the block's target bin (red -> left bin, blue -> right bin); +x = robot's left,
    # -y = away from the robot. Added for the "place toward the top-left corner" request.
    "grip_dx_bin": (lambda o: o[:, _i["grip_x"]] - _tgt(o)[:, 0], "continuous"),
    "grip_dy_bin": (lambda o: o[:, _i["grip_y"]] - _tgt(o)[:, 1], "continuous"),
    "grip_to_target_bin": (lambda o: np.hypot(o[:, _i["grip_x"]] - _tgt(o)[:, 0], o[:, _i["grip_y"]] - _tgt(o)[:, 1]), "continuous"),
    "block_dx_bin": (lambda o: o[:, _i["block_x"]] - _tgt(o)[:, 0], "continuous"),
    "block_dy_bin": (lambda o: o[:, _i["block_y"]] - _tgt(o)[:, 1], "continuous"),
    # polar position of the grip around the robot base (world origin): reach in metres, azimuth in
    # radians (0 = straight ahead along -y, + = toward +x, the robot's left)
    "grip_reach": (lambda o: np.hypot(o[:, _i["grip_x"]], o[:, _i["grip_y"]]), "continuous"),
    "grip_azimuth": (lambda o: np.arctan2(o[:, _i["grip_x"]], -o[:, _i["grip_y"]]), "continuous"),
    "carry_red": (lambda o: ((o[:, _i["holding"]] > 0.5) & (o[:, _i["block_is_red"]] > 0.5)).astype(int), "binary"),
    "carry_blue": (lambda o: ((o[:, _i["holding"]] > 0.5) & (o[:, _i["block_is_red"]] <= 0.5)).astype(int), "binary"),
    "block_in_target_bin": (lambda o: ((np.abs(o[:, _i["block_x"]] - _tgt(o)[:, 0]) < BIN_HALF) &
                                       (np.abs(o[:, _i["block_y"]] - _tgt(o)[:, 1]) < BIN_HALF)).astype(int), "binary"),
}


def _moves(a):
    return np.atleast_2d(np.asarray(a, dtype=float))


METRICS = {
    "base_turn_left": lambda a: float(_moves(a)[:, 0].mean()),       # mean base rotation command (+ = toward +x, the left bin)
    "jaw_activity": lambda a: float(np.abs(_moves(a)[:, 5]).mean()),
    "arm_effort": lambda a: float(np.abs(_moves(a)[:, :5]).mean()),
    # release point relative to the target bin's centre: grip position on the last step the block is held
    # (= where it is let go), metres; +x = robot's left, -y = away from the robot
    "release_dx": lambda a, s: float(_release(s)[0]),
    "release_dy": lambda a, s: float(_release(s)[1]),
    # height of the grip point (metres above the table) on the last step the block is held = how high it is let go
    "release_z": lambda a, s: float(_release_z(s)),
    # where the block ends up (last step of the episode), relative to its target bin's centre, metres;
    # only meaningful on whole episodes (run / edit-check), per colour (NaN for the other colour), and
    # only for blocks that ended in their target bin (failures show up in the outcomes)
    "land_dx": lambda a, s: float(_land(s)[0]),
    "land_dy": lambda a, s: float(_land(s)[1]),
    "land_dx_red": lambda a, s: float(_land(s, 1)[0]),
    "land_dy_red": lambda a, s: float(_land(s, 1)[1]),
    "land_dx_blue": lambda a, s: float(_land(s, 0)[0]),
    "land_dy_blue": lambda a, s: float(_land(s, 0)[1]),
    # per colour, 1 if the block ended resting in its target / the other bin (NaN for the other colour)
    "placed_red": lambda a, s: _placed(s, 1, True),
    "placed_blue": lambda a, s: _placed(s, 0, True),
    "wrongbin_red": lambda a, s: _placed(s, 1, False),
    "wrongbin_blue": lambda a, s: _placed(s, 0, False),
}


def _placed(s, red, target):
    s = np.atleast_2d(np.asarray(s, dtype=float))
    if len(s) == 0 or int(s[-1, _i["block_is_red"]] > 0.5) != red:
        return float("nan")
    c = BIN["left" if (red == 1) == target else "right"]
    inside = abs(s[-1, _i["block_x"]] - c[0]) < BIN_HALF and abs(s[-1, _i["block_y"]] - c[1]) < BIN_HALF
    return float(inside and s[-1, _i["holding"]] < 0.5)


def _release(s):
    s = np.atleast_2d(np.asarray(s, dtype=float))
    held = np.flatnonzero(s[:, _i["holding"]] > 0.5) if len(s) else []
    if len(held) == 0:
        return (np.nan, np.nan)
    k = held[-1]
    t = _tgt(s[k:k + 1])[0]
    return (s[k, _i["grip_x"]] - t[0], s[k, _i["grip_y"]] - t[1])


def _release_z(s):
    s = np.atleast_2d(np.asarray(s, dtype=float))
    held = np.flatnonzero(s[:, _i["holding"]] > 0.5) if len(s) else []
    return s[held[-1], _i["grip_z"]] if len(held) else np.nan


def _land(s, red=None):
    s = np.atleast_2d(np.asarray(s, dtype=float))
    if len(s) == 0 or (red is not None and int(s[-1, _i["block_is_red"]] > 0.5) != red):
        return (np.nan, np.nan)
    t = _tgt(s[-1:])[0]
    d = (s[-1, _i["block_x"]] - t[0], s[-1, _i["block_y"]] - t[1])
    if max(abs(d[0]), abs(d[1])) >= BIN_HALF or s[-1, _i["holding"]] > 0.5:
        return (np.nan, np.nan)        # not resting in its target bin: counted by the outcome, not here
    return d


def make_env():
    return So100SortEnv()


def load_policy():
    return load_torch(MODEL)


def outcome(last_reward, terminated, truncated, info):
    return info.get("outcome") or ("timeout" if truncated else "terminated")


# more validation episodes so each colour has enough (about half the blocks are red)
SEEDS = {"val_rollouts": (100, 160)}
