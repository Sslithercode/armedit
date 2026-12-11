"""SO-100 color sorting in MuJoCo: pick up the block, put red blocks in the left bin and blue blocks
in the right bin (left/right as seen by the robot, which faces -y: its left is +x).

Env:  SortEnv (ArmEnv). State observation, delta joint-target actions, grasp assist.
Expert: SortExpert, a pure function of the observation (so a memoryless MLP can copy it).
Policy: ReLU MLP (23 -> 256 -> 256 -> 6, tanh output) trained by copying the expert.

Observation (23):
    qpos[6]   joint angles: Rotation, Pitch, Elbow, Wrist_Pitch, Wrist_Roll, Jaw
    ctrl[6]   current joint targets (the arm is position controlled; actions move these)
    grip[3]   grip point (between the jaw pads), world xyz
    block[3]  block centre, world xyz
    block_is_red, holding  (0/1)
    rel[3]    block - grip
Action (6), in [-1, 1]: ctrl += action_scale * action (joint targets, radians), clipped to joint ranges.
Episode return is 1 for a block in the correct bin, else 0, so mean return = success rate.
"""
from __future__ import annotations

import mujoco
import numpy as np

from armedit.envs.base import ArmEnv, compile_scene
from armedit.envs.ik import WaypointExpert
from armedit.robots.so100 import PROFILE
from armedit.task import DEFAULT_SEEDS
from armedit.tasks.base import TaskSpec
from armedit.tasks.so100 import parts
from armedit.tasks.so100.parts import BLOCK_HALF, add_bin, add_block, moves as _moves

MAX_STEPS = 300                 # 6 s at 50 Hz
BIN = {"left": np.array([0.18, -0.17]), "right": np.array([-0.18, -0.17])}
BIN_HALF, BIN_WALL = 0.06, 0.03
BLOCK_X, BLOCK_Y = (-0.08, 0.08), (-0.30, -0.19)
RED, BLUE = [0.85, 0.1, 0.1, 1], [0.1, 0.2, 0.85, 1]
OBS_NAMES = tuple(parts.ARM_OBS + ["grip_x", "grip_y", "grip_z", "block_x", "block_y", "block_z", "block_is_red",
                                   "holding", "rel_x", "rel_y", "rel_z"])
ACTIONS = PROFILE.sim_joints


def add_sort_objects(spec: mujoco.MjSpec) -> None:
    add_block(spec, "block", pos=(0, -0.25, BLOCK_HALF), rgba=RED)
    for name, c in BIN.items():
        rgba = [0.8, 0.3, 0.3, 0.6] if name == "left" else [0.3, 0.3, 0.8, 0.6]
        add_bin(spec, name, c, BIN_HALF, BIN_WALL, rgba)


def build_model():
    return compile_scene(PROFILE, add_sort_objects, "block")


class SortEnv(ArmEnv):
    max_steps = MAX_STEPS
    obs_names = OBS_NAMES

    def __init__(self, red_prob=0.5, render_mode=None, robot=PROFILE):
        self.red_prob = red_prob
        super().__init__(robot, render_mode)
        self.block_body = self.object_body
        self.block_qadr = self.m.jnt_qposadr[self.m.joint("block_free").id]
        self.block_vadr = self.m.jnt_dofadr[self.m.joint("block_free").id]
        self.geom_block = self.m.geom("block_geom").id
        self.is_red = False

    def add_objects(self, spec):
        add_sort_objects(spec)

    # ------------------------------------------------------------ helpers
    def block(self):
        return self.d.xpos[self.block_body].copy()

    def target_bin(self):
        return "left" if self.is_red else "right"

    def in_bin(self, name, pos=None):
        p = self.block() if pos is None else pos
        c = BIN[name]
        return bool(abs(p[0] - c[0]) < BIN_HALF and abs(p[1] - c[1]) < BIN_HALF and p[2] < BIN_WALL + 0.01)

    def observe(self):
        g, b = self.grip(), self.block()
        return np.concatenate([self.d.qpos[:6], self.d.ctrl[:6], g, b,
                               [float(self.is_red), float(self.holding())], b - g]).astype(np.float32)

    obs = observe       # old name

    # ------------------------------------------------------------ task hooks
    def reset_task(self, rng):
        opt = self.options
        self.is_red = bool(rng.random() < self.red_prob) if "red" not in opt else bool(opt["red"])
        self.reset_arm(rng)
        bx, by = rng.uniform(*BLOCK_X), rng.uniform(*BLOCK_Y)
        yaw = rng.uniform(-0.4, 0.4)
        parts.set_free_pose(self.d, self.block_qadr, [bx, by, BLOCK_HALF], yaw)
        self.m.geom_rgba[self.geom_block] = RED if self.is_red else BLUE

    def task_step(self):
        right_bin, wrong_bin = self.in_bin(self.target_bin()), self.in_bin("right" if self.is_red else "left")
        settled = not self.holding() and np.linalg.norm(self.d.qvel[self.block_vadr:self.block_vadr + 3]) < 0.02
        # reward only for bookkeeping (the expert is scripted): 1 for the right bin at the end
        term, outcome = False, None
        if settled and right_bin:
            term, outcome = True, "success"
        elif settled and wrong_bin:
            term, outcome = True, "wrong_bin"
        elif settled and self.ever_held and not (right_bin or wrong_bin):
            term, outcome = True, "dropped"
        reward = 1.0 if outcome == "success" else 0.0
        return reward, term, {"outcome": outcome}


# ---------------------------------------------------------------- scripted expert


class SortExpert(WaypointExpert):
    """Pure function of the observation: picks a Cartesian waypoint from the situation, solves IK for
    it (position + fingers pointing down), and returns the clipped joint-target step toward it."""

    PRE_Z, GRASP_DZ, CARRY_Z, DROP_Z = 0.07, 0.004, 0.10, 0.08

    def __init__(self):
        super().__init__(build_model(), PROFILE.home, PROFILE.action_scale)

    def phase(self, o):
        g, b, red, hold = o[12:15], o[15:18], o[18] > 0.5, o[19] > 0.5
        target = BIN["left" if red else "right"]
        in_any_bin = any(abs(b[0] - c[0]) < BIN_HALF and abs(b[1] - c[1]) < BIN_HALF for c in BIN.values())
        if hold:
            above_bin = np.linalg.norm(g[:2] - target) < 0.02
            return "release" if above_bin and g[2] < self.DROP_Z + 0.03 else "carry"
        if in_any_bin and b[2] < BIN_WALL + 0.02:
            return "home"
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

    def waypoint(self, o):
        g, b, red = o[12:15], o[15:18], o[18] > 0.5
        target = BIN["left" if red else "right"]
        ph = self.phase(o)
        jaw_open, jaw_closed = PROFILE.jaw["open"], PROFILE.jaw["closed"]
        jaw = jaw_open
        if ph == "approach":
            p = np.array([b[0], b[1], self.PRE_Z])
        elif ph == "rise":
            p = np.array([g[0], g[1], self.PRE_Z])
        elif ph == "align":
            p = np.array([b[0], b[1], g[2]])
        elif ph == "descend":
            p = np.array([b[0], b[1], b[2] + self.GRASP_DZ])
        elif ph == "close":
            p, jaw = np.array([b[0], b[1], b[2] + self.GRASP_DZ]), jaw_closed
        elif ph == "carry":
            jaw = jaw_closed
            far = np.linalg.norm(g[:2] - target) > 0.02
            if far and g[2] < self.CARRY_Z - 0.02:
                p = np.array([g[0], g[1], self.CARRY_Z])
            else:
                p = np.array([target[0], target[1], self.CARRY_Z if far else self.DROP_Z])
        elif ph == "release":
            p, jaw = np.array([target[0], target[1], self.DROP_Z]), jaw_open
        else:   # home
            p = None
        return ph, p, jaw


# ---------------------------------------------------------------- task record (variables, metrics)

DESCRIPTION = ("An SO-100 robot arm picks up a block from the table and drops it into a bin by color: "
               "red blocks go in the left bin, blue blocks in the right bin. It reaches over the block, "
               "lowers with the gripper pointing down, closes the jaw, lifts, carries the block over the "
               "bin, opens the jaw, and returns to its home pose.")

SUCCESS_RETURN = 0.5          # return is 1 (correct bin) or 0; "damaging" = success rate below 50%

_i = parts.index(OBS_NAMES)
_col = lambda name: parts.col(_i, name)  # noqa: E731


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


METRICS = {
    "base_turn_left": lambda a: float(_moves(a)[:, 0].mean()),       # mean base rotation command (+ = toward +x, the left bin)
    "jaw_activity": parts.jaw_activity,
    "arm_effort": parts.arm_effort,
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


def outcome(last_reward, terminated, truncated, info):
    return info.get("outcome") or ("timeout" if truncated else "terminated")


SORT = TaskSpec(
    robot="so100",
    name="sort",
    description=DESCRIPTION,
    make_env=SortEnv,
    make_expert=SortExpert,
    inputs=OBS_NAMES,
    actions=tuple(ACTIONS),
    variables=VARIABLES,
    metrics=METRICS,
    outcome=outcome,
    success_return=SUCCESS_RETURN,
    # more validation episodes so each colour has enough (about half the blocks are red)
    seeds={**DEFAULT_SEEDS, "val_rollouts": range(100, 160)},
    default_model="so100_sort_bc.pt",
    hardware={"block_zone": {"x": BLOCK_X, "y": BLOCK_Y, "half": BLOCK_HALF},
              "bins": {k: tuple(float(x) for x in v) for k, v in BIN.items()},
              "bin_half": BIN_HALF, "bin_wall": BIN_WALL},
)
