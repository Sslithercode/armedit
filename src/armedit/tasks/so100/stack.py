"""SO-100 stacking in MuJoCo: pick up the red block and stack it on the blue base block.

Env:  StackEnv (PerceivedEnv / ArmEnv). State observation with perception noise, delta joint-target
      actions, grasp assist and gravity compensation (same arm setup as the sort task).
Expert: StackExpert, a pure function of the (noise-free) observation, sharing the sort expert's IK and pick-up.
Policy: ReLU MLP (28 -> 256 -> 256 -> 6, tanh output) trained by copying the expert.

Observation (28):
    qpos[6]   joint angles: Rotation, Pitch, Elbow, Wrist_Pitch, Wrist_Roll, Jaw
    ctrl[6]   current joint targets
    grip[3]   grip point, world xyz (from the joint encoders: exact)
    block[3]  red block centre, world xyz        (perceived: noisy)
    base[3]   blue base block centre, world xyz   (perceived: noisy)
    holding   0/1
    rel[3]    block - grip                       (from the perceived block)
    over[3]   block - base top                   (from the perceived blocks: where the block is relative to
                                                  the spot it should be placed, base centre + stacking height)
Action (6), in [-1, 1]: ctrl += action_scale * action, clipped to joint ranges.

Perception noise: block and base positions in the observation get Gaussian noise, NOISE_STD per axis,
fresh every step, as a camera/tag tracker would give. Joint angles and the grip point come from encoders
and are exact. env.clean_obs() is the same observation without noise (the scripted expert uses it).

Outcomes: success (block resting on top of the base, base upright), toppled (base knocked over or
pushed more than 2 cm), timeout. A block that falls off is picked up again by the expert, so a failed
placement shows up as a timeout unless it knocks the base over.
"""
from __future__ import annotations

import mujoco
import numpy as np

from armedit.envs.base import compile_scene
from armedit.robots.so100 import PROFILE
from armedit.task import DEFAULT_SEEDS
from armedit.tasks.base import TaskSpec
from armedit.tasks.so100 import parts
from armedit.tasks.so100.parts import BLOCK_HALF, JAW_CLOSED, JAW_OPEN, NOISE_STD, add_block

MAX_STEPS = 350
BASE_HALF = 0.02                       # 4 cm base cube: a little room for placement offsets
AREA_X, AREA_Y = (-0.11, 0.11), (-0.28, -0.19)   # inside full reach: at full stretch the fingers tilt
MIN_SEP = 0.075                        # block and base start at least this far apart (xy)
STACK_Z = BASE_HALF * 2 + BLOCK_HALF   # block centre height when stacked (base resting on the table)
OBS_NAMES = tuple(parts.ARM_OBS + ["grip_x", "grip_y", "grip_z", "block_x", "block_y", "block_z",
                                   "base_x", "base_y", "base_z", "holding", "rel_x", "rel_y", "rel_z",
                                   "over_x", "over_y", "over_z"])
ACTIONS = PROFILE.sim_joints


def add_stack_objects(spec: mujoco.MjSpec) -> None:
    add_block(spec, "block", pos=(0, -0.25, BLOCK_HALF), rgba=(0.85, 0.1, 0.1, 1))
    add_block(spec, "base", pos=(0.05, -0.25, BASE_HALF), half=BASE_HALF, mass=0.12, rgba=(0.1, 0.2, 0.85, 1))


def build_model():
    return compile_scene(PROFILE, add_stack_objects, "block")


class StackEnv(parts.PerceivedEnv):
    max_steps = MAX_STEPS
    obs_names = OBS_NAMES
    grasp_object = "block"

    def __init__(self, noise_std=NOISE_STD, render_mode=None, robot=PROFILE):
        super().__init__(robot, render_mode, noise_std)
        self.block_body = self.object_body
        self.base_body = self.m.body("base").id
        self.block_qadr = self.m.jnt_qposadr[self.m.joint("block_free").id]
        self.block_vadr = self.m.jnt_dofadr[self.m.joint("block_free").id]
        self.base_qadr = self.m.jnt_qposadr[self.m.joint("base_free").id]
        self.base_vadr = self.m.jnt_dofadr[self.m.joint("base_free").id]

    def add_objects(self, spec):
        add_stack_objects(spec)

    # ------------------------------------------------------------ helpers
    def block(self):
        return self.d.xpos[self.block_body].copy()

    def base(self):
        return self.d.xpos[self.base_body].copy()

    def _obs(self, noise):
        g, b, s = self.grip(), self.block() + noise[:3], self.base() + noise[3:]
        top = s + np.array([0, 0, STACK_Z - BASE_HALF])       # where the block centre goes when stacked
        return np.concatenate([self.d.qpos[:6], self.d.ctrl[:6], g, b, s, [float(self.holding())],
                               b - g, b - top]).astype(np.float32)

    def placement(self):
        """Block centre relative to the base centre (xy), and height above the stacked height."""
        b, s = self.block(), self.base()
        return np.array([b[0] - s[0], b[1] - s[1], b[2] - (s[2] + STACK_Z - BASE_HALF)])

    def stacked(self):
        dx, dy, dz = self.placement()
        return bool(abs(dx) < BASE_HALF and abs(dy) < BASE_HALF and abs(dz) < 0.006)

    def base_upright(self):
        s = self.base()
        moved = np.linalg.norm(s[:2] - self.base_start[:2])
        up = self.d.xmat[self.base_body].reshape(3, 3)[:, 2]             # the base's own z axis, in world
        tilt = float(np.arccos(np.clip(up[2], -1.0, 1.0)))               # 0 when upright, whatever its yaw
        return bool(abs(s[2] - BASE_HALF) < 0.004 and moved < 0.02 and tilt < 0.3)

    # ------------------------------------------------------------ task hooks
    def reset_task(self, rng):
        self.reset_arm(rng)
        while True:
            b = np.array([rng.uniform(*AREA_X), rng.uniform(*AREA_Y)])
            s = np.array([rng.uniform(*AREA_X), rng.uniform(*AREA_Y)])
            if np.linalg.norm(b - s) >= MIN_SEP:
                break
        for adr, xy, h in ((self.block_qadr, b, BLOCK_HALF), (self.base_qadr, s, BASE_HALF)):
            parts.set_free_pose(self.d, adr, [xy[0], xy[1], h], rng.uniform(-0.4, 0.4))
        self.draw_noise(rng)

    def reset(self, seed=None, options=None):
        o, info = super().reset(seed=seed, options=options)
        self.base_start = self.base()          # after mj_forward: where the base starts (for "pushed")
        return o, info

    def task_step(self):
        self.draw_noise(self.np_random)
        settled = not self.holding() and np.linalg.norm(self.d.qvel[self.block_vadr:self.block_vadr + 6]) < 0.02
        term, outcome = False, None
        if not self.base_upright():
            term, outcome = True, "toppled"
        elif settled and self.stacked() and self.grip()[2] > STACK_Z + 0.04:
            term, outcome = True, "success"         # stacked, and the gripper has backed away
        reward = 1.0 if outcome == "success" else 0.0
        return reward, term, {"outcome": outcome}


# ---------------------------------------------------------------- scripted expert


class StackExpert(parts.PickExpert):
    """Shares the sort expert's IK and pick-up. Phases: approach / rise / align / descend / close on the
    block, then carry over the base, lower, release, home. A pure function of the clean observation."""

    PRE_Z, GRASP_DZ, CARRY_Z = 0.07, 0.004, 0.11
    PLACE_GAP = 0.006            # release with the block's bottom this far above the base's top

    def __init__(self):
        super().__init__(build_model())

    _parts = staticmethod(parts.perceived_parts)

    def place_point(self, o):
        g, b, s, _ = self._parts(o)
        return np.array([s[0], s[1], s[2] - BASE_HALF + STACK_Z + self.PLACE_GAP])

    def phase(self, o):
        g, b, s, hold = self._parts(o)
        on_base = abs(b[0] - s[0]) < BASE_HALF and abs(b[1] - s[1]) < BASE_HALF and b[2] > s[2] + BASE_HALF
        if hold:
            pp = self.place_point(o)
            xy = np.linalg.norm(g[:2] - pp[:2])
            if xy > 0.01:
                return "carry"
            return "release" if g[2] < pp[2] + 0.004 else "lower"
        if on_base:
            # let go fully before backing away, or the fingers drag the block off the base
            return "home" if o[5] > JAW_OPEN - 0.1 else "release"
        return self.pick_phase(g, b)

    def waypoint(self, o):
        g, b, s, hold = self._parts(o)
        ph = self.phase(o)
        if ph == "carry":
            jaw = JAW_CLOSED
            pp = self.place_point(o)
            # lift first, then travel high over the base (never sweep through it)
            p = np.array([g[0], g[1], self.CARRY_Z]) if g[2] < self.CARRY_Z - 0.02 else np.array([pp[0], pp[1], self.CARRY_Z])
        elif ph == "lower":
            p, jaw = self.place_point(o), JAW_CLOSED
        elif ph == "release":
            # hold still where the gripper is while the jaw opens
            p, jaw = (self.place_point(o) if hold else g.copy()), JAW_OPEN
        elif ph == "home":      # back away upward, then fold (home pose, jaw included)
            p = None if g[2] > STACK_Z + 0.05 else np.array([g[0], g[1], STACK_Z + 0.08])
            jaw = JAW_OPEN if p is not None else self.home[5]
        else:
            p, jaw = self.pick_waypoint(ph, g, b)
        return ph, p, jaw


# ---------------------------------------------------------------- task record (variables, metrics)

DESCRIPTION = ("An SO-100 robot arm picks up a small red block from the table and stacks it on top of a larger "
               "blue base block. It reaches over the red block, lowers with the gripper pointing down, closes "
               "the jaw, lifts, carries the block over the base, lowers it onto the base's top, opens the jaw, "
               "backs away upward and returns to its home pose. Block positions come from noisy perception.")

SUCCESS_RETURN = 0.5          # return is 1 (stacked) or 0

_i = parts.index(OBS_NAMES)
_col = lambda name: parts.col(_i, name)  # noqa: E731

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

METRICS = {
    "jaw_activity": parts.jaw_activity,
    "arm_effort": parts.arm_effort,
}


def outcome(last_reward, terminated, truncated, info):
    return info.get("outcome") or ("timeout" if truncated else "terminated")


STACK = TaskSpec(
    robot="so100",
    name="stack",
    description=DESCRIPTION,
    make_env=StackEnv,
    make_expert=StackExpert,
    inputs=OBS_NAMES,
    actions=tuple(ACTIONS),
    variables=VARIABLES,
    metrics=METRICS,
    outcome=outcome,
    success_return=SUCCESS_RETURN,
    seeds=dict(DEFAULT_SEEDS),
    default_model="so100_stack_bc.pt",
)
