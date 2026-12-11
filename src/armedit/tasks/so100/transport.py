"""SO-100 transport over a wall in MuJoCo: pick up the block on the robot's right, carry it over a wall
that runs straight out from the robot, and set it down on the target pad on the robot's left.

Env:  TransportEnv (PerceivedEnv / ArmEnv). State observation with perception noise, delta joint-target
      actions, grasp assist and gravity compensation (same arm setup as the sort task).
Expert: TransportExpert, a pure function of the (noise-free) observation, sharing the sort expert's IK and pick-up.
Policy: ReLU MLP (28 -> 256 -> 256 -> 6, tanh output) trained by copying the expert.

Layout (the robot sits at the origin and faces -y; its left is +x):
    wall     a fixed box along y at x = 0, from y = WALL_Y[0] to WALL_Y[1], WALL_H tall, WALL_T thick
    block    starts on the right side (x < 0)
    target   a flat pad on the left side (x > 0), where the block must end up

Observation (28):
    qpos[6], ctrl[6]   joint angles and joint targets
    grip[3]            grip point, world xyz (exact, from the encoders)
    block[3]           block centre (perceived: noisy)
    target[3]          target pad centre on the table (perceived: noisy)
    holding            0/1
    rel[3]             block - grip
    to_target[3]       block - target
Action (6), in [-1, 1]: ctrl += action_scale * action, clipped to joint ranges.

Clearance: while the block is carried across the wall, the expert keeps the block's bottom CLEARANCE
above the wall's top. env.clearance() reports the lowest block-bottom height above the wall top seen
while the block was over the wall (None until it crosses).

Outcomes: success (block resting on the pad), hit_wall (the block or the arm touched the wall),
timeout. A dropped block is picked up again by the expert, so it shows up as a timeout at worst.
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
WALL_H, WALL_T = 0.04, 0.01            # wall height and thickness (m)
WALL_Y = (-0.34, -0.13)                # the wall runs from here to here along y, at x = 0
CLEARANCE = 0.03                       # block bottom above the wall top while crossing (expert)
PAD_HALF = 0.03                        # target pad half-size
BLOCK_X, BLOCK_Y = (-0.12, -0.05), (-0.28, -0.19)
PAD_X, PAD_Y = (0.06, 0.12), (-0.27, -0.20)
OBS_NAMES = tuple(parts.ARM_OBS + ["grip_x", "grip_y", "grip_z", "block_x", "block_y", "block_z",
                                   "target_x", "target_y", "target_z", "holding", "rel_x", "rel_y", "rel_z",
                                   "to_target_x", "to_target_y", "to_target_z"])
ACTIONS = PROFILE.sim_joints


def add_transport_objects(spec: mujoco.MjSpec) -> None:
    add_block(spec, "block", pos=(-0.08, -0.24, BLOCK_HALF), rgba=(0.85, 0.1, 0.1, 1))
    wb = spec.worldbody
    wall = wb.add_body(name="wall", pos=[0, (WALL_Y[0] + WALL_Y[1]) / 2, WALL_H / 2])
    wall.add_geom(name="wall_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[WALL_T / 2, (WALL_Y[1] - WALL_Y[0]) / 2, WALL_H / 2], rgba=[0.6, 0.6, 0.6, 1])
    pad = wb.add_body(name="pad", pos=[0.09, -0.24, 0.0])
    pad.add_geom(name="pad_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[PAD_HALF, PAD_HALF, 0.001],
                 rgba=[0.2, 0.75, 0.3, 0.7], contype=0, conaffinity=0)


def build_model():
    return compile_scene(PROFILE, add_transport_objects, "block")


class TransportEnv(parts.PerceivedEnv):
    max_steps = MAX_STEPS
    obs_names = OBS_NAMES
    grasp_object = "block"

    def __init__(self, noise_std=NOISE_STD, render_mode=None, robot=PROFILE):
        super().__init__(robot, render_mode, noise_std)
        self.block_body = self.object_body
        self.pad_body = self.m.body("pad").id
        self.wall_geom = self.m.geom("wall_geom").id
        self.floor_geom = self.m.geom("floor").id
        self.block_qadr = self.m.jnt_qposadr[self.m.joint("block_free").id]
        self.block_vadr = self.m.jnt_dofadr[self.m.joint("block_free").id]
        self._clear = None
        self._hit = False

    def add_objects(self, spec):
        add_transport_objects(spec)

    # ------------------------------------------------------------ helpers
    def block(self):
        return self.d.xpos[self.block_body].copy()

    def target(self):
        return self.m.body_pos[self.pad_body].copy() * np.array([1, 1, 0])

    def _obs(self, noise):
        g, b, t = self.grip(), self.block() + noise[:3], self.target() + noise[3:]
        return np.concatenate([self.d.qpos[:6], self.d.ctrl[:6], g, b, t, [float(self.holding())],
                               b - g, b - t]).astype(np.float32)

    def on_pad(self):
        b, t = self.block(), self.target()
        return bool(abs(b[0] - t[0]) < PAD_HALF and abs(b[1] - t[1]) < PAD_HALF and b[2] < BLOCK_HALF + 0.004)

    def placement(self):
        b, t = self.block(), self.target()
        return np.array([b[0] - t[0], b[1] - t[1]])

    def clearance(self):
        return self._clear

    def touched_wall(self):
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if self.wall_geom in (c.geom1, c.geom2) and self.floor_geom not in (c.geom1, c.geom2):
                return True
        return False

    # ------------------------------------------------------------ task hooks
    def reset_task(self, rng):
        self.reset_arm(rng)
        bx, by = rng.uniform(*BLOCK_X), rng.uniform(*BLOCK_Y)
        parts.set_free_pose(self.d, self.block_qadr, [bx, by, BLOCK_HALF], rng.uniform(-0.4, 0.4))
        self.m.body_pos[self.pad_body] = [rng.uniform(*PAD_X), rng.uniform(*PAD_Y), 0.0]
        self._clear, self._hit = None, False
        self.draw_noise(rng)

    def substep(self):
        self._hit = self._hit or self.touched_wall()

    def task_step(self):
        hit, self._hit = self._hit, False
        b = self.block()
        if abs(b[0]) < WALL_T / 2 + BLOCK_HALF and WALL_Y[0] < b[1] < WALL_Y[1]:      # block over the wall
            gap = b[2] - BLOCK_HALF - WALL_H
            self._clear = gap if self._clear is None else min(self._clear, gap)
        self.draw_noise(self.np_random)
        settled = not self.holding() and np.linalg.norm(self.d.qvel[self.block_vadr:self.block_vadr + 6]) < 0.02
        term, outcome = False, None
        if hit:
            term, outcome = True, "hit_wall"
        elif settled and self.on_pad() and self.grip()[2] > WALL_H + 0.03:
            term, outcome = True, "success"
        reward = 1.0 if outcome == "success" else 0.0
        return reward, term, {"outcome": outcome, "clearance": self._clear}


# ---------------------------------------------------------------- scripted expert


class TransportExpert(parts.PickExpert):
    """Shares the sort expert's IK and pick-up. Phases: approach / rise / align / descend / close on the
    block; lift to carry height; travel at carry height (block bottom CLEARANCE above the wall top) to
    above the pad; lower; release; back away and fold. A pure function of the clean observation."""

    PRE_Z, GRASP_DZ = 0.07, 0.004
    CARRY_Z = WALL_H + CLEARANCE + BLOCK_HALF + 0.005  # grip height while carrying (the held block hangs ~5 mm below the grip)
    PLACE_Z = BLOCK_HALF + 0.006                       # release height (block bottom 6 mm above the table)

    def __init__(self):
        super().__init__(build_model())

    _parts = staticmethod(parts.perceived_parts)

    def phase(self, o):
        g, b, t, hold = self._parts(o)
        on_pad = abs(b[0] - t[0]) < PAD_HALF and abs(b[1] - t[1]) < PAD_HALF and b[2] < BLOCK_HALF + 0.01
        if hold:
            xy = np.linalg.norm(g[:2] - t[:2])
            if xy > 0.01:
                return "carry"
            return "release" if g[2] < self.PLACE_Z + 0.004 else "lower"
        if on_pad:
            return "home" if o[5] > JAW_OPEN - 0.1 else "release"
        return self.pick_phase(g, b)

    def waypoint(self, o):
        g, b, t, hold = self._parts(o)
        ph = self.phase(o)
        if ph == "carry":
            jaw = JAW_CLOSED
            # lift straight up to carry height first, then travel over the wall at that height
            p = np.array([g[0], g[1], self.CARRY_Z]) if g[2] < self.CARRY_Z - 0.01 else np.array([t[0], t[1], self.CARRY_Z])
        elif ph == "lower":
            p, jaw = np.array([t[0], t[1], self.PLACE_Z]), JAW_CLOSED
        elif ph == "release":
            p, jaw = (np.array([t[0], t[1], self.PLACE_Z]) if hold else g.copy()), JAW_OPEN
        elif ph == "home":      # back away upward, then fold (home pose, jaw included)
            p = None if g[2] > WALL_H + 0.05 else np.array([g[0], g[1], WALL_H + 0.07])
            jaw = JAW_OPEN if p is not None else self.home[5]
        else:
            p, jaw = self.pick_waypoint(ph, g, b)
        return ph, p, jaw


# ---------------------------------------------------------------- task record (variables, metrics)

DESCRIPTION = ("An SO-100 robot arm picks up a red block on its right, lifts it, carries it over a 4 cm wall that "
               "runs straight out from the robot along the middle of the table, and sets it down on a green "
               "target pad on its left. It reaches over the block, lowers with the gripper pointing down, closes "
               "the jaw, lifts, carries the block across above the wall, lowers it onto the pad, opens the jaw, "
               "backs away upward and returns to its home pose. Block and pad positions come from noisy "
               "perception. The wall is fixed: x = 0, y from -0.34 to -0.13, 4 cm tall, 1 cm thick.")

SUCCESS_RETURN = 0.5          # return is 1 (block on the pad) or 0

_i = parts.index(OBS_NAMES)
_col = lambda name: parts.col(_i, name)  # noqa: E731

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

METRICS = {
    "jaw_activity": parts.jaw_activity,
    "arm_effort": parts.arm_effort,
}


def outcome(last_reward, terminated, truncated, info):
    return info.get("outcome") or ("timeout" if truncated else "terminated")


TRANSPORT = TaskSpec(
    robot="so100",
    name="transport",
    description=DESCRIPTION,
    make_env=TransportEnv,
    make_expert=TransportExpert,
    inputs=OBS_NAMES,
    actions=tuple(ACTIONS),
    variables=VARIABLES,
    metrics=METRICS,
    outcome=outcome,
    success_return=SUCCESS_RETURN,
    seeds=dict(DEFAULT_SEEDS),
    default_model="so100_transport_bc.pt",
)
