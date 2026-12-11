"""SO-100 transport over a wall in MuJoCo: pick up the block on the robot's right, carry it over a wall
that runs straight out from the robot, and set it down on the target pad on the robot's left.

Env:  So100TransportEnv (gymnasium). State observation with perception noise, delta joint-target
      actions, grasp assist and gravity compensation (same arm setup as so100_sort.py).
Expert: TransportExpert, a pure function of the (noise-free) observation, reusing the sorting expert's IK.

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
Action (6), in [-1, 1]: ctrl += ACTION_SCALE * action, clipped to joint ranges.

Clearance: while the block is carried across the wall, the expert keeps the block's bottom CLEARANCE
above the wall's top. env.clearance() reports the lowest block-bottom height above the wall top seen
while the block was over the wall (None until it crosses).

Outcomes: success (block resting on the pad), hit_wall (the block or the arm touched the wall),
timeout. A dropped block is picked up again by the expert, so it shows up as a timeout at worst.
"""

import gymnasium as gym
import mujoco
import numpy as np

from so100_sort import (ACTION_SCALE, BLOCK_HALF, FRAME_SKIP, GRASP_JAW, GRASP_RADIUS, HOME, JAW_CLOSED,
                        JAW_OPEN, RELEASE_JAW, SCENE, ScriptedExpert)

MAX_STEPS = 350
WALL_H, WALL_T = 0.04, 0.01            # wall height and thickness (m)
WALL_Y = (-0.34, -0.13)                # the wall runs from here to here along y, at x = 0
CLEARANCE = 0.03                       # block bottom above the wall top while crossing (expert)
PAD_HALF = 0.03                        # target pad half-size
NOISE_STD = 0.003                      # perception noise per axis per step (m)
BLOCK_X, BLOCK_Y = (-0.12, -0.05), (-0.28, -0.19)
PAD_X, PAD_Y = (0.06, 0.12), (-0.27, -0.20)
OBS_NAMES = (["q_rot", "q_pitch", "q_elbow", "q_wpitch", "q_wroll", "q_jaw"] +
             ["c_rot", "c_pitch", "c_elbow", "c_wpitch", "c_wroll", "c_jaw"] +
             ["grip_x", "grip_y", "grip_z", "block_x", "block_y", "block_z", "target_x", "target_y", "target_z",
              "holding", "rel_x", "rel_y", "rel_z", "to_target_x", "to_target_y", "to_target_z"])
ACTIONS = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"]


def build_model():
    spec = mujoco.MjSpec.from_file(str(SCENE))
    jaw = spec.body("Fixed_Jaw")
    jaw.add_site(name="grip", pos=[-0.0080, -0.0914, 0.0], size=[0.004, 0, 0], rgba=[0, 1, 0, 0.5])
    jaw.add_site(name="finger_tip", pos=[-0.0080, -0.12, 0.0], size=[0.003, 0, 0], rgba=[0, 0, 1, 0.5])
    wb = spec.worldbody
    blk = wb.add_body(name="block", pos=[-0.08, -0.24, BLOCK_HALF])
    blk.add_freejoint(name="block_free")
    blk.add_geom(name="block_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[BLOCK_HALF] * 3, mass=0.03,
                 rgba=[0.85, 0.1, 0.1, 1], friction=[1, 0.005, 0.0001])
    wall = wb.add_body(name="wall", pos=[0, (WALL_Y[0] + WALL_Y[1]) / 2, WALL_H / 2])
    wall.add_geom(name="wall_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[WALL_T / 2, (WALL_Y[1] - WALL_Y[0]) / 2, WALL_H / 2], rgba=[0.6, 0.6, 0.6, 1])
    pad = wb.add_body(name="pad", pos=[0.09, -0.24, 0.0])
    pad.add_geom(name="pad_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[PAD_HALF, PAD_HALF, 0.001],
                 rgba=[0.2, 0.75, 0.3, 0.7], contype=0, conaffinity=0)
    spec.add_equality(name="grasp", type=mujoco.mjtEq.mjEQ_WELD, name1="Fixed_Jaw", name2="block",
                      objtype=mujoco.mjtObj.mjOBJ_BODY, active=False)
    return spec.compile()


class So100TransportEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, noise_std=NOISE_STD, render_mode=None):
        self.m = build_model()
        self.d = mujoco.MjData(self.m)
        self.noise_std = noise_std
        self.render_mode = render_mode
        self.lo, self.hi = self.m.jnt_range[:6, 0].copy(), self.m.jnt_range[:6, 1].copy()
        self.grip_site = self.m.site("grip").id
        self.block_body = self.m.body("block").id
        self.pad_body = self.m.body("pad").id
        self.jaw_body = self.m.body("Fixed_Jaw").id
        self.wall_geom = self.m.geom("wall_geom").id
        self.floor_geom = self.m.geom("floor").id
        self.eq = self.m.equality("grasp").id
        self.block_qadr = self.m.jnt_qposadr[self.m.joint("block_free").id]
        self.block_vadr = self.m.jnt_dofadr[self.m.joint("block_free").id]
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (len(OBS_NAMES),), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (6,), np.float32)
        self._noise = np.zeros(6)

    # ------------------------------------------------------------ helpers
    def grip(self):
        return self.d.site_xpos[self.grip_site].copy()

    def block(self):
        return self.d.xpos[self.block_body].copy()

    def target(self):
        return self.m.body_pos[self.pad_body].copy() * np.array([1, 1, 0])

    def holding(self):
        return bool(self.d.eq_active[self.eq])

    def _obs(self, noise):
        g, b, t = self.grip(), self.block() + noise[:3], self.target() + noise[3:]
        return np.concatenate([self.d.qpos[:6], self.d.ctrl[:6], g, b, t, [float(self.holding())],
                               b - g, b - t]).astype(np.float32)

    def obs(self):
        return self._obs(self._noise)

    def clean_obs(self):
        return self._obs(np.zeros(6))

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

    def _attach(self):
        jp, jq = self.d.xpos[self.jaw_body], self.d.xquat[self.jaw_body]
        bp, bq = self.d.xpos[self.block_body], self.d.xquat[self.block_body]
        inv = np.zeros(4); mujoco.mju_negQuat(inv, jq)
        rel = np.zeros(3); mujoco.mju_rotVecQuat(rel, bp - jp, inv)
        rq = np.zeros(4); mujoco.mju_mulQuat(rq, inv, bq)
        self.m.eq_data[self.eq, :] = 0
        self.m.eq_data[self.eq, 3:6] = rel
        self.m.eq_data[self.eq, 6:10] = rq
        self.m.eq_data[self.eq, 10] = 1.0
        self.d.eq_active[self.eq] = 1

    # ------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        mujoco.mj_resetData(self.m, self.d)
        q = HOME + rng.uniform(-0.05, 0.05, 6)
        q[5] = JAW_OPEN
        self.d.qpos[:6] = q
        self.d.ctrl[:6] = q
        bx, by = rng.uniform(*BLOCK_X), rng.uniform(*BLOCK_Y)
        yaw = rng.uniform(-0.4, 0.4)
        self.d.qpos[self.block_qadr:self.block_qadr + 3] = [bx, by, BLOCK_HALF]
        self.d.qpos[self.block_qadr + 3:self.block_qadr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.m.body_pos[self.pad_body] = [rng.uniform(*PAD_X), rng.uniform(*PAD_Y), 0.0]
        self.d.eq_active[self.eq] = 0
        mujoco.mj_forward(self.m, self.d)
        self.t, self.ever_held, self._clear = 0, False, None
        self._noise = rng.normal(0, self.noise_std, 6) if self.noise_std else np.zeros(6)
        return self.obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
        self.d.ctrl[:6] = np.clip(self.d.ctrl[:6] + ACTION_SCALE * a, self.lo, self.hi)
        hit = False
        for _ in range(FRAME_SKIP):
            self.d.qfrc_applied[:6] = self.d.qfrc_bias[:6]          # gravity compensation (see so100_sort)
            mujoco.mj_step(self.m, self.d)
            hit = hit or self.touched_wall()
        jaw, jaw_cmd = self.d.qpos[5], self.d.ctrl[5]
        if not self.holding() and jaw_cmd < GRASP_JAW and jaw < 0.45 and \
                np.linalg.norm(self.block() - self.grip()) < GRASP_RADIUS:
            self._attach()
            self.ever_held = True
        elif self.holding() and jaw > RELEASE_JAW:
            self.d.eq_active[self.eq] = 0
        b = self.block()
        if abs(b[0]) < WALL_T / 2 + BLOCK_HALF and WALL_Y[0] < b[1] < WALL_Y[1]:      # block over the wall
            gap = b[2] - BLOCK_HALF - WALL_H
            self._clear = gap if self._clear is None else min(self._clear, gap)
        self.t += 1
        self._noise = self.np_random.normal(0, self.noise_std, 6) if self.noise_std else np.zeros(6)
        settled = not self.holding() and np.linalg.norm(self.d.qvel[self.block_vadr:self.block_vadr + 6]) < 0.02
        term, outcome = False, None
        if hit:
            term, outcome = True, "hit_wall"
        elif settled and self.on_pad() and self.grip()[2] > WALL_H + 0.03:
            term, outcome = True, "success"
        trunc = self.t >= MAX_STEPS and not term
        if trunc:
            outcome = "timeout"
        reward = 1.0 if outcome == "success" else 0.0
        return self.obs(), reward, term, trunc, {"outcome": outcome, "clearance": self._clear}


# ---------------------------------------------------------------- scripted expert

class TransportExpert(ScriptedExpert):
    """Reuses the sorting expert's IK. Phases: approach / rise / align / descend / close on the block;
    lift to carry height; travel at carry height (block bottom CLEARANCE above the wall top) to above the
    pad; lower; release; back away and fold. A pure function of the clean observation."""

    PRE_Z, GRASP_DZ = 0.07, 0.004
    CARRY_Z = WALL_H + CLEARANCE + BLOCK_HALF + 0.005  # grip height while carrying (the held block hangs ~5 mm below the grip)
    PLACE_Z = BLOCK_HALF + 0.006                       # release height (block bottom 6 mm above the table)

    def __init__(self):
        super().__init__()
        self.m = build_model()
        self.d = mujoco.MjData(self.m)
        self.site = self.m.site("grip").id
        self.tip = self.m.site("finger_tip").id

    @staticmethod
    def _parts(o):
        return o[12:15], o[15:18], o[18:21], o[21] > 0.5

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
        xy = np.linalg.norm(g[:2] - b[:2])
        if g[2] > self.PRE_Z - 0.015:
            return "approach" if xy > 0.01 else "descend"
        if xy > 0.03:
            return "rise"
        if xy > 0.008:
            return "align"
        if g[2] > b[2] + self.GRASP_DZ + 0.006:
            return "descend"
        return "close"

    def waypoint(self, o):
        g, b, t, hold = self._parts(o)
        ph = self.phase(o)
        jaw = JAW_OPEN
        if ph == "approach":
            p = np.array([b[0], b[1], self.PRE_Z])
        elif ph == "rise":
            p = np.array([g[0], g[1], self.PRE_Z])
        elif ph == "align":
            p = np.array([b[0], b[1], g[2]])
        elif ph in ("descend", "close"):
            p = np.array([b[0], b[1], b[2] + self.GRASP_DZ])
            jaw = JAW_CLOSED if ph == "close" else JAW_OPEN
        elif ph == "carry":
            jaw = JAW_CLOSED
            # lift straight up to carry height first, then travel over the wall at that height
            p = np.array([g[0], g[1], self.CARRY_Z]) if g[2] < self.CARRY_Z - 0.01 else np.array([t[0], t[1], self.CARRY_Z])
        elif ph == "lower":
            p, jaw = np.array([t[0], t[1], self.PLACE_Z]), JAW_CLOSED
        elif ph == "release":
            p, jaw = (np.array([t[0], t[1], self.PLACE_Z]) if hold else g.copy()), JAW_OPEN
        else:      # home: back away upward, then fold
            p = None if g[2] > WALL_H + 0.05 else np.array([g[0], g[1], WALL_H + 0.07])
        return ph, p, jaw

    def act(self, o):
        q, ctrl, g = o[0:6], o[6:12], o[12:15]
        ph, p, jaw = self.waypoint(o)
        tgt = HOME.copy() if p is None else self.goal_q(p, w_down=0.3 if ph == "carry" else 1.0)
        if p is not None:
            tgt[4] = 0.0
        tgt[5] = jaw if p is not None else HOME[5]
        a = (tgt - ctrl) / ACTION_SCALE
        return np.clip(a, -1, 1).astype(np.float32)
