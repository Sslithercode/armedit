"""SO-100 stacking in MuJoCo: pick up the red block and stack it on the blue base block.

Env:  So100StackEnv (gymnasium). State observation with perception noise, delta joint-target actions,
      grasp assist and gravity compensation (same arm setup as so100_sort.py).
Expert: StackExpert, a pure function of the (noise-free) observation, reusing the sorting expert's IK.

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
Action (6), in [-1, 1]: ctrl += ACTION_SCALE * action, clipped to joint ranges.

Perception noise (the plan's "train with real-perception noise"): block and base positions in the
observation get Gaussian noise, NOISE_STD per axis, fresh every step, as a camera/tag tracker would
give. Joint angles and the grip point come from encoders and are exact. env.clean_obs() is the same
observation without noise (the scripted expert uses it).

Outcomes: success (block resting on top of the base, base upright), toppled (base knocked over or
pushed more than 2 cm), timeout. A block that falls off is picked up again by the expert, so a failed
placement shows up as a timeout unless it knocks the base over.
"""

import mujoco
import numpy as np

from so100_sort import (ACTION_SCALE, BLOCK_HALF, FRAME_SKIP, GRASP_JAW, GRASP_RADIUS, HOME, JAW_CLOSED,
                        JAW_OPEN, RELEASE_JAW, SCENE, ScriptedExpert)
import gymnasium as gym

MAX_STEPS = 350
BASE_HALF = 0.02                       # 4 cm base cube: a little room for placement offsets
NOISE_STD = 0.003                      # metres, per axis, per step
AREA_X, AREA_Y = (-0.11, 0.11), (-0.28, -0.19)   # inside full reach: at full stretch the fingers tilt
MIN_SEP = 0.075                        # block and base start at least this far apart (xy)
STACK_Z = BASE_HALF * 2 + BLOCK_HALF   # block centre height when stacked (base resting on the table)
OBS_NAMES = (["q_rot", "q_pitch", "q_elbow", "q_wpitch", "q_wroll", "q_jaw"] +
             ["c_rot", "c_pitch", "c_elbow", "c_wpitch", "c_wroll", "c_jaw"] +
             ["grip_x", "grip_y", "grip_z", "block_x", "block_y", "block_z", "base_x", "base_y", "base_z",
              "holding", "rel_x", "rel_y", "rel_z", "over_x", "over_y", "over_z"])
ACTIONS = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"]


def build_model():
    spec = mujoco.MjSpec.from_file(str(SCENE))
    jaw = spec.body("Fixed_Jaw")
    jaw.add_site(name="grip", pos=[-0.0080, -0.0914, 0.0], size=[0.004, 0, 0], rgba=[0, 1, 0, 0.5])
    jaw.add_site(name="finger_tip", pos=[-0.0080, -0.12, 0.0], size=[0.003, 0, 0], rgba=[0, 0, 1, 0.5])
    wb = spec.worldbody
    blk = wb.add_body(name="block", pos=[0, -0.25, BLOCK_HALF])
    blk.add_freejoint(name="block_free")
    blk.add_geom(name="block_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[BLOCK_HALF] * 3, mass=0.03,
                 rgba=[0.85, 0.1, 0.1, 1], friction=[1, 0.005, 0.0001])
    base = wb.add_body(name="base", pos=[0.05, -0.25, BASE_HALF])
    base.add_freejoint(name="base_free")
    base.add_geom(name="base_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[BASE_HALF] * 3, mass=0.12,
                  rgba=[0.1, 0.2, 0.85, 1], friction=[1, 0.005, 0.0001])
    spec.add_equality(name="grasp", type=mujoco.mjtEq.mjEQ_WELD, name1="Fixed_Jaw", name2="block",
                      objtype=mujoco.mjtObj.mjOBJ_BODY, active=False)
    return spec.compile()


class So100StackEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, noise_std=NOISE_STD, render_mode=None):
        self.m = build_model()
        self.d = mujoco.MjData(self.m)
        self.noise_std = noise_std
        self.render_mode = render_mode
        self.lo, self.hi = self.m.jnt_range[:6, 0].copy(), self.m.jnt_range[:6, 1].copy()
        self.grip_site = self.m.site("grip").id
        self.block_body = self.m.body("block").id
        self.base_body = self.m.body("base").id
        self.jaw_body = self.m.body("Fixed_Jaw").id
        self.eq = self.m.equality("grasp").id
        self.block_qadr = self.m.jnt_qposadr[self.m.joint("block_free").id]
        self.block_vadr = self.m.jnt_dofadr[self.m.joint("block_free").id]
        self.base_qadr = self.m.jnt_qposadr[self.m.joint("base_free").id]
        self.base_vadr = self.m.jnt_dofadr[self.m.joint("base_free").id]
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (len(OBS_NAMES),), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (6,), np.float32)
        self._noise = np.zeros(6)

    # ------------------------------------------------------------ helpers
    def grip(self):
        return self.d.site_xpos[self.grip_site].copy()

    def block(self):
        return self.d.xpos[self.block_body].copy()

    def base(self):
        return self.d.xpos[self.base_body].copy()

    def holding(self):
        return bool(self.d.eq_active[self.eq])

    def _obs(self, noise):
        g, b, s = self.grip(), self.block() + noise[:3], self.base() + noise[3:]
        top = s + np.array([0, 0, STACK_Z - BASE_HALF])       # where the block centre goes when stacked
        return np.concatenate([self.d.qpos[:6], self.d.ctrl[:6], g, b, s, [float(self.holding())],
                               b - g, b - top]).astype(np.float32)

    def obs(self):
        return self._obs(self._noise)

    def clean_obs(self):
        return self._obs(np.zeros(6))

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
        while True:
            b = np.array([rng.uniform(*AREA_X), rng.uniform(*AREA_Y)])
            s = np.array([rng.uniform(*AREA_X), rng.uniform(*AREA_Y)])
            if np.linalg.norm(b - s) >= MIN_SEP:
                break
        for adr, xy, h in ((self.block_qadr, b, BLOCK_HALF), (self.base_qadr, s, BASE_HALF)):
            yaw = rng.uniform(-0.4, 0.4)
            self.d.qpos[adr:adr + 3] = [xy[0], xy[1], h]
            self.d.qpos[adr + 3:adr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.d.eq_active[self.eq] = 0
        mujoco.mj_forward(self.m, self.d)
        self.base_start = self.base()
        self.t = 0
        self.ever_held = False
        self._noise = self.np_random.normal(0, self.noise_std, 6) if self.noise_std else np.zeros(6)
        return self.obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
        self.d.ctrl[:6] = np.clip(self.d.ctrl[:6] + ACTION_SCALE * a, self.lo, self.hi)
        for _ in range(FRAME_SKIP):
            self.d.qfrc_applied[:6] = self.d.qfrc_bias[:6]          # gravity compensation (see so100_sort)
            mujoco.mj_step(self.m, self.d)
        jaw, jaw_cmd = self.d.qpos[5], self.d.ctrl[5]
        if not self.holding() and jaw_cmd < GRASP_JAW and jaw < 0.45 and \
                np.linalg.norm(self.block() - self.grip()) < GRASP_RADIUS:
            self._attach()
            self.ever_held = True
        elif self.holding() and jaw > RELEASE_JAW:
            self.d.eq_active[self.eq] = 0
        self.t += 1
        self._noise = self.np_random.normal(0, self.noise_std, 6) if self.noise_std else np.zeros(6)
        settled = not self.holding() and np.linalg.norm(self.d.qvel[self.block_vadr:self.block_vadr + 6]) < 0.02
        term, outcome = False, None
        if not self.base_upright():
            term, outcome = True, "toppled"
        elif settled and self.stacked() and self.grip()[2] > STACK_Z + 0.04:
            term, outcome = True, "success"         # stacked, and the gripper has backed away
        trunc = self.t >= MAX_STEPS and not term
        if trunc:
            outcome = "timeout"
        reward = 1.0 if outcome == "success" else 0.0
        return self.obs(), reward, term, trunc, {"outcome": outcome}


# ---------------------------------------------------------------- scripted expert

class StackExpert(ScriptedExpert):
    """Reuses the sorting expert's IK (fingers-down, solved from a nominal pose). Phases: approach /
    rise / align / descend / close on the block, then carry over the base, lower, release, home.
    A pure function of the clean observation."""

    PRE_Z, GRASP_DZ, CARRY_Z = 0.07, 0.004, 0.11
    PLACE_GAP = 0.006            # release with the block's bottom this far above the base's top

    def __init__(self):
        super().__init__()
        self.m = build_model()                # same arm; stacking scene
        self.d = mujoco.MjData(self.m)
        self.site = self.m.site("grip").id
        self.tip = self.m.site("finger_tip").id

    @staticmethod
    def _parts(o):
        return o[12:15], o[15:18], o[18:21], o[21] > 0.5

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
        g, b, s, _ = self._parts(o)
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
            pp = self.place_point(o)
            # lift first, then travel high over the base (never sweep through it)
            p = np.array([g[0], g[1], self.CARRY_Z]) if g[2] < self.CARRY_Z - 0.02 else np.array([pp[0], pp[1], self.CARRY_Z])
        elif ph == "lower":
            p, jaw = self.place_point(o), JAW_CLOSED
        elif ph == "release":
            # hold still where the gripper is while the jaw opens
            p, jaw = (self.place_point(o) if self._parts(o)[3] else g.copy()), JAW_OPEN
        else:      # home: back away upward, then fold
            p = None if g[2] > STACK_Z + 0.05 else np.array([g[0], g[1], STACK_Z + 0.08])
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
