"""SO-100 color sorting in MuJoCo: pick up the block, put red blocks in the left bin and blue blocks
in the right bin (left/right as seen by the robot, which faces -y: its left is +x).

Env:  So100SortEnv (gymnasium). State observation, delta joint-target actions, grasp assist.
Expert: ScriptedExpert, a pure function of the observation (so a memoryless MLP can copy it).

Observation (23):
    qpos[6]   joint angles: Rotation, Pitch, Elbow, Wrist_Pitch, Wrist_Roll, Jaw
    ctrl[6]   current joint targets (the arm is position controlled; actions move these)
    grip[3]   grip point (between the jaw pads), world xyz
    block[3]  block centre, world xyz
    block_is_red, holding  (0/1)
    rel[3]    block - grip
Action (6), in [-1, 1]: ctrl += ACTION_SCALE * action (joint targets, radians), clipped to joint ranges.

Grasp assist: when the jaw is closed past GRASP_JAW and the block centre is within GRASP_RADIUS of the
grip point, the block is welded to the jaw; opening past RELEASE_JAW releases it. Friction grasping
is fragile in simulation and isn't what this project studies.
"""

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
from armedit.robots.so100 import PROFILE  # noqa: E402
SCENE = PROFILE.scene_xml

FRAME_SKIP = 10                 # 0.002 s physics -> 50 Hz control
MAX_STEPS = 300                 # 6 s
ACTION_SCALE = np.array([0.04, 0.04, 0.04, 0.04, 0.04, 0.12])
BLOCK_HALF = 0.0125
BIN = {"left": np.array([0.18, -0.17]), "right": np.array([-0.18, -0.17])}
BIN_HALF, BIN_WALL = 0.06, 0.03
BLOCK_X, BLOCK_Y = (-0.08, 0.08), (-0.30, -0.19)
GRASP_JAW, RELEASE_JAW, GRASP_RADIUS = 0.15, 0.6, 0.02
HOME = np.array([0.0, -1.6, 1.6, 1.2, 0.0, 0.8])     # arm folded up above the workspace, jaw open
JAW_OPEN, JAW_CLOSED = 0.9, -0.1
OBS_NAMES = (["q_rot", "q_pitch", "q_elbow", "q_wpitch", "q_wroll", "q_jaw"] +
             ["c_rot", "c_pitch", "c_elbow", "c_wpitch", "c_wroll", "c_jaw"] +
             ["grip_x", "grip_y", "grip_z", "block_x", "block_y", "block_z", "block_is_red", "holding",
              "rel_x", "rel_y", "rel_z"])
ACTIONS = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"]


def build_model():
    spec = mujoco.MjSpec.from_file(str(SCENE))
    jaw = spec.body("Fixed_Jaw")
    # grip point: midway between the second jaw pads with the jaw nearly closed (measured in Fixed_Jaw frame)
    jaw.add_site(name="grip", pos=[-0.0080, -0.0914, 0.0], size=[0.004, 0, 0], rgba=[0, 1, 0, 0.5])
    jaw.add_site(name="finger_tip", pos=[-0.0080, -0.12, 0.0], size=[0.003, 0, 0], rgba=[0, 0, 1, 0.5])
    wb = spec.worldbody
    blk = wb.add_body(name="block", pos=[0, -0.25, BLOCK_HALF])
    blk.add_freejoint(name="block_free")
    blk.add_geom(name="block_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[BLOCK_HALF] * 3, mass=0.03,
                 rgba=[0.85, 0.1, 0.1, 1], friction=[1, 0.005, 0.0001])
    for name, (cx, cy) in BIN.items():
        b = wb.add_body(name=f"bin_{name}", pos=[cx, cy, 0])
        rgba = [0.8, 0.3, 0.3, 0.6] if name == "left" else [0.3, 0.3, 0.8, 0.6]
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[BIN_HALF, BIN_HALF, 0.002], pos=[0, 0, 0.002], rgba=rgba)
        for sx, sy, hx, hy in [(1, 0, 0.003, BIN_HALF), (-1, 0, 0.003, BIN_HALF), (0, 1, BIN_HALF, 0.003), (0, -1, BIN_HALF, 0.003)]:
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, hy, BIN_WALL / 2],
                       pos=[sx * BIN_HALF, sy * BIN_HALF, BIN_WALL / 2], rgba=rgba)
    spec.add_equality(name="grasp", type=mujoco.mjtEq.mjEQ_WELD, name1="Fixed_Jaw", name2="block",
                      objtype=mujoco.mjtObj.mjOBJ_BODY, active=False)
    m = spec.compile()
    return m


class So100SortEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, red_prob=0.5, render_mode=None):
        self.m = build_model()
        self.d = mujoco.MjData(self.m)
        self.red_prob = red_prob
        self.render_mode = render_mode
        self._renderer = None
        self.lo, self.hi = self.m.jnt_range[:6, 0].copy(), self.m.jnt_range[:6, 1].copy()
        self.grip_site = self.m.site("grip").id
        self.tip_site = self.m.site("finger_tip").id
        self.block_body = self.m.body("block").id
        self.jaw_body = self.m.body("Fixed_Jaw").id
        self.eq = self.m.equality("grasp").id
        self.block_qadr = self.m.jnt_qposadr[self.m.joint("block_free").id]
        self.block_vadr = self.m.jnt_dofadr[self.m.joint("block_free").id]
        self.geom_block = self.m.geom("block_geom").id
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (len(OBS_NAMES),), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (6,), np.float32)

    # ------------------------------------------------------------ helpers
    def grip(self):
        return self.d.site_xpos[self.grip_site].copy()

    def block(self):
        return self.d.xpos[self.block_body].copy()

    def holding(self):
        return bool(self.d.eq_active[self.eq])

    def target_bin(self):
        return "left" if self.is_red else "right"

    def obs(self):
        g, b = self.grip(), self.block()
        return np.concatenate([self.d.qpos[:6], self.d.ctrl[:6], g, b,
                               [float(self.is_red), float(self.holding())], b - g]).astype(np.float32)

    def _attach(self):
        # weld at the current relative pose: data = [anchor(3), relpos(3), relquat(4), torquescale]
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

    def in_bin(self, name, pos=None):
        p = self.block() if pos is None else pos
        c = BIN[name]
        return bool(abs(p[0] - c[0]) < BIN_HALF and abs(p[1] - c[1]) < BIN_HALF and p[2] < BIN_WALL + 0.01)

    # ------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        mujoco.mj_resetData(self.m, self.d)
        self.is_red = bool(rng.random() < self.red_prob) if not (options and "red" in options) else bool(options["red"])
        q = HOME + rng.uniform(-0.05, 0.05, 6)
        q[5] = JAW_OPEN
        self.d.qpos[:6] = q
        self.d.ctrl[:6] = q
        bx, by = rng.uniform(*BLOCK_X), rng.uniform(*BLOCK_Y)
        self.d.qpos[self.block_qadr:self.block_qadr + 3] = [bx, by, BLOCK_HALF]
        yaw = rng.uniform(-0.4, 0.4)
        self.d.qpos[self.block_qadr + 3:self.block_qadr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.m.geom_rgba[self.geom_block] = [0.85, 0.1, 0.1, 1] if self.is_red else [0.1, 0.2, 0.85, 1]
        self.d.eq_active[self.eq] = 0
        mujoco.mj_forward(self.m, self.d)
        self.t = 0
        self.ever_held = False
        return self.obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
        self.d.ctrl[:6] = np.clip(self.d.ctrl[:6] + ACTION_SCALE * a, self.lo, self.hi)
        for _ in range(FRAME_SKIP):
            # gravity compensation: the arm's servos hold their commanded angle (as stiff real servos do),
            # so a commanded joint angle is the angle you get
            self.d.qfrc_applied[:6] = self.d.qfrc_bias[:6]
            mujoco.mj_step(self.m, self.d)
        jaw, jaw_cmd = self.d.qpos[5], self.d.ctrl[5]
        # grasp: commanded closed, jaw squeezed onto the block (it stops on the block, short of fully closed)
        if not self.holding() and jaw_cmd < GRASP_JAW and jaw < 0.45 and \
                np.linalg.norm(self.block() - self.grip()) < GRASP_RADIUS:
            self._attach()
            self.ever_held = True
        elif self.holding() and jaw > RELEASE_JAW:
            self.d.eq_active[self.eq] = 0
        self.t += 1
        b = self.block()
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
        trunc = self.t >= MAX_STEPS and not term
        if trunc:
            outcome = "timeout"
        reward = 1.0 if outcome == "success" else 0.0
        return self.obs(), reward, term, trunc, {"outcome": outcome}

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.m, 480, 640)
        self._renderer.update_scene(self.d, camera=-1)
        return self._renderer.render()


# ---------------------------------------------------------------- scripted expert

class ScriptedExpert:
    """Pure function of the observation: picks a Cartesian waypoint from the situation, solves IK for
    it (position + fingers pointing down), and returns the clipped joint-target step toward it."""

    PRE_Z, GRASP_DZ, CARRY_Z, DROP_Z = 0.07, 0.004, 0.10, 0.08

    NOMINAL = np.array([0.0, -1.33, 1.74, 1.15, 0.0, 0.0])   # fingers down over the middle of the workspace

    def __init__(self):
        self.m = build_model()
        self.d = mujoco.MjData(self.m)
        self.site = self.m.site("grip").id
        self.tip = self.m.site("finger_tip").id
        self.lo, self.hi = self.m.jnt_range[:6, 0], self.m.jnt_range[:6, 1]

    def goal_q(self, p, w_down=1.0):
        """Joint angles that put the grip point at p, solved from the same nominal pose every time, so the
        answer is a smooth function of p (and never drifts into an awkward elbow configuration)."""
        q0 = self.NOMINAL.copy()
        q0[0] = np.arctan2(-p[0], -p[1])          # face the target first (the arm points along -y at 0)
        return self.ik(q0, p, iters=60, w_down=w_down)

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
        jaw = JAW_OPEN
        if ph == "approach":
            p = np.array([b[0], b[1], self.PRE_Z])
        elif ph == "rise":
            p = np.array([g[0], g[1], self.PRE_Z])
        elif ph == "align":
            p = np.array([b[0], b[1], g[2]])
        elif ph == "descend":
            p = np.array([b[0], b[1], b[2] + self.GRASP_DZ])
        elif ph == "close":
            p, jaw = np.array([b[0], b[1], b[2] + self.GRASP_DZ]), JAW_CLOSED
        elif ph == "carry":
            jaw = JAW_CLOSED
            far = np.linalg.norm(g[:2] - target) > 0.02
            if far and g[2] < self.CARRY_Z - 0.02:
                p = np.array([g[0], g[1], self.CARRY_Z])
            else:
                p = np.array([target[0], target[1], self.CARRY_Z if far else self.DROP_Z])
        elif ph == "release":
            p, jaw = np.array([target[0], target[1], self.DROP_Z]), JAW_OPEN
        else:   # home
            p = None
        return ph, p, jaw

    def ik(self, q0, p, iters=25, w_down=1.0):
        d = self.d
        q = q0.copy()
        for _ in range(iters):
            d.qpos[:6] = q
            mujoco.mj_kinematics(self.m, d)
            mujoco.mj_comPos(self.m, d)
            gp, tp = d.site_xpos[self.site], d.site_xpos[self.tip]
            Jg, Jt = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
            mujoco.mj_jacSite(self.m, d, Jg, None, self.site)
            mujoco.mj_jacSite(self.m, d, Jt, None, self.tip)
            # fingers point down: tip directly below grip -> (tip - grip).xy = 0
            e = np.concatenate([p - gp, -w_down * 0.5 * (tp[:2] - gp[:2])])
            J = np.vstack([Jg[:, :4], w_down * 0.5 * (Jt[:2, :4] - Jg[:2, :4])])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(5), e)
            q[:4] = np.clip(q[:4] + dq, self.lo[:4], self.hi[:4])
            if np.linalg.norm(e) < 1e-4:
                break
        return q

    def act(self, o):
        q, ctrl, g = o[0:6], o[6:12], o[12:15]
        ph, p, jaw = self.waypoint(o)
        if p is None:
            tgt = HOME.copy()
        else:
            # fingers must point down to grasp; while carrying, reach matters more than orientation
            tgt = self.goal_q(p, w_down=0.3 if ph == "carry" else 1.0)
        tgt[4] = 0.0 if p is not None else tgt[4]       # wrist roll held at 0 (the cube is symmetric enough)
        tgt[5] = jaw
        a = (tgt - ctrl) / ACTION_SCALE                 # move the commands toward the goal, rate-limited
        return np.clip(a, -1, 1).astype(np.float32)
