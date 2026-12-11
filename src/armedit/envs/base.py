"""ArmEnv: the shared simulated-arm environment (gymnasium) that every built-in task subclasses.

The robot comes from a RobotProfile (scene, grip sites, home pose, action scale, jaw thresholds).
Observation is the task's; actions are delta joint targets in [-1, 1]:
ctrl += action_scale * action (radians), clipped to joint ranges, then frame_skip physics substeps with
gravity compensation (the arm's servos hold their commanded angle, as stiff real servos do).

Grasp assist: when the jaw is commanded closed past jaw["grasp"], has squeezed onto the object and the
object centre is within grasp_radius of the grip point, the object is welded to the grasp body; opening
past jaw["release"] lets it go. Friction grasping is fragile in simulation and isn't what this project
studies.

Subclasses implement add_objects(spec), reset_task(rng), observe(), task_step() and set max_steps.
"""
from __future__ import annotations

from typing import Callable, Protocol

import gymnasium as gym
import mujoco
import numpy as np

from armedit.robots.base import RobotProfile

JAW_SQUEEZED = 0.45      # the jaw stops on the object short of fully closed; below this it is squeezing


class Expert(Protocol):
    def act(self, obs: np.ndarray) -> np.ndarray: ...


def compile_scene(robot: RobotProfile, add_objects: Callable[[mujoco.MjSpec], None],
                  grasp_object: str) -> mujoco.MjModel:
    """Robot scene + sites, then the task's objects, then the (inactive) grasp weld. The order is part
    of the simulation's identity: body/geom order decides contact order."""
    spec = robot.spec()
    add_objects(spec)
    spec.add_equality(name="grasp", type=mujoco.mjtEq.mjEQ_WELD, name1=robot.grasp_body, name2=grasp_object,
                      objtype=mujoco.mjtObj.mjOBJ_BODY, active=False)
    return spec.compile()


class ArmEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    max_steps: int
    grasp_object = "block"           # the body the grasp assist welds to the jaw
    obs_names: tuple[str, ...] = ()

    def __init__(self, robot: RobotProfile, render_mode: str | None = None):
        self.robot = robot
        self.render_mode = render_mode
        self._renderer = None
        self.m = compile_scene(robot, self.add_objects, self.grasp_object)
        self.d = mujoco.MjData(self.m)
        self.home = np.array(robot.home, dtype=np.float64)
        self.action_scale = np.array(robot.action_scale, dtype=np.float64)
        self.frame_skip = robot.frame_skip
        self.lo, self.hi = self.m.jnt_range[:6, 0].copy(), self.m.jnt_range[:6, 1].copy()
        self.grip_site = self.m.site("grip").id
        self.tip_site = self.m.site("finger_tip").id
        self.jaw_body = self.m.body(robot.grasp_body).id
        self.object_body = self.m.body(self.grasp_object).id
        self.eq = self.m.equality("grasp").id
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (len(self.obs_names),), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (6,), np.float32)
        self.t = 0
        self.ever_held = False
        self.options = {}

    # ------------------------------------------------------------ subclass hooks
    def add_objects(self, spec: mujoco.MjSpec) -> None:
        raise NotImplementedError

    def reset_task(self, rng: np.random.Generator) -> None:
        """Place the arm (usually reset_arm(rng)) and the objects; self.options holds reset options."""
        raise NotImplementedError

    def observe(self) -> np.ndarray:
        raise NotImplementedError

    def task_step(self) -> tuple[float, bool, dict]:
        """After the physics and grasp assist of one step (self.t already advanced): reward, terminated,
        info. info["outcome"] is set to "timeout" by the base class on truncation."""
        raise NotImplementedError

    # ------------------------------------------------------------ helpers
    def grip(self):
        return self.d.site_xpos[self.grip_site].copy()

    def holding(self):
        return bool(self.d.eq_active[self.eq])

    def grasped_pos(self):
        return self.d.xpos[self.object_body].copy()

    def reset_arm(self, rng: np.random.Generator, noise: float = 0.05):
        """Home pose plus uniform joint noise, jaw open; joint targets = joint angles."""
        q = self.home + rng.uniform(-noise, noise, 6)
        q[5] = self.robot.jaw["open"]
        self.d.qpos[:6] = q
        self.d.ctrl[:6] = q

    def _attach(self):
        # weld at the current relative pose: data = [anchor(3), relpos(3), relquat(4), torquescale]
        jp, jq = self.d.xpos[self.jaw_body], self.d.xquat[self.jaw_body]
        bp, bq = self.d.xpos[self.object_body], self.d.xquat[self.object_body]
        inv = np.zeros(4); mujoco.mju_negQuat(inv, jq)
        rel = np.zeros(3); mujoco.mju_rotVecQuat(rel, bp - jp, inv)
        rq = np.zeros(4); mujoco.mju_mulQuat(rq, inv, bq)
        self.m.eq_data[self.eq, :] = 0
        self.m.eq_data[self.eq, 3:6] = rel
        self.m.eq_data[self.eq, 6:10] = rq
        self.m.eq_data[self.eq, 10] = 1.0
        self.d.eq_active[self.eq] = 1

    def _grasp_assist(self):
        jaw, jaw_cmd = self.d.qpos[5], self.d.ctrl[5]
        if not self.holding() and jaw_cmd < self.robot.jaw["grasp"] and jaw < JAW_SQUEEZED and \
                np.linalg.norm(self.grasped_pos() - self.grip()) < self.robot.grasp_radius:
            self._attach()
            self.ever_held = True
        elif self.holding() and jaw > self.robot.jaw["release"]:
            self.d.eq_active[self.eq] = 0

    # ------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.options = dict(options or {})
        mujoco.mj_resetData(self.m, self.d)
        self.reset_task(self.np_random)
        self.d.eq_active[self.eq] = 0
        mujoco.mj_forward(self.m, self.d)
        self.t = 0
        self.ever_held = False
        return self.observe(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
        self.d.ctrl[:6] = np.clip(self.d.ctrl[:6] + self.action_scale * a, self.lo, self.hi)
        for _ in range(self.frame_skip):
            self.d.qfrc_applied[:6] = self.d.qfrc_bias[:6]      # gravity compensation
            mujoco.mj_step(self.m, self.d)
        self._grasp_assist()
        self.t += 1
        reward, term, info = self.task_step()
        trunc = self.t >= self.max_steps and not term
        if trunc:
            info["outcome"] = "timeout"
        return self.observe(), reward, term, trunc, info

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.m, 480, 640)
        self._renderer.update_scene(self.d, camera=-1)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
