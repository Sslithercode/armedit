"""The skeleton `armedit new-task <name>` writes to `<workspace>/tasks/<name>.py`: a small, working SO-100
pick-and-lift task (one block; success when it is held above LIFT_Z) built only from `armedit` pieces."""
from __future__ import annotations

import keyword
import re
from pathlib import Path

NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
RESERVED_NAMES = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}   # Windows device names

TEMPLATE = '''"""__TASK_NAME__: an SO-100 task you own. Edit the scene, the observation, the success rule and the expert below.

This file starts as a small working task: pick up one block and lift it. Check it with
    armedit tasks                       # lists so100/__TASK_NAME__
    armedit train so100/__TASK_NAME__   # copy the scripted expert into a policy (workspace models/ folder)
    armedit setup --task so100/__TASK_NAME__   # then every command uses that policy
"""
from __future__ import annotations

import numpy as np

from armedit.envs import ArmEnv, compile_scene
from armedit.robots.so100 import PROFILE
from armedit.task import DEFAULT_SEEDS
from armedit.tasks.base import TaskSpec
from armedit.tasks.so100 import parts
from armedit.tasks.so100.parts import BLOCK_HALF, JAW_CLOSED, add_block, set_free_pose

MAX_STEPS = 200
LIFT_Z = 0.08                      # success: the block is held this high (metres)
BLOCK_X, BLOCK_Y = (-0.08, 0.08), (-0.30, -0.19)
OBS_NAMES = tuple(parts.ARM_OBS + ["grip_x", "grip_y", "grip_z", "block_x", "block_y", "block_z", "holding",
                                   "rel_x", "rel_y", "rel_z"])


def add_objects(spec):
    add_block(spec, "block", pos=(0, -0.25, BLOCK_HALF))


class TaskEnv(ArmEnv):
    max_steps = MAX_STEPS
    obs_names = OBS_NAMES
    grasp_object = "block"

    def __init__(self, render_mode=None, robot=PROFILE):
        super().__init__(robot, render_mode)
        self.block_qadr = self.m.jnt_qposadr[self.m.joint("block_free").id]

    def add_objects(self, spec):
        add_objects(spec)

    def observe(self):
        g, b = self.grip(), self.d.xpos[self.object_body]
        return np.concatenate([self.d.qpos[:6], self.d.ctrl[:6], g, b, [float(self.holding())], b - g]).astype(np.float32)

    def reset_task(self, rng):
        self.reset_arm(rng)
        pos = [rng.uniform(*BLOCK_X), rng.uniform(*BLOCK_Y), BLOCK_HALF]
        set_free_pose(self.d, self.block_qadr, pos, rng.uniform(-0.4, 0.4))

    def task_step(self):
        done = self.holding() and self.d.xpos[self.object_body][2] > LIFT_Z
        return (1.0 if done else 0.0), bool(done), {"outcome": "success" if done else None}


class TaskExpert(parts.PickExpert):
    """Scripted demonstrator, a pure function of the observation: pick the block up, then lift it."""

    def __init__(self):
        super().__init__(compile_scene(PROFILE, add_objects, "block"))

    def waypoint(self, o):
        g, b, holding = o[12:15], o[15:18], o[18] > 0.5
        if holding:
            return "lift", np.array([g[0], g[1], LIFT_Z + 0.04]), JAW_CLOSED
        ph = self.pick_phase(g, b)
        p, jaw = self.pick_waypoint(ph, g, b)
        return ph, p, jaw


_i = parts.index(OBS_NAMES)

TASK = TaskSpec(
    robot="so100",
    name="__TASK_NAME__",
    description="An SO-100 robot arm picks up a block from the table and lifts it.",
    make_env=TaskEnv,
    make_expert=TaskExpert,
    inputs=OBS_NAMES,
    actions=tuple(PROFILE.sim_joints),
    variables={**{n: (parts.col(_i, n), "continuous") for n in OBS_NAMES if n != "holding"},
               "holding": (lambda o: (o[:, _i["holding"]] > 0.5).astype(int), "binary")},
    metrics={"jaw_activity": parts.jaw_activity, "arm_effort": parts.arm_effort},
    outcome=lambda last_reward, terminated, truncated, info: info.get("outcome") or ("timeout" if truncated else "terminated"),
    success_return=0.5,
    seeds=dict(DEFAULT_SEEDS),
    default_model="so100___TASK_NAME___bc.pt",   # in <workspace>/models/: what `armedit train so100/__TASK_NAME__` writes
)
'''


def render(name: str) -> str:
    return TEMPLATE.replace("__TASK_NAME__", name)


def write_task(workspace: Path, name: str, robot: str = "so100") -> Path:
    """Write `<workspace>/tasks/<name>.py` from the template; refuses bad names, built-in names and overwrites."""
    from armedit.registry import _builtin_tasks
    if not NAME_RE.match(name):
        raise ValueError(f"task name {name!r} must be lowercase letters, digits and underscores, starting with a letter")
    if keyword.iskeyword(name) or name in RESERVED_NAMES:
        raise ValueError(f"task name {name!r} is a Python keyword or a reserved Windows device name; pick another")
    if robot != "so100":
        raise ValueError(f"the task template only supports robot 'so100' for now (got {robot!r})")
    if f"{robot}/{name}" in _builtin_tasks():
        raise ValueError(f"{robot}/{name} is a built-in task; pick another name (e.g. {name}_2)")
    path = Path(workspace) / "tasks" / f"{name}.py"
    if path.exists():
        raise ValueError(f"{path} already exists; not overwriting it")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(name), encoding="utf8")
    return path
