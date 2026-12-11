"""Compatibility shim: the SO-100 sorting env and expert now live in the package
(armedit.tasks.so100.sort: SortEnv, SortExpert, SORT; armedit.envs: ArmEnv, IK). This module keeps the
old names for the code that still imports them (arm/, tasks/, physical/, dashboard/), with identical
behaviour: So100SortEnv is SortEnv and ScriptedExpert is SortExpert.
"""

from pathlib import Path

import numpy as np

from armedit.robots.so100 import PROFILE
from armedit.tasks.so100.sort import (BIN, BIN_HALF, BIN_WALL, BLOCK_X, BLOCK_Y, MAX_STEPS,  # noqa: F401
                                      OBS_NAMES as _OBS_NAMES, SortEnv, SortExpert, build_model)
from armedit.tasks.so100.parts import BLOCK_HALF  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
SCENE = PROFILE.scene_xml

FRAME_SKIP = PROFILE.frame_skip
ACTION_SCALE = np.array(PROFILE.action_scale)
GRASP_JAW, RELEASE_JAW, GRASP_RADIUS = PROFILE.jaw["grasp"], PROFILE.jaw["release"], PROFILE.grasp_radius
HOME = np.array(PROFILE.home)
JAW_OPEN, JAW_CLOSED = PROFILE.jaw["open"], PROFILE.jaw["closed"]
OBS_NAMES = list(_OBS_NAMES)
ACTIONS = list(PROFILE.sim_joints)

So100SortEnv = SortEnv
ScriptedExpert = SortExpert
