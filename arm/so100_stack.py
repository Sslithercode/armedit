"""Compatibility shim: the SO-100 stacking env and expert now live in the package
(armedit.tasks.so100.stack: StackEnv, StackExpert, STACK). This module keeps the old names for the code
that still imports them (arm/, tasks/, tools/), with identical behaviour: So100StackEnv is StackEnv and
StackExpert is the package's StackExpert.
"""

from armedit.tasks.so100.parts import BLOCK_HALF, NOISE_STD  # noqa: F401
from armedit.tasks.so100.stack import (ACTIONS as _ACTIONS, AREA_X, AREA_Y, BASE_HALF, MAX_STEPS,  # noqa: F401
                                       MIN_SEP, OBS_NAMES as _OBS_NAMES, STACK_Z, StackEnv, StackExpert,
                                       build_model)

OBS_NAMES = list(_OBS_NAMES)
ACTIONS = list(_ACTIONS)

So100StackEnv = StackEnv
