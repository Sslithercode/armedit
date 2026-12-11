"""Compatibility shim: the SO-100 transport-over-a-wall env and expert now live in the package
(armedit.tasks.so100.transport: TransportEnv, TransportExpert, TRANSPORT). This module keeps the old
names for the code that still imports them (arm/, tasks/, tools/), with identical behaviour:
So100TransportEnv is TransportEnv and TransportExpert is the package's TransportExpert.
"""

from armedit.tasks.so100.parts import BLOCK_HALF, NOISE_STD  # noqa: F401
from armedit.tasks.so100.transport import (ACTIONS as _ACTIONS, BLOCK_X, BLOCK_Y, CLEARANCE,  # noqa: F401
                                           MAX_STEPS, OBS_NAMES as _OBS_NAMES, PAD_HALF, PAD_X, PAD_Y,
                                           TransportEnv, TransportExpert, WALL_H, WALL_T, WALL_Y, build_model)

OBS_NAMES = list(_OBS_NAMES)
ACTIONS = list(_ACTIONS)

So100TransportEnv = TransportEnv
