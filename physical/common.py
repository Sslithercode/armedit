"""Shared constants for running the sorting network on the physical SO-100.

Coordinates: the sim's world frame (metres), with the arm base origin at (0, 0) and the robot facing -y (its left
is +x). The paper mat measures from the shoulder rotation axis instead, which sits 4.52 cm in front of the base
origin: a mat point L cm to the robot's left and F cm forward is sim (L / 100, -(F + 4.52) / 100).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / ".claude" / "skills" / "arm-edit-agent" / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from arm.so100_sort import (ACTION_SCALE, BIN, BIN_HALF, BLOCK_HALF, FRAME_SKIP, GRASP_JAW,  # noqa: E402,F401
                            GRASP_RADIUS, HOME, JAW_OPEN, MAX_STEPS, OBS_NAMES, RELEASE_JAW, build_model)

POLICIES = {
    "original": ROOT / "models" / "so100_sort_bc.pt",
    "edited": ROOT / "runs" / "so100_sort" / "groups" / "bin_swap" / "edits" / "swap_bins" / "policy_edited.pt",
    "top_left": ROOT / "runs" / "so100_sort" / "groups" / "placement" / "edits" / "top_left" / "policy_edited.pt",
    "lower_release": ROOT / "runs" / "so100_sort" / "groups" / "release_height" / "edits" / "lower_release" / "policy_edited.pt",
}
HERE = Path(__file__).resolve().parent
MAP_FILE = HERE / "joint_map.json"
LOG_DIR = HERE / "logs"
POSE_DIR = HERE / "poses"

ROBOT_ID = "my_follower"
MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
SIM_JOINTS = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"]
DT = 1.0 / 50                     # the sim's control period (FRAME_SKIP x 0.002 s)
PIVOT_Y = -0.0452                 # shoulder rotation axis, sim y
JAW_ON_BLOCK_DEFAULT = 0.05       # sim jaw angle with the pads on a 2.5 cm block (from the pad geometry)


def mat_to_sim(L_cm, F_cm):
    """Mat cm (L to the robot's left, F forward of the shoulder axis) -> sim metres (x, y)."""
    return np.array([L_cm / 100.0, -F_cm / 100.0 + PIVOT_Y])


def sim_to_mat(x, y):
    return x * 100.0, -(y - PIVOT_Y) * 100.0


def zone_of(xy):
    """'left' (orange/red bin), 'right' (blue bin) or None for a block resting at xy (flat zones, no walls)."""
    for name, c in BIN.items():
        if abs(xy[0] - c[0]) < BIN_HALF and abs(xy[1] - c[1]) < BIN_HALF:
            return name
    return None
