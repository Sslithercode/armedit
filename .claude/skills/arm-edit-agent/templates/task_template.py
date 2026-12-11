"""Task adapter for <TASK>. Copy to <project>/tasks/<name>.py and fill in every TODO.
Read references/task-adapter.md first: the VARIABLES you define become the only words rules can use.
"""

import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

# make the skill's library importable (adjust if the skill lives elsewhere)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".claude" / "skills" / "arm-edit-agent" / "scripts"))
from armedit.policy import load_hub, load_sb3, load_torch  # noqa: E402,F401

NAME = "TODO_short_name"
DESCRIPTION = "TODO: the plain-text description of what the policy does, as given by the user"

# One name per discrete action, or one per continuous action dimension (e.g. SO-100 joints:
# "Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"). Working example: tasks/so100_sort.py.
ACTIONS = ["TODO"]

SUCCESS_RETURN = None   # optional: return counted as success; or define outcome() below

# Named variables computed from a batch of observations (shape (n, obs_dim)).
# Include raw observation fields AND the derived features the description talks about
# (for a sorting arm: holding, block_is_red, grip_block_dist, grip_to_left_bin, carry_red, phase...).
VARIABLES = {
    # "q_rot":        (lambda o: o[:, 0], "continuous"),
    # "holding":      (lambda o: (o[:, 19] > 0.5).astype(int), "binary"),
    # "block_is_red": (lambda o: (o[:, 18] > 0.5).astype(int), "binary"),
}

# Optional per-episode action metrics, used as edit targets. actions: (T,) ints or (T, dims) floats.
METRICS = {
    # "gripper_closed_share": lambda a: float((np.atleast_2d(a)[:, 5] < 0).mean()),
}


def make_env():
    # TODO: return a fresh gymnasium-compatible env. For a MuJoCo scene, wrap it in a gymnasium.Env
    # whose observation matches what the policy was trained on.
    return gym.make("TODO-v0")


def load_policy():
    # TODO: e.g. load_torch(path) for a saved MLPPolicy, load_sb3(path, "td3"), or load_hub("org/repo", "model.zip", "sac")
    raise NotImplementedError


def outcome(last_reward, terminated, truncated, info):
    # Optional: label how an episode ended, e.g. "success" / "wrong_bin" / "dropped" / "timeout".
    # Labels other than "success" and "rest" count as bad outcomes when checking edits.
    return "timeout" if truncated else ("success" if info.get("is_success") else "terminated")
