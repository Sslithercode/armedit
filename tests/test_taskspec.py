"""TaskSpec records for the built-in tasks.

    uv run python -m pytest tests/test_taskspec.py -q
"""

import dataclasses

import pytest


def test_sort_key_and_fields():
    from armedit.policy import MLPPolicy
    from armedit.tasks.so100.sort import SORT

    assert SORT.key == "so100/sort"
    assert SORT.robot == "so100" and SORT.name == "sort"
    assert len(SORT.inputs) == 23 and SORT.inputs[0] == "q_rot" and SORT.inputs[-1] == "rel_z"
    assert SORT.actions == ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw")
    assert SORT.success_return == 0.5
    assert SORT.seeds["val_rollouts"] == range(100, 160) and SORT.seeds["train"] == range(0, 40)
    assert SORT.default_model == "so100_sort_bc.pt"
    assert {"block_is_red", "grip_dx_bin", "block_in_target_bin"} <= set(SORT.variables)
    assert {"base_turn_left", "release_z", "placed_red"} <= set(SORT.metrics)
    assert SORT.outcome(0.0, False, True, {"outcome": None}) == "timeout"
    assert SORT.hardware is not None and set(SORT.hardware["bins"]) == {"left", "right"}
    p = SORT.load_default_policy()
    assert isinstance(p, MLPPolicy) and p.layers[0].in_features == 23
    with pytest.raises(dataclasses.FrozenInstanceError):
        SORT.name = "x"


def test_sort_env_spaces_and_reset():
    from armedit.tasks.so100.sort import SORT, SortEnv

    env = SORT.make_env()
    assert isinstance(env, SortEnv)
    o, _ = env.reset(seed=3, options={"red": True})
    assert o.shape == (23,) and o.dtype.name == "float32"
    assert env.is_red and o[18] == 1.0 and env.target_bin() == "left"
    assert env.action_space.shape == (6,) and env.max_steps == 300
