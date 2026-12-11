"""The rebuilt environments reproduce the old simulation: golden files recorded from the old code
(tools/golden/record_golden.py) are replayed through the package's TaskSpecs.

    uv run python -m pytest tests/test_equivalence.py -q
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest

GOLDEN = Path(__file__).resolve().parent / "golden"


def _same_metric(a, b):
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    if a is None or b is None:
        return a is b
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= 1e-6


@pytest.mark.parametrize("seed", range(5))
def test_sort_episodes_match_golden(seed):
    from armedit.rollouts import run_episode
    from armedit.tasks.so100.sort import SORT

    g = np.load(GOLDEN / "episodes_so100_sort.npz")
    policy = SORT.load_default_policy()

    # obs and actions, stepping the env directly
    env = SORT.make_env()
    o, _ = env.reset(seed=seed)
    obs, acts, done = [], [], False
    while not done:
        a = policy.act(o)
        obs.append(o)
        acts.append(a)
        o, r, term, trunc, info = env.step(a)
        done = term or trunc
    env.close()
    obs, acts = np.asarray(obs, np.float32), np.asarray(acts, np.float32)
    assert obs.shape == g[f"obs_{seed}"].shape
    np.testing.assert_allclose(obs, g[f"obs_{seed}"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(acts, g[f"act_{seed}"], rtol=0, atol=1e-6)

    # outcome, return and metrics, the way the old Task computed them (rollouts.run_episode)
    out = run_episode(SORT, policy, seed)
    assert out["outcome"] == str(g[f"outcome_{seed}"])
    assert out["return"] == float(g[f"return_{seed}"])
    want = json.loads(str(g[f"metrics_{seed}"]))
    assert set(out) == set(want)
    bad = {k: (out[k], want[k]) for k in want if not _same_metric(out[k], want[k])}
    assert not bad, bad


def test_sort_expert_matches_old():
    """The new SortExpert driving SortEnv reproduces the old ScriptedExpert episode (seed 0)."""
    from armedit.tasks.so100.sort import SORT

    g = np.load(GOLDEN / "expert_so100_sort.npz")
    env, ex = SORT.make_env(), SORT.make_expert()
    o, _ = env.reset(seed=0)
    O, A, done, info = [], [], False, {}
    while not done:
        a = ex.act(o)
        O.append(o)
        A.append(a)
        o, _, term, trunc, info = env.step(a)
        done = term or trunc
    A = np.asarray(A, np.float32)
    assert A.shape == g["act"].shape
    np.testing.assert_allclose(A, g["act"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(np.asarray(O, np.float32), g["obs"], rtol=0, atol=1e-6)
    assert info["outcome"] == str(g["outcome"])


def _spec(name):
    import importlib
    return getattr(importlib.import_module(f"armedit.tasks.so100.{name}"), name.upper())


def _episodes_match_golden(name, seed):
    """Policy episode through the package TaskSpec equals the golden one (noisy observations included:
    the perception-noise RNG is drawn in the same order as the old env)."""
    from armedit.rollouts import run_episode

    spec = _spec(name)
    g = np.load(GOLDEN / f"episodes_so100_{name}.npz")
    policy = spec.load_default_policy()
    env = spec.make_env()
    o, _ = env.reset(seed=seed)
    obs, acts, done = [], [], False
    while not done:
        a = policy.act(o)
        obs.append(o)
        acts.append(a)
        o, r, term, trunc, info = env.step(a)
        done = term or trunc
    env.close()
    obs, acts = np.asarray(obs, np.float32), np.asarray(acts, np.float32)
    assert obs.shape == g[f"obs_{seed}"].shape
    np.testing.assert_allclose(obs, g[f"obs_{seed}"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(acts, g[f"act_{seed}"], rtol=0, atol=1e-6)

    out = run_episode(spec, policy, seed)
    assert out["outcome"] == str(g[f"outcome_{seed}"])
    assert out["return"] == float(g[f"return_{seed}"])
    want = json.loads(str(g[f"metrics_{seed}"]))
    assert set(out) == set(want)
    bad = {k: (out[k], want[k]) for k in want if not _same_metric(out[k], want[k])}
    assert not bad, bad


def _expert_matches_golden(name):
    """The new expert, acting on env.clean_obs() exactly as tools/golden/record_golden.py did (seed 0)."""
    spec = _spec(name)
    g = np.load(GOLDEN / f"expert_so100_{name}.npz")
    env, ex = spec.make_env(), spec.make_expert()
    o, _ = env.reset(seed=0)
    O, C, A, done, info = [], [], [], False, {}
    while not done:
        c = env.clean_obs()
        a = ex.act(c)
        O.append(o)
        C.append(c)
        A.append(a)
        o, _, term, trunc, info = env.step(a)
        done = term or trunc
    A = np.asarray(A, np.float32)
    assert A.shape == g["act"].shape
    np.testing.assert_allclose(A, g["act"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(np.asarray(O, np.float32), g["obs"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(C, np.float32), g["clean_obs"], rtol=0, atol=1e-6)
    assert info["outcome"] == str(g["outcome"])


@pytest.mark.parametrize("seed", range(5))
def test_stack_episodes_match_golden(seed):
    _episodes_match_golden("stack", seed)


@pytest.mark.parametrize("seed", range(5))
def test_transport_episodes_match_golden(seed):
    _episodes_match_golden("transport", seed)


def test_stack_expert_matches_old():
    _expert_matches_golden("stack")


def test_transport_expert_matches_old():
    _expert_matches_golden("transport")
