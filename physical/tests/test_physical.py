"""Tests for the physical-arm code, using the sim as a stand-in arm (FakeArm). No hardware needed."""
import numpy as np
import pytest

from physical.arm_io import FakeArm
from physical.common import POLICIES, mat_to_sim, sim_to_mat, zone_of
from physical.env import PhysicalSortEnv
from physical.joint_map import JointMap

TRUE = JointMap([1, -1, 1, -1, 1], [0.3, -1.2, 1.4, 0.2, -0.5], 0.0192, -0.174, 0.05)


def test_mat_coordinates_match_the_sim_layout():
    assert np.allclose(mat_to_sim(18, 12.48), [0.18, -0.17], atol=1e-4)      # orange bin centre
    assert np.allclose(mat_to_sim(0, 14.5), [0.0, -0.19], atol=1e-3)         # block zone front edge
    assert np.allclose(sim_to_mat(*mat_to_sim(-7, 22)), (-7, 22))
    assert zone_of(mat_to_sim(18, 12.5)) == "left" and zone_of(mat_to_sim(-18, 12.5)) == "right"
    assert zone_of(mat_to_sim(0, 20)) is None


def test_joint_map_round_trip():
    q = np.array([0.4, -1.1, 1.3, 0.7, -0.2, 0.6])
    assert np.allclose(TRUE.to_sim(TRUE.to_robot(q)), q)


TOUCH_TRUE = JointMap([-1, 1, 1, 1, 1], [0.24, -1.72, 1.68, -0.33, 0.28], 0.0283, -1.2)


def _touch_data(rng, noise_deg=0.5, roll_err=0.05):
    from physical.map_joints import TOUCHES
    from physical.touch_fit import JAW_REF, Kin, simulate_touch
    kin = Kin()
    touches = []
    for dot, _ in TOUCHES:
        r = TOUCH_TRUE.to_robot(simulate_touch(kin, dot, rng))
        touches.append((dot, {m: v + rng.normal(0, noise_deg) for m, v in r.items()}))
    roll = tuple(TOUCH_TRUE.to_robot(np.r_[0, 0, 0, 0, v + rng.normal(0, roll_err), 0])["wrist_roll"]
                 for v in (0, np.pi / 2))
    jaw = {k: TOUCH_TRUE.to_robot(np.r_[np.zeros(5), v])["gripper"] for k, v in JAW_REF.items()}
    return kin, touches, roll, jaw


def test_touch_fit_recovers_directions_and_offsets(tmp_path):
    from physical.touch_fit import build_map
    kin, touches, roll, jaw = _touch_data(np.random.default_rng(5))
    jm, report = build_map(touches, roll, jaw, kin)
    assert jm.sign == TOUCH_TRUE.sign
    err = np.abs(np.degrees(np.array(jm.offset) - TOUCH_TRUE.offset))
    assert err[:4].max() < 3         # touches: the arm joints
    assert err[4] < 6                # roll: two by-eye references with about 3 deg error each
    assert abs(jm.jaw_on_block - 0.05) < 0.02
    assert "good" in report[-1] or "acceptable" in report[-1]
    jm.save(tmp_path / "m.json")
    assert JointMap.load(tmp_path / "m.json").sign == jm.sign


def test_touch_fit_reports_a_misplaced_dot():
    from physical.touch_fit import build_map
    kin, touches, roll, jaw = _touch_data(np.random.default_rng(6), noise_deg=0.2)
    dot, r = touches[0]
    r = dict(r)
    r["shoulder_pan"] += 8          # this touch landed well off its dot
    touches[0] = (dot, r)
    _, report = build_map(touches, roll, jaw, kin)
    assert "too large" in report[-1]


def test_roll_reference_flags_a_bad_quarter_turn():
    from physical.touch_fit import build_map
    kin, touches, roll, jaw = _touch_data(np.random.default_rng(7))
    _, report = build_map(touches, (roll[0], roll[0] + 40), jaw, kin)
    assert "CHECK" in next(r for r in report if r.startswith("Wrist_Roll"))


def _run(policy_name, red, L, F, assume_grasp=False):
    from armedit.policy import load_torch
    pol = load_torch(POLICIES[policy_name])
    xy = mat_to_sim(L, F)
    arm = FakeArm(TRUE, jmap=TRUE, block_xy=xy, red=red)
    env = PhysicalSortEnv(arm, xy, red, jaw_on_block=TRUE.jaw_on_block, assume_grasp=assume_grasp)
    obs, _ = env.reset()
    done = False
    while not done:
        obs, _, term, trunc, info = env.step(pol.act(obs))
        done = term or trunc
        if not arm.env.obs()[19] and env.release_t is None:   # until the sim grasps, our estimate must match its obs
            sim = arm.env.obs()
            keep = ~np.isin(np.arange(23), [11, 19])     # 11: jaw target (the squeeze limit sends less); 19: holding (waits for the jaw to settle)
            assert np.allclose(obs[keep], sim[keep], atol=2e-3)
    return info, zone_of(arm.env.block()[:2])


@pytest.mark.parametrize("red,L,F", [(True, 0, 20), (False, 5, 16), (True, -6, 24)])
def test_original_network_sorts_on_the_stand_in_arm(red, L, F):
    info, true_zone = _run("original", red, L, F)
    assert info["outcome"] == "success"
    assert info["landed"] == true_zone == ("left" if red else "right")


@pytest.mark.parametrize("red", [True, False])
def test_edited_network_swaps_the_bins(red):
    info, true_zone = _run("edited", red, 0, 20)
    assert info["landed"] == true_zone == ("right" if red else "left")


def test_no_grasp_without_a_block_in_the_jaw():
    """The jaw closing fully (nothing in it) must not count as holding, unless it's an air run."""
    xy = mat_to_sim(0, 20)
    arm = FakeArm(TRUE, jmap=TRUE, block_xy=xy, red=True)
    env = PhysicalSortEnv(arm, xy, True, jaw_on_block=0.05)
    env.reset(go_home=False)
    env.q = np.array([0, -1, 1, 1, 0, -0.17])
    env.ctrl = env.q.copy()
    env.block_pos = env.grip().copy()
    env.jaw_hist = [-0.17] * 4
    assert not env._grasp_ok()
    env.assume_grasp = True
    assert env._grasp_ok()
    env.assume_grasp = False
    env.q[5] = 0.05                               # stopped on a block
    env.jaw_hist = [0.05] * 4
    assert env._grasp_ok()
    env.jaw_hist = [0.40, 0.25, 0.12, 0.05]       # still closing through the window: not yet
    assert not env._grasp_ok()


def test_table_height_limit_holds_back_a_step_into_the_table():
    xy = mat_to_sim(0, 20)
    arm = FakeArm(TRUE, jmap=TRUE, block_xy=xy, red=True)
    env = PhysicalSortEnv(arm, xy, True)
    env.reset()
    for _ in range(200):                          # keep stepping whichever way lowers the grip fastest
        z0 = env._fk(env.ctrl)[0][2]
        grad = np.array([env._fk(env.ctrl + 1e-3 * np.eye(6)[i])[0][2] - z0 for i in range(6)])
        env.step(np.r_[-np.sign(grad[:4]), 0, 0])
    assert env.blocked > 0
    assert env._fk(env.ctrl)[0][2] >= 0.010 - 1e-6
