"""Real-arm calibration: the joint map, the camera-guided session and the dots-on-paper fit. No hardware needed."""
import json
from pathlib import Path

import numpy as np
import pytest

from armedit.hardware import HardwareError
from armedit.hardware import calibrate as C
from armedit.hardware import dots as D
from armedit.hardware.joint_map import JointMap, check_current, fingerprint
from armedit.hardware.kinematics import Kin
from armedit.robots.so100 import PROFILE

REAL = json.loads((Path(__file__).parent / "fixtures" / "so100_guided_calibration.json").read_text())
TRUE = JointMap([-1, 1, 1, 1, 1], [0.24, -1.72, 1.68, -0.33, 0.28], 0.0283, -1.2)


@pytest.fixture(scope="module")
def kin():
    return Kin(PROFILE)


def _session(tmp_path, readings=None):
    s = C.Session(tmp_path / "arm.session.json")
    for x in REAL["readings"] if readings is None else readings:
        s.add(x["kinds"], x["reading"])
    return s


# ---------------------------------------------------------------- joint map

def test_joint_map_round_trip(tmp_path):
    q = np.array([0.4, -1.1, 1.3, 0.7, -0.2, 0.6])
    assert np.allclose(TRUE.to_sim(TRUE.to_robot(q)), q)
    TRUE.save(tmp_path / "sub" / "m.json")
    assert JointMap.load(tmp_path / "sub" / "m.json") == TRUE


def test_old_map_file_loads_and_bad_ones_are_refused(tmp_path):
    f = tmp_path / "m.json"
    f.write_text(json.dumps(REAL["joint_map"]))
    assert JointMap.load(f).lerobot_calibration is None
    with pytest.raises(HardwareError, match="calibrate"):
        JointMap.load(tmp_path / "none.json")
    for bad in ({"sign": [1, 1]}, {"offset": [0, 0, 0, 0, float("nan")]}, {"jaw_k": 0}, {"nonsense": 1}):
        f.write_text(json.dumps({**REAL["joint_map"], **bad}))
        with pytest.raises(HardwareError, match="m.json"):
            JointMap.load(f)


def test_a_changed_lerobot_calibration_is_refused(tmp_path):
    cal = tmp_path / "arm.json"
    cal.write_text(json.dumps({"gripper": {"id": 6, "homing_offset": 10}}))
    jm = JointMap(**{**REAL["joint_map"], "lerobot_calibration": fingerprint(cal)})
    check_current(jm, cal)
    cal.write_text(json.dumps({"gripper": {"homing_offset": 10, "id": 6}}, indent=4))     # same values, new layout
    check_current(jm, cal)
    cal.write_text(json.dumps({"gripper": {"id": 6, "homing_offset": 11}}))
    with pytest.raises(HardwareError, match="changed"):
        check_current(jm, cal)
    with pytest.raises(HardwareError, match="lerobot-calibrate"):
        check_current(jm, tmp_path / "none.json")
    with pytest.raises(HardwareError, match="does not say"):
        check_current(JointMap(**REAL["joint_map"]), cal)


def test_mat_coordinates_match_the_sim_layout(kin):
    from armedit.tasks.so100.sort import BIN, BLOCK_Y
    assert np.allclose(kin.mat_to_sim(18, 12.48), BIN["left"], atol=1e-4)
    assert np.allclose(kin.mat_to_sim(0, 14.5), [0.0, BLOCK_Y[1]], atol=1e-3)
    assert np.allclose(kin.sim_to_mat(*kin.mat_to_sim(-7, 22)), (-7, 22))


def test_kinematics_match_the_task_simulation(kin):
    from armedit.tasks.so100.sort import SortEnv
    env = SortEnv()
    env.reset(seed=1)
    grip, pos, rot = kin.fk(env.d.qpos[:6])
    assert np.allclose(grip, env.grip(), atol=1e-9)
    assert np.allclose(pos, env.d.xpos[env.jaw_body]) and np.allclose(rot, env.d.xmat[env.jaw_body].reshape(3, 3))


# ---------------------------------------------------------------- camera-guided session

def test_the_recorded_session_gives_the_map_the_arm_ran_with(tmp_path, kin):
    jm, rep = C.fit(_session(tmp_path), kin)
    want = REAL["joint_map"]
    assert jm.sign == want["sign"]
    assert np.abs(np.degrees(np.array(jm.offset) - want["offset"])).max() < 0.1
    assert jm.jaw_k == pytest.approx(want["jaw_k"], rel=1e-3) and jm.jaw_b == pytest.approx(want["jaw_b"], abs=1e-3)
    assert jm.jaw_on_block == pytest.approx(want["jaw_on_block"], abs=1e-3)
    assert rep["ok"] and not rep["problems"] and max(map(abs, rep["table_mm"])) < 7


def test_session_survives_a_restart_and_can_be_undone(tmp_path):
    s = _session(tmp_path)
    again = C.Session(s.path)
    assert again.readings == s.readings and again.missing() == []
    assert again.undo()["kinds"] == ["table"]
    assert len(C.Session(s.path).readings) == len(s.readings) - 1


def test_missing_steps_are_named(tmp_path, kin):
    s = _session(tmp_path, [x for x in REAL["readings"] if "jaw_open" not in x["kinds"]][:-2])
    miss = " ".join(s.missing())
    assert "jaw_open" in miss and "roll_left" in miss and "table" in miss
    with pytest.raises(HardwareError, match="jaw_open"):
        C.fit(s, kin)
    with pytest.raises(HardwareError, match="unknown"):
        s.add(["lpose"], REAL["readings"][0]["reading"])


def _changed(kind, motor, by, nth=0):
    out = json.loads(json.dumps(REAL["readings"]))
    [x for x in out if kind in x["kinds"]][nth]["reading"][motor] += by
    return out


@pytest.mark.parametrize("kind,motor,by,word", [
    ("table", "shoulder_lift", 15, "table"),              # the tip was not on the table
    ("l_pose", "elbow_flex", 40, "l_pose"),               # one pose unlike the others
    ("turned_left", "shoulder_pan", 44, "turned_left"),   # the base hardly moved: its direction is a guess
    ("roll_right", "wrist_roll", 50, "quarter turn"),
    ("jaw_open", "gripper", -54, "gripper"),
])
def test_contradictory_readings_are_flagged(tmp_path, kin, kind, motor, by, word):
    _, rep = C.fit(_session(tmp_path, _changed(kind, motor, by)), kin)
    assert not rep["ok"] and word in " ".join(rep["problems"])


def test_table_touches_that_are_all_alike_are_not_enough(tmp_path, kin):
    touches = [x for x in REAL["readings"] if x["kinds"] == ["table"]]
    rest = [x for x in REAL["readings"] if x["kinds"] != ["table"]]
    for t in touches:
        _, rep = C.fit(_session(tmp_path / t["reading"]["elbow_flex"].hex(), rest + [t] * 4), kin)
        assert not rep["ok"] and "differently" in " ".join(rep["problems"])


def test_left_and_right_quarter_turns_must_disagree(tmp_path, kin):
    both = json.loads(json.dumps(REAL["readings"]))
    next(x for x in both if "roll_right" in x["kinds"])["kinds"].append("roll_left")
    _, rep = C.fit(_session(tmp_path, both), kin)
    assert not rep["ok"] and "roll_left and roll_right" in " ".join(rep["problems"])


# ---------------------------------------------------------------- dots on paper

def _touch_data(kin, seed, noise_deg=0.5):
    rng = np.random.default_rng(seed)
    touches = [(dot, {m: v + rng.normal(0, noise_deg) for m, v in
                      TRUE.to_robot(D.simulate_touch(kin, dot, rng)).items()}) for dot, _ in D.TOUCHES]
    roll = tuple(TRUE.to_robot(np.r_[0, 0, 0, 0, v, 0])["wrist_roll"] for v in (0, np.pi / 2))
    jaw = {k: TRUE.to_robot(np.r_[np.zeros(5), v])["gripper"] for k, v in PROFILE.hardware.jaw_ref.items()}
    return touches, roll, jaw


def test_dots_fit_recovers_directions_and_offsets(kin):
    jm, rep = D.build_map(*_touch_data(kin, 5), kin)
    assert jm.sign == TRUE.sign
    assert np.abs(np.degrees(np.array(jm.offset) - TRUE.offset)).max() < 3
    assert abs(jm.jaw_on_block - 0.05) < 0.02 and rep["ok"]


def test_dots_fit_flags_a_misplaced_dot_and_a_bad_quarter_turn(kin):
    touches, roll, jaw = _touch_data(kin, 6, 0.2)
    touches[0] = (touches[0][0], {**touches[0][1], "shoulder_pan": touches[0][1]["shoulder_pan"] + 8})
    _, rep = D.build_map(touches, (roll[0], roll[0] + 40), jaw, kin)
    text = " ".join(rep["problems"])
    assert not rep["ok"] and "worst touch" in text and "quarter turn" in text
