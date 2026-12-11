from pathlib import Path

import armedit
from armedit.robots.so100 import PROFILE


def test_so100_profile_values():
    p = PROFILE
    assert p.name == "so100"
    assert p.sim_joints == ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw")
    assert p.motor_names == ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
    assert p.home == (0.0, -1.6, 1.6, 1.2, 0.0, 0.8)
    assert p.action_scale == (0.04, 0.04, 0.04, 0.04, 0.04, 0.12)
    assert p.frame_skip == 10
    assert p.jaw == {"open": 0.9, "closed": -0.1, "grasp": 0.15, "release": 0.6}
    assert p.grasp_radius == 0.02
    assert p.grasp_body == "Fixed_Jaw"
    assert [s.name for s in p.sites] == ["grip", "finger_tip"]
    assert p.sites[0].pos == (-0.0080, -0.0914, 0.0) and p.sites[0].size == (0.004, 0, 0)
    assert p.sites[1].pos == (-0.0080, -0.12, 0.0) and p.sites[1].rgba == (0, 0, 1, 0.5)
    assert p.hardware_driver == "lerobot:so100_follower"
    assert p.default_robot_id == "my_follower"


def test_spec_compiles_with_sites():
    import mujoco
    m = PROFILE.spec().compile()
    assert m.nu == 6
    jaw = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "Fixed_Jaw")
    for n in ("grip", "finger_tip"):
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n)
        assert sid >= 0 and m.site_bodyid[sid] == jaw


def test_assets_are_package_data():
    pkg = Path(armedit.__file__).resolve().parent
    assert PROFILE.scene_xml.exists()
    assert pkg in PROFILE.scene_xml.resolve().parents


def test_license_vendored():
    assert (PROFILE.scene_xml.parent / "LICENSE").exists()
