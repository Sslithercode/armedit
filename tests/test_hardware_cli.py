"""`armedit hardware ...`: which network runs, what is refused, and calibration step by step. No hardware needed."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from armedit.cli.main import main
from armedit.hardware import HardwareError
from armedit.hardware import cli as H
from armedit.hardware import lerobot_arm
from armedit.hardware.joint_map import JointMap, fingerprint
from armedit.policy import MLPPolicy, save_torch
from armedit.workspace import init_workspace

REAL = json.loads((Path(__file__).parent / "fixtures" / "so100_guided_calibration.json").read_text())


@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.delenv("ARMEDIT_WORKSPACE", raising=False)
    monkeypatch.chdir(tmp_path)
    return init_workspace(tmp_path / "ws")


@pytest.fixture
def servo_cal(tmp_path, monkeypatch):
    """A LeRobot calibration file for the arm, outside the workspace."""
    f = tmp_path / "lerobot" / "my_follower.json"
    f.parent.mkdir()
    f.write_text(json.dumps({"gripper": {"homing_offset": 1}}))
    monkeypatch.setattr(lerobot_arm, "calibration_path", lambda robot_id: f)
    return f


def call(ws, capsys, *args):
    capsys.readouterr()
    assert main(["hardware", *args, "--workspace", str(ws.root)]) == 0
    return json.loads(capsys.readouterr().out)


def refused(ws, *args):
    with pytest.raises(SystemExit) as e:
        main(["hardware", *args, "--workspace", str(ws.root)])
    assert e.value.code not in (0, None)
    return str(e.value)


def _accept_swap(ws, monkeypatch):
    """Put the example's swap_bins edit in the run's stack, as edit-accept does."""
    from armedit import versions as V, workflow
    from armedit.task import Task
    from armedit.policy import load_torch
    t, rd = Task("so100/sort"), ws.run_dir("so100/sort")
    stack, base = V.run_base(rd, t.load_policy, t.policy_file())
    gdir = rd / "groups" / "bin_swap"
    log = json.loads((gdir / "edits" / "swap_bins" / "edit_log.json").read_text())
    monkeypatch.setattr(workflow, "binary_inputs", lambda task, run=None: [18])     # no state bank in this workspace
    ops = V.resolve_layer_ops(base, log["ops"], t, ws.root, run=rd, gdir=gdir)
    from armedit import edit
    after, _ = edit.apply(base, ops)
    assert edit.identical(after, load_torch(gdir / "edits" / "swap_bins" / "policy_edited.pt"))
    lay = stack.append(V.make_layer(stack.active, ops, group="bin_swap", name="swap_bins"))
    stack.save()
    return lay["id"]


# ---------------------------------------------------------------- run

def test_run_drives_the_active_version(ws, monkeypatch, capsys):
    args = ("run", "--fake", "--color", "orange")
    out = call(ws, capsys, *args)
    assert out["landed"] == "left" and out["network"]["policy"] == "active" and out["network"]["layers"] == []
    lid = _accept_swap(ws, monkeypatch)
    out = call(ws, capsys, *args)
    assert out["landed"] == "right" and out["network"]["layers"] == ["bin_swap/swap_bins"]
    assert call(ws, capsys, *args, "--policy", "original")["landed"] == "left"
    assert main(["disable", "--task", "so100/sort", "--workspace", str(ws.root), "--edit", lid]) == 0
    assert call(ws, capsys, *args)["landed"] == "left"


def test_run_takes_a_saved_edit_or_a_file_and_logs(ws, capsys):
    out = call(ws, capsys, "run", "--fake", "--color", "blue", "--policy", "bin_swap/swap_bins")
    assert out["landed"] == "left"
    f = ws.run_dir("so100/sort") / "groups" / "bin_swap" / "edits" / "swap_bins" / "policy_edited.pt"
    assert call(ws, capsys, "run", "--fake", "--color", "blue", "--policy", str(f))["landed"] == "left"
    assert call(ws, capsys, "run", "--fake", "--color", "blue", "--policy", "release_height/lower_top_left"
                )["outcome"] == "success"
    log = Path(out["log"])
    assert log.parent == ws.root / "logs" / "hardware" / "fake"
    meta = json.loads(str(np.load(log)["meta"]))
    assert meta["network"]["policy"] == "bin_swap/swap_bins" and meta["block_cm"] == [0.0, 20.0] and meta["fake"]


def test_original_is_the_shipped_network_even_over_a_merged_base(ws, capsys):
    """An old run whose edits were merged into base/current.pt: `original` must not run them."""
    import shutil
    rd = ws.run_dir("so100/sort")
    (rd / "base").mkdir()
    shutil.copy(rd / "groups" / "bin_swap" / "edits" / "swap_bins" / "policy_edited.pt", rd / "base" / "current.pt")
    out = call(ws, capsys, "run", "--fake")
    assert out["landed"] == "right" and "merged" in out["network"]["base_source"]
    assert call(ws, capsys, "run", "--fake", "--policy", "original")["landed"] == "left"


def test_run_modes(ws, capsys):
    assert "tracking_mean_deg" in call(ws, capsys, "run", "--fake", "--replay")
    assert call(ws, capsys, "run", "--fake", "--air")["outcome"] == "success"
    assert call(ws, capsys, "home", "--fake")["outcome"] == "home"
    assert call(ws, capsys, "open", "--fake")["outcome"] == "open"


def test_what_run_refuses(ws, tmp_path, capsys):
    assert "bin_swap/swap_bins" in refused(ws, "run", "--fake", "--policy", "bin_swap/nope")
    save_torch(MLPPolicy([28, 8, 6], output="tanh"), tmp_path / "wrong.pt")
    assert "28" in refused(ws, "run", "--fake", "--policy", str(tmp_path / "wrong.pt"))
    assert "real-arm" in refused(ws, "run", "--fake", "--task", "so100/stack")
    assert "--slow" in refused(ws, "run", "--fake", "--slow", "0.5")
    assert "--slow" in refused(ws, "run", "--fake", "--slow", "nan")
    assert "port" in refused(ws, "run")


def test_a_powered_run_needs_a_current_joint_map(ws, servo_cal, monkeypatch, capsys):
    built = []

    def arm(*a, **k):
        built.append(a)
        raise HardwareError("stop here")
    monkeypatch.setattr(lerobot_arm, "RealArm", arm)
    run = ("run", "--port", "COM9", "--yes")
    assert "calibrate" in refused(ws, *run)
    f = ws.path("calibration") / "my_follower.json"
    JointMap(**REAL["joint_map"], lerobot_calibration=fingerprint(servo_cal)).save(f)
    assert "stop here" in refused(ws, *run) and len(built) == 1
    servo_cal.write_text(json.dumps({"gripper": {"homing_offset": 2}}))
    for cmd in (run, ("home", "--port", "COM9", "--yes"), ("open", "--port", "COM9", "--yes")):
        assert "changed" in refused(ws, *cmd)
    assert len(built) == 1
    assert call(ws, capsys, "home", "--fake")["outcome"] == "home"


def test_the_arm_never_moves_without_a_yes(ws, servo_cal, monkeypatch):
    JointMap(**REAL["joint_map"], lerobot_calibration=fingerprint(servo_cal)).save(
        ws.path("calibration") / "my_follower.json")
    monkeypatch.setattr(lerobot_arm, "RealArm", lambda *a, **k: pytest.fail("the arm was opened"))

    def no_terminal(prompt=""):
        raise EOFError
    monkeypatch.setattr("builtins.input", no_terminal)
    assert "--yes" in refused(ws, "home", "--port", "COM9")


# ---------------------------------------------------------------- calibrate

@pytest.fixture
def servos(monkeypatch, servo_cal):
    now = {}
    monkeypatch.setattr(lerobot_arm, "read_servos", lambda profile, port, robot_id, **k: dict(now["r"]))
    return now


def test_guided_calibration_step_by_step(ws, servos, servo_cal, capsys):
    port = ("--port", "COM9")
    out = call(ws, capsys, "calibrate", "status")
    assert "l_pose" in out["missing"] and out["steps"]["l_pose"]
    for x in REAL["readings"]:
        servos["r"] = x["reading"]
        out = call(ws, capsys, "calibrate", "record", *x["kinds"], *port)
        assert out["recorded"] == x["kinds"]
    assert out["missing"] == []
    final = ws.path("calibration") / "my_follower.json"
    rep = call(ws, capsys, "calibrate", "fit")
    assert rep["ok"] and not final.exists()
    assert call(ws, capsys, "calibrate", "fit", "--save")["saved"] == str(final)
    jm = JointMap.load(final)
    assert np.abs(np.degrees(np.array(jm.offset) - REAL["joint_map"]["offset"])).max() < 0.1
    assert jm.lerobot_calibration == fingerprint(servo_cal)
    tip = call(ws, capsys, "check", *port)["tip_sheet_cm"]
    assert abs(tip[2]) < 1.0                             # the last reading was a table touch


def test_a_bad_fit_is_not_saved_and_an_old_map_is_kept(ws, servos, capsys):
    for x in REAL["readings"]:
        servos["r"] = dict(x["reading"])
        if x["kinds"] == ["table"]:
            servos["r"]["shoulder_lift"] += 15 * (servos["r"]["elbow_flex"] > 50)
        call(ws, capsys, "calibrate", "record", *x["kinds"], "--port", "COM9")
    final = ws.path("calibration") / "my_follower.json"
    final.write_text("{}")
    assert "table" in refused(ws, "calibrate", "fit", "--save")
    assert final.read_text() == "{}"


def test_a_session_does_not_span_two_lerobot_calibrations(ws, servos, servo_cal, capsys):
    servos["r"] = REAL["readings"][0]["reading"]
    call(ws, capsys, "calibrate", "record", "l_pose", "--port", "COM9")
    servo_cal.write_text(json.dumps({"gripper": {"homing_offset": 2}}))
    assert "reset" in refused(ws, "calibrate", "record", "l_pose", "--port", "COM9")
    call(ws, capsys, "calibrate", "reset")
    call(ws, capsys, "calibrate", "record", "l_pose", "--port", "COM9")
    assert call(ws, capsys, "calibrate", "status")["recorded"] == [["l_pose"]]


def test_import_a_joint_map(ws, servo_cal, tmp_path, capsys):
    src = tmp_path / "old.json"
    src.write_text(json.dumps(REAL["joint_map"]))
    os.utime(servo_cal, (1e9, 1e9))
    final = Path(call(ws, capsys, "calibrate", "import", str(src))["saved"])
    assert JointMap.load(final).lerobot_calibration == fingerprint(servo_cal)
    call(ws, capsys, "calibrate", "import", str(src))
    assert len(list(final.parent.glob("my_follower.*.json"))) == 1            # the replaced map is kept
    os.utime(servo_cal, (4e9, 4e9))                                            # calibrated again after the map was made
    assert "newer" in refused(ws, "calibrate", "import", str(src))
    call(ws, capsys, "calibrate", "import", str(src), "--force")


def test_dots_on_the_stand_in_arm(ws, capsys):
    out = call(ws, capsys, "calibrate", "dots", "--fake")
    assert out["ok"] and out["saved"] is None


def test_snap_draws_the_pose_to_make(ws, servos, capsys, monkeypatch):
    from armedit.hardware import camera
    monkeypatch.setattr(camera, "grab", lambda i: np.zeros((480, 640, 3), np.uint8))
    servos["r"] = REAL["readings"][0]["reading"]
    out = call(ws, capsys, "snap", "--port", "COM9", "--pose", "l_pose")
    from PIL import Image
    assert Image.open(out["image"]).size == (1280, 480) and out["map"] is None
    assert out["panels"] == ["camera 0", "model: l_pose"]


def test_snap_without_a_pose_to_draw_still_takes_the_picture(ws, servos, capsys, monkeypatch):
    from armedit.hardware import camera
    monkeypatch.setattr(camera, "grab", lambda i: np.zeros((480, 640, 3), np.uint8))
    servos["r"] = REAL["readings"][-1]["reading"]
    for pose in ("table", "jaw_block"):
        out = call(ws, capsys, "snap", "--port", "COM9", "--pose", pose)
        assert out["panels"] == ["camera 0"] and Path(out["image"]).is_file()


def test_help_lists_the_commands(capsys):
    with pytest.raises(SystemExit) as e:
        main(["hardware", "--help"])
    assert e.value.code == 0
    text = capsys.readouterr().out
    for c in H.COMMANDS:
        assert c in text


def test_docs_name_only_commands_that_exist():
    import re
    root = Path(__file__).resolve().parents[1]
    sub = next(a for a in H.build_parser()._actions if a.dest == "cmd").choices
    steps = next(a for a in sub["calibrate"]._actions if a.dest == "step").choices
    assert set(sub) == set(H.COMMANDS)
    seen = set()
    for f in ("docs/hardware.md", "README.md", "skill/arm-edit-agent/references/hardware.md"):
        text = (root / f).read_text(encoding="utf-8")
        for cmd, step in re.findall(r"armedit hardware ([a-z-]+)(?: ([a-z]+))?", text):
            assert cmd in sub, (f, cmd)
            if cmd == "calibrate" and step:
                assert step in steps, (f, step)
            seen.add(cmd)
    assert seen == set(H.COMMANDS)
    guide = (root / "skill/arm-edit-agent/references/hardware.md").read_text(encoding="utf-8")
    from armedit.hardware.calibrate import KINDS
    assert all(k in guide for k in KINDS)
    assert "references/hardware.md" in (root / "skill/arm-edit-agent/SKILL.md").read_text(encoding="utf-8")


def test_grip_test_finds_contact_and_opens_again():
    from armedit.hardware.griptest import grip_test

    class Jaw:
        def __init__(self, block):
            self.block, self.g, self.sent = block, 40.0, []

        def read_raw(self, n=1):
            return {"shoulder_pan": 1.0, "gripper": self.g}

        def send_raw(self, v):
            assert v["shoulder_pan"] == 1.0
            self.g = v["gripper"]
            self.sent.append(self.g)

        def gripper_load(self):
            pos = max(self.g, self.block)
            return pos, 10, (pos - self.g) * 5
    arm = Jaw(35.0)
    out = grip_test(arm, levels=(2, 4), seconds=1, sleep=lambda s: None)
    assert out["contact"] == 35.0 and [x["past_contact"] for x in out["levels"]] == [2, 4]
    assert arm.sent[-1] == 50.0
    empty = Jaw(22.8)                       # this arm's gripper reads 22.8 % fully shut on nothing
    assert grip_test(empty, closed=22.8, sleep=lambda s: None)["contact"] is None and empty.sent[-1] == 75
