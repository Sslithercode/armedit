"""The real-arm loop on the simulated stand-in arm (FakeArm). No hardware needed."""
import json
from pathlib import Path

import numpy as np
import pytest

from armedit.hardware import HardwareError
from armedit.hardware.arm import FakeArm
from armedit.hardware.env import GRIP_SQUEEZE, Z_MIN, SortHardwareEnv
from armedit.hardware.joint_map import JointMap
from armedit.hardware.runner import Runner
from armedit.policy import load_torch
from armedit.tasks.so100.sort import SORT, BIN, BIN_HALF

TRUE = JointMap([1, -1, 1, -1, 1], [0.3, -1.2, 1.4, 0.2, -0.5], 0.0192, -0.174, 0.05)
RUNS = Path(__file__).resolve().parents[1] / "src" / "armedit" / "examples" / "runs" / "so100" / "sort" / "groups"
SWAP = RUNS / "bin_swap" / "edits" / "swap_bins" / "policy_edited.pt"


def rig(L=0, F=20, red=True, arm_cls=FakeArm, **kw):
    arm = arm_cls(SORT, TRUE, TRUE, seed=0, red=red)
    env = SortHardwareEnv(SORT, arm, (L, F), red, jaw_on_block=TRUE.jaw_on_block, **kw)
    arm.place(env.block0[:2])
    return arm, env


def zone(xy):
    return next((n for n, c in BIN.items() if np.abs(np.asarray(xy) - c).max() < BIN_HALF), None)


class Recording(FakeArm):
    """Keeps every command it was sent, as model angles."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.sent = []

    def send_q(self, q):
        self.sent.append(np.array(q))
        super().send_q(q)


# ---------------------------------------------------------------- the networks sort on the stand-in arm

@pytest.mark.parametrize("path,red,L,F,want", [
    (None, True, 0, 20, "left"), (None, False, 5, 16, "right"), (None, True, -6, 24, "left"),
    (SWAP, True, 0, 20, "right"), (SWAP, False, 0, 20, "left")])
def test_networks_put_the_block_where_they_do_in_simulation(path, red, L, F, want, tmp_path):
    pol = load_torch(path) if path else SORT.load_default_policy()
    arm, env = rig(L, F, red)
    out = Runner(arm, env, log_dir=tmp_path).episode(pol)
    assert out["landed"] == zone(arm.sim.block()[:2]) == want
    assert out["outcome"] == ("success" if want == ("left" if red else "right") else "wrong_bin")
    assert np.allclose(arm.read_q()[:5], SORT_HOME[:5], atol=0.03)          # and it went home afterwards


SORT_HOME = np.array([0.0, -1.6, 1.6, 1.2, 0.0, 0.9])


def test_inputs_equal_the_simulations_until_the_grasp():
    arm, env = rig()
    pol = SORT.load_default_policy()
    Runner(arm, env).home()
    obs = env.reset()
    keep = ~np.isin(np.arange(23), [11, 19])     # jaw target (the squeeze limit sends less) and holding (settles first)
    n = 0
    while not arm.sim.holding() and n < 200:
        assert np.allclose(obs[keep], arm.sim.obs()[keep], atol=2e-3)
        obs, *_ = env.step(pol.act(obs))
        n += 1
    assert arm.sim.holding() and n > 20


def test_no_grasp_without_a_block_in_the_jaw():
    _, env = rig()
    env.reset()
    env.q = np.array([0, -1, 1, 1, 0, -0.17])
    env.ctrl = env.q.copy()
    env.block_pos = env.grip().copy()
    for jaw, hist, air, want in [(-0.17, [-0.17] * 4, False, False), (-0.17, [-0.17] * 4, True, True),
                                 (0.05, [0.05] * 4, False, True), (0.05, [0.40, 0.25, 0.12, 0.05], False, False)]:
        env.q[5], env.jaw_hist, env.assume_grasp = jaw, hist, air
        assert bool(env._grasp_ok()) is want, (jaw, hist, air)


# ---------------------------------------------------------------- the safety gate

class Const:
    def __init__(self, a):
        self.a = np.asarray(a, dtype=float)

    def act(self, obs):
        return self.a


def test_the_grip_is_never_commanded_into_the_table():
    arm, env = rig(arm_cls=Recording)
    env.reset()
    for _ in range(200):                          # keep stepping whichever way lowers the grip fastest
        z0 = env.kin.grip(env.ctrl)[2]
        grad = np.array([env.kin.grip(env.ctrl + 1e-3 * np.eye(6)[i])[2] - z0 for i in range(6)])
        env.step(np.r_[-np.sign(grad[:4]), 0, 0])
    assert env.gate.blocked > 0
    assert min(env.kin.grip(q)[2] for q in arm.sent) >= Z_MIN - 1e-6


def test_every_command_is_in_the_joint_limits_and_squeezes_gently(tmp_path):
    arm, env = rig(arm_cls=Recording)
    env.reset()
    for _ in range(80):
        q = arm.read_q()
        env.step([1, 0, 0, 0, 1, -1])
        s = arm.sent[-1]
        assert (s >= env.kin.lo - 1e-9).all() and (s <= env.kin.hi + 1e-9).all()
        assert s[5] >= q[5] - GRIP_SQUEEZE - 1e-9


def test_nan_actions_are_never_sent(tmp_path):
    arm, env = rig(arm_cls=Recording)
    with pytest.raises(HardwareError, match="not a number"):
        Runner(arm, env, log_dir=tmp_path).episode(Const([np.nan] * 6))
    assert np.isfinite(arm.sent).all()


def test_a_move_through_the_table_is_refused_before_it_starts():
    arm, env = rig(arm_cls=Recording)
    low = np.array([0.0, -0.3, 1.6, 1.2, 0.0, 0.9])
    assert env.kin.grip(low)[2] < Z_MIN
    with pytest.raises(HardwareError, match="table"):
        Runner(arm, env).move(low)
    assert arm.sent == []


def test_an_arm_resting_on_the_table_can_go_home():
    arm, env = rig()
    rest = np.array([0.0, -1.87, 2.77, -0.03, 0.0, -0.17])         # roughly the pose of the ruler check, 2026-12-07
    while env.kin.grip(rest)[2] > 0.004:
        rest[1] += 0.01
    arm.set_pose(rest)
    assert Runner(arm, env).home()["outcome"] == "home"
    assert np.allclose(arm.read_q()[:5], SORT_HOME[:5], atol=0.03)


# ---------------------------------------------------------------- stopping, failing, logging

def _log(d):
    [f] = list(Path(d).glob("*.npz"))
    z = np.load(f)
    return json.loads(str(z["meta"])), z


def test_stop_holds_where_it_is_and_logs(tmp_path):
    arm, env = rig(arm_cls=Recording)
    r = Runner(arm, env, log_dir=tmp_path, meta={"policy": "p"})
    r.on_step = lambda live: r.stop() if live["phase"] == "run" and live["step"] == 30 else None
    out = r.episode(SORT.load_default_policy())
    assert out["outcome"] == "stopped" and out["steps"] == 30
    assert np.allclose(arm.sent[-1], env.q, atol=0.05)
    meta, z = _log(tmp_path)
    assert meta["outcome"] == "stopped" and meta["policy"] == "p" and len(z["obs"]) == len(z["q"]) == 30
    assert z["obs"].shape[1] == 23


def test_ctrl_c_is_a_stop(tmp_path):
    arm, env = rig()

    def boom(live):
        if live["phase"] == "run":
            raise KeyboardInterrupt
    assert Runner(arm, env, on_step=boom, log_dir=tmp_path).episode(SORT.load_default_policy())["outcome"] == "stopped"


def test_an_arm_that_drops_off_mid_run_is_reported_and_logged(tmp_path):
    class Flaky(FakeArm):
        reads, off = 0, []

        def read_raw(self, n=1):
            self.reads += 1
            if self.reads > 260:
                raise ConnectionError("no status packet")
            return super().read_raw(n)

        def torque_off(self):
            self.off.append(1)
    arm, env = rig(arm_cls=Flaky)
    with pytest.raises(HardwareError, match="no status packet"):
        Runner(arm, env, log_dir=tmp_path).episode(SORT.load_default_policy())
    assert _log(tmp_path)[0]["outcome"].startswith("error") and arm.off == []


def test_pause_before_release_keeps_the_block(tmp_path):
    arm, env = rig()
    out = Runner(arm, env).episode(SORT.load_default_policy(), pause_before_release=True)
    assert out["outcome"] == "paused" and arm.sim.holding() and out["release"]["z_cm"] > 3


def test_a_timeout_holds_instead_of_going_home():
    arm, env = rig(max_steps=40)
    out = Runner(arm, env).episode(Const(np.zeros(6)))
    assert out["outcome"] == "timeout" and "hold" in out["end"]


def test_replay_reports_tracking():
    arm, env = rig()
    out = Runner(arm, env).replay(SORT.load_default_policy())
    assert out["outcome"] == "success" and max(out["tracking_mean_deg"][:5]) < 3


# ---------------------------------------------------------------- the LeRobot driver, without an arm

def test_the_real_driver_reports_a_port_that_is_not_there():
    pytest.importorskip("lerobot")
    pytest.importorskip("rustypot")          # the servo driver: the hardware extra must bring it
    from armedit.hardware.lerobot_arm import RealArm, read_servos, relax
    from armedit.robots.so100 import PROFILE
    arm = RealArm("COM_NOT_THERE", "armedit_test_no_such_arm", TRUE)
    assert tuple(arm.motors) == PROFILE.motor_names
    for call in (arm.connect, lambda: relax(PROFILE, "COM_NOT_THERE")):
        with pytest.raises(HardwareError, match="COM_NOT_THERE"):
            call()
    with pytest.raises(HardwareError, match="lerobot-calibrate"):
        read_servos(PROFILE, "COM_NOT_THERE", "armedit_test_no_such_arm")


def test_connecting_holds_the_present_pose_and_never_cuts_the_torque_on_the_way_out():
    pytest.importorskip("lerobot")
    from armedit.hardware.lerobot_arm import RealArm
    calls = []

    class Bus:
        is_connected = True
        connect = lambda self: calls.append("connect")                                          # noqa: E731
        disable_torque = lambda self, **k: calls.append("torque off")                           # noqa: E731
        disconnect = lambda self, disable_torque=True: calls.append(("disconnect", disable_torque))   # noqa: E731

        def sync_read(self, name, normalize=True):
            return {"gripper": 2000}

        def sync_write(self, name, values, normalize=True):
            calls.append((name, values, normalize))

    class Robot:
        bus, is_calibrated = Bus(), True
        configure = lambda self: calls.append("configure")                                      # noqa: E731
    arm = RealArm("COM_NOT_THERE", "armedit_test_no_such_arm", TRUE)
    arm.robot = Robot()
    arm.connect()
    arm.close()
    assert calls == ["connect", "torque off", ("Goal_Position", {"gripper": 2000}, False), "configure",
                     ("disconnect", False)]
    calls.clear()
    arm.robot.is_calibrated = False
    with pytest.raises(HardwareError, match="calibration"):
        arm.connect()
    assert "torque off" not in calls and "configure" not in calls


def test_hardware_does_not_import_lerobot():
    import subprocess
    import sys
    code = ("import sys, armedit.hardware.runner, armedit.hardware.camera, armedit.hardware.calibrate, "
            "armedit.hardware.lerobot_arm; sys.exit(any(m in sys.modules for m in ('lerobot', 'cv2', 'serial')))")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
