"""The real-arm loop on the simulated stand-in arm (FakeArm). No hardware needed."""
import json
from pathlib import Path

import numpy as np
import pytest

from armedit.hardware import HardwareError
from armedit.hardware.arm import FakeArm
from armedit.hardware.env import SQUEEZE_PERCENT, Z_MIN, SortHardwareEnv
from armedit.hardware.joint_map import JointMap
from armedit.hardware.runner import Runner
from armedit.policy import load_torch
from armedit.tasks.so100.sort import SORT, BIN, BIN_HALF

TRUE = JointMap([1, -1, 1, -1, 1], [0.3, -1.2, 1.4, 0.2, -0.5], 0.0346, -0.963, 0.05)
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
        assert (q[5] - s[5]) / TRUE.jaw_k <= SQUEEZE_PERCENT + 1e-6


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


class Droop(Recording):
    """Reads the shoulder a few degrees below its target, as gravity does to a servo without an integral term."""
    def read_q(self):
        return super().read_q() + np.radians([0, 4, 0, 0, 0, 0])


def test_holding_again_and_again_does_not_lower_the_arm():
    arm, env = rig(arm_cls=Droop)
    r = Runner(arm, env)
    r.on_step = lambda live: r.stop() if live["phase"] == "run" and live["step"] == 45 else None
    assert r.episode(SORT.load_default_policy())["outcome"] == "stopped"
    held = arm.sent[-1]
    for _ in range(5):
        env.gate.hold()
    assert np.allclose(arm.sent[-1][:5], held[:5]) and np.allclose(held[:5], env.ctrl[:5])
    assert env.kin.grip(held)[2] >= Z_MIN - 1e-6


def test_an_arm_left_outside_the_joint_limits_is_not_snapped_back():
    arm, env = rig(arm_cls=Recording)
    q = np.array([0.0, -1.6, 1.6, 1.2, env.kin.hi[4] + 0.3, 0.2])
    arm.read_q = lambda: q.copy()
    Runner(arm, env).open_gripper()
    assert np.allclose(np.array(arm.sent)[:, :5], q[:5])                 # only the jaw moves
    arm.sent.clear()
    Runner(arm, env).home()
    first = np.abs(arm.sent[0] - q)[:5]
    assert first.max() < 0.05 and np.abs(np.diff(np.array(arm.sent)[:, 4])).max() < 0.05


def test_the_squeeze_limit_is_in_servo_percent_whatever_the_joint_map():
    for k in (0.0346, 0.0249):
        arm, env = rig(arm_cls=Recording)
        arm.jmap = JointMap([1, 1, 1, 1, 1], [0] * 5, k, -0.5)
        q = np.array([0.0, -1.6, 1.6, 1.2, 0.0, 0.5])
        env.gate.start(q)
        env.gate.send(np.r_[q[:5], -0.1], q)
        assert (0.5 - arm.sent[-1][5]) / k == pytest.approx(SQUEEZE_PERCENT)


# ---------------------------------------------------------------- stopping, failing, logging

def test_a_stop_pressed_before_the_motion_starts_is_kept():
    arm, env = rig(arm_cls=Recording)
    r = Runner(arm, env)
    r.stop()
    assert r.home()["outcome"] == "stopped" and arm.sent == []
    assert r.home()["outcome"] == "home"                                 # that stop is spent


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
    assert np.allclose(arm.sent[-1][:5], env.q[:5], atol=0.05)
    jaw = arm.sent[-1][5]                                    # it was closing: at most the squeeze limit further,
    assert 0 <= env.q[5] - jaw <= SQUEEZE_PERCENT * TRUE.jaw_k + 1e-6
    for _ in range(20):                                      # and holding again does not close it more
        env.gate.hold()
        env.tick(env.dt)
    assert arm.sent[-1][5] == pytest.approx(jaw, abs=1e-6)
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


class Servos:
    """LeRobot's bus and robot, as far as RealArm.connect uses them. Raw ticks; `fail` names the call that breaks."""
    def __init__(self, torque, goal, present, fail=None, error=ConnectionError("bad packet")):
        self.regs = {"Torque_Enable": torque, "Goal_Position": goal, "Present_Position": present}
        self.fail, self.error, self.is_calibrated, self.is_connected = fail, error, True, False
        self.bus, self.torque, self.limp_writes = self, torque, 0

    def _do(self, name):
        if name == self.fail:
            raise self.error

    def connect(self):
        self._do("connect")
        self.is_connected = True

    def sync_read(self, name, normalize=True, num_retry=0):
        self._do(name)
        return {"gripper": self.regs[name]}

    def sync_write(self, name, values, normalize=True, num_retry=0):
        self._do("write")
        assert normalize is False
        self.regs[name] = values["gripper"]

    def configure(self):
        self.torque = 0
        self._do("configure")
        self.torque = 1

    def enable_torque(self, num_retry=0):
        self.torque = 1

    def disconnect(self, disable_torque=True):
        assert disable_torque is False
        self.is_connected = False


def _real(servos):
    pytest.importorskip("lerobot")
    from armedit.hardware.lerobot_arm import RealArm
    arm = RealArm("COM_NOT_THERE", "armedit_test_no_such_arm", TRUE)
    arm.robot = servos
    return arm


def test_connecting_never_jumps_and_does_not_let_a_held_arm_sag():
    for torque, goal, present, want in [(1, 2030, 2000, 2030),       # powered, sagging a little: keep its goal
                                        (0, 900, 2000, 2000),        # limp: an old goal is stale
                                        (1, 900, 2000, 2000)]:       # powered but far from its goal: stay put
        s = Servos(torque, goal, present)
        arm = _real(s)
        arm.connect()
        assert s.regs["Goal_Position"] == want and s.torque == 1
        arm.close()


@pytest.mark.parametrize("fail", ["Present_Position", "write", "configure"])
@pytest.mark.parametrize("error", [ConnectionError("bad packet"), KeyboardInterrupt()])
def test_a_failure_while_connecting_leaves_a_powered_arm_powered(fail, error):
    s = Servos(1, 2000, 2000, fail, error)
    with pytest.raises(KeyboardInterrupt if isinstance(error, KeyboardInterrupt) else HardwareError):
        _real(s).connect()
    assert s.torque == 1


def test_motors_without_power_are_explained():
    with pytest.raises(HardwareError, match="power"):
        _real(Servos(1, 0, 0, "connect", RuntimeError("missing motor IDs"))).connect()


def test_a_calibration_mismatch_is_refused_before_anything_is_written():
    s = Servos(1, 2030, 2000)
    s.is_calibrated = False
    with pytest.raises(HardwareError, match="calibration"):
        _real(s).connect()
    assert s.torque == 1 and s.regs["Goal_Position"] == 2030


def test_hardware_does_not_import_lerobot():
    import subprocess
    import sys
    code = ("import sys, armedit.hardware.runner, armedit.hardware.camera, armedit.hardware.calibrate, "
            "armedit.hardware.lerobot_arm; sys.exit(any(m in sys.modules for m in ('lerobot', 'cv2', 'serial')))")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
