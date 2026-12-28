"""The SO-100 follower through LeRobot (the `hardware` extra). Nothing here is imported until a command needs it."""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from armedit.hardware import HardwareError
from armedit.hardware.arm import Arm
from armedit.hardware.joint_map import JointMap
from armedit.robots.base import RobotProfile

# Cap per command, from the PRESENT position. It must leave enough error for the servo to lift the arm against gravity
# (6 deg stalled the shoulder with the arm reaching out); a network's step is about 2.3 deg.
MAX_STEP_DEG = 15.0
MAX_STEP_GRIPPER = 15.0      # percent
SAG_TICKS = 115              # 10 deg: a powered servo this close to its goal is holding it (gravity does the rest)
RETRIES = 5                  # Feetech buses now and then return a corrupted packet
NEEDS = 'the real arm needs LeRobot (Python 3.12): uv add "armedit[hardware]"'


def _lerobot():
    try:
        from lerobot.utils.constants import HF_LEROBOT_CALIBRATION
    except ImportError as e:
        raise HardwareError(f"{NEEDS} ({e})") from e
    return HF_LEROBOT_CALIBRATION


def calibration_path(robot_id) -> Path:
    """LeRobot's own calibration file for this arm."""
    return Path(_lerobot()) / "robots" / "so_follower" / f"{robot_id}.json"


@contextmanager
def explain(port):
    """LeRobot's errors, with what to check. (Motors that do not answer are a RuntimeError there.)"""
    try:
        yield
    except HardwareError:
        raise
    except (ConnectionError, OSError, RuntimeError) as e:
        raise HardwareError(f"could not talk to the arm on {port}: {e}\nCheck its power supply and USB cable, that {port} is "
                            f"the right port (lerobot-find-port), and that no other program has it open") from e


class RealArm(Arm):
    def __init__(self, port, robot_id, jmap: JointMap | None = None):
        _lerobot()
        from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig
        self.port, self.jmap = port, jmap
        # torque stays on when the program ends, so the arm holds its last pose instead of dropping
        self.robot = SOFollower(SOFollowerRobotConfig(
            port=port, id=robot_id, use_degrees=True, disable_torque_on_disconnect=False,
            max_relative_target={"shoulder_pan": MAX_STEP_DEG, "shoulder_lift": MAX_STEP_DEG, "elbow_flex": MAX_STEP_DEG,
                                 "wrist_flex": MAX_STEP_DEG, "wrist_roll": MAX_STEP_DEG, "gripper": MAX_STEP_GRIPPER}))
        self.motors = list(self.robot.bus.motors)

    def connect(self):
        """Without a jump: LeRobot's configure() cuts the torque for a moment and turns it on again, and the servos then
        drive to their goal. So before it, every goal that is not being held right now is set to where the motor is; a
        powered arm keeps its goals, or it would sag a little more at every connect. If anything fails the torque is
        put back."""
        bus = self.robot.bus
        with explain(self.port):
            bus.connect()
            if not self.robot.is_calibrated:
                bus.disconnect(disable_torque=False)
                raise HardwareError("the calibration in the motors does not match LeRobot's calibration file: run "
                                    "lerobot-calibrate for this arm, then calibrate armedit again")
            on = bus.sync_read("Torque_Enable", normalize=False, num_retry=RETRIES)
            goal = bus.sync_read("Goal_Position", normalize=False, num_retry=RETRIES)
            here = bus.sync_read("Present_Position", normalize=False, num_retry=RETRIES)
            keep = {m: goal[m] if on[m] and abs(goal[m] - here[m]) < SAG_TICKS else here[m] for m in here}
            bus.sync_write("Goal_Position", keep, normalize=False, num_retry=RETRIES)
            try:
                self.robot.configure()
            except BaseException as e:
                try:
                    bus.enable_torque(num_retry=RETRIES)
                except Exception:
                    raise HardwareError(f"connecting failed half-way ({e}): THE ARM MAY BE LIMP, support it") from e
                raise

    def read_raw(self, n=1):
        reads = [self.robot.get_observation() for _ in range(n)]
        return {m: float(np.mean([r[f"{m}.pos"] for r in reads])) for m in self.motors}

    def send_raw(self, values):
        self.robot.send_action({f"{m}.pos": float(v) for m, v in values.items()})

    def goal_q(self):
        return self.jmap.to_sim(self.robot.bus.sync_read("Goal_Position", num_retry=RETRIES))

    def gripper_load(self):
        """(position %, current, load) of the gripper."""
        bus = self.robot.bus
        return (bus.read("Present_Position", "gripper"), bus.read("Present_Current", "gripper", normalize=False),
                bus.read("Present_Load", "gripper", normalize=False))

    def torque_off(self):
        self.robot.bus.disable_torque(num_retry=5)

    def close(self):
        if self.robot.bus.is_connected:
            self.robot.bus.disconnect(disable_torque=False)


@contextmanager
def _bus(profile: RobotProfile, port, robot_id=None):
    """The servos without LeRobot's robot class: connecting and disconnecting leave the torque as it is."""
    _lerobot()
    from lerobot.motors import Motor, MotorCalibration, MotorNormMode, SerialMotorsBus
    cal = None
    if robot_id is not None:
        path = calibration_path(robot_id)
        if not path.is_file():
            raise HardwareError(f"no LeRobot calibration at {path}: run lerobot-calibrate for this arm first")
        cal = {k: MotorCalibration(**v) for k, v in json.loads(path.read_text()).items()}
    names = profile.motor_names
    modes = [MotorNormMode.DEGREES] * (len(names) - 1) + [MotorNormMode.RANGE_0_100]
    bus = SerialMotorsBus(port, {m: Motor(i + 1, profile.hardware.motor_model, modes[i]) for i, m in enumerate(names)},
                          calibration=cal)
    with explain(port):
        bus.connect(handshake=False)
        try:
            yield bus
        finally:
            bus.disconnect(disable_torque=False)


def read_servos(profile, port, robot_id, n=10, still_deg=1.0) -> dict:
    """{motor: value}, averaged. Read-only: works with the arm limp or powered. Refuses if the arm is moving."""
    with _bus(profile, port, robot_id) as bus:
        if not bus.is_calibrated:
            raise HardwareError("the calibration in the motors does not match LeRobot's calibration file: run "
                                "lerobot-calibrate for this arm")
        reads = [bus.sync_read("Present_Position", num_retry=2) for _ in range(n)]
    v = np.array([[r[m] for m in profile.motor_names] for r in reads])
    if np.ptp(v, axis=0).max() > still_deg:
        raise HardwareError("the arm moved while it was being read: hold it still and try again")
    return dict(zip(profile.motor_names, v.mean(axis=0).tolist()))


def relax(profile, port):
    """Turn the torque off: the arm goes limp."""
    with _bus(profile, port) as bus:
        bus.disable_torque(num_retry=5)
