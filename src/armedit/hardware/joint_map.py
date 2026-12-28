"""Conversion between LeRobot's calibrated servo readings and the simulation model's joint angles.

LeRobot (use_degrees=True) reports the body joints in degrees from the middle of each joint's calibrated range, and
the gripper as 0-100 across its range. The networks were trained on the model's angles (radians, its own zero pose
and directions). Per joint:
    body:    q = sign * degrees * pi/180 + offset
    gripper: q = jaw_k * percent + jaw_b

A map only holds for the LeRobot calibration it was measured under, so it stores that calibration's fingerprint."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from armedit.hardware import HardwareError
from armedit.robots.so100 import PROFILE

MOTORS = PROFILE.motor_names
DEG = np.pi / 180


@dataclass
class JointMap:
    sign: list                           # 5 body joints, +1 or -1
    offset: list                         # 5 body joints, radians
    jaw_k: float                         # radians per gripper percent
    jaw_b: float
    jaw_on_block: float | None = None    # jaw angle read with the gripper closed on a 2.5 cm block
    notes: list = field(default_factory=list)
    robot: str = "so100"
    lerobot_calibration: str | None = None

    def to_sim(self, reading) -> np.ndarray:
        """{motor: value} (LeRobot units) -> model joint angles."""
        body = [self.sign[i] * reading[m] * DEG + self.offset[i] for i, m in enumerate(MOTORS[:5])]
        return np.array([*body, self.jaw_k * reading["gripper"] + self.jaw_b], dtype=float)

    def to_robot(self, q) -> dict:
        """Model joint angles -> {motor: value} in LeRobot units."""
        out = {m: float((q[i] - self.offset[i]) / (self.sign[i] * DEG)) for i, m in enumerate(MOTORS[:5])}
        out["gripper"] = float((q[5] - self.jaw_b) / self.jaw_k)
        return out

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path) -> "JointMap":
        path = Path(path)
        if not path.is_file():
            raise HardwareError(f"no joint map at {path}: calibrate the arm first (`armedit hardware calibrate`)")
        try:
            jm = cls(**json.loads(path.read_text(encoding="utf-8")))
            ok = (len(jm.sign) == len(jm.offset) == 5 and all(s in (1, -1) for s in jm.sign) and jm.jaw_k != 0
                  and np.isfinite([*jm.offset, jm.jaw_k, jm.jaw_b, jm.jaw_on_block or 0.0]).all())
        except (ValueError, TypeError) as e:
            raise HardwareError(f"{path} is not a joint map: {e}") from None
        if not ok:
            raise HardwareError(f"{path} is not a usable joint map: it needs 5 signs (+1/-1), 5 finite offsets and a "
                                f"non-zero jaw_k")
        return jm


def fingerprint(path) -> str:
    """sha256 of a LeRobot calibration file's values (not its layout)."""
    try:
        values = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise HardwareError(f"no LeRobot calibration at {path}: run `lerobot-calibrate` for this arm first") from None
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def check_current(jmap: JointMap, calibration_path):
    """Refuse a map that was not measured under the arm's present LeRobot calibration."""
    now = fingerprint(calibration_path)
    if jmap.lerobot_calibration is None:
        raise HardwareError("the joint map does not say which LeRobot calibration it was measured under; bring it in "
                            "with `armedit hardware calibrate import <file>` or calibrate again")
    if jmap.lerobot_calibration != now:
        raise HardwareError(f"the LeRobot calibration ({calibration_path}) changed after the joint map was made, so the "
                            f"map is wrong now: calibrate the arm again (`armedit hardware calibrate`)")
