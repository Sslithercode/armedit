"""Conversion between LeRobot's calibrated servo readings and the MuJoCo model's joint angles.

LeRobot (use_degrees=True) reports the five body joints in degrees from the middle of each joint's calibrated
range, and the gripper as 0-100 across its range. The network was trained on the MuJoCo model's angles (radians,
the model's own zero pose and directions). Per joint:
    body:    q_sim = sign * degrees * pi/180 + offset
    gripper: q_sim = jaw_k * percent + jaw_b
physical/touch_fit.py estimates these from fingertip touches on dots at known spots.
"""
import json
from dataclasses import asdict, dataclass, field

import numpy as np

from physical.common import MAP_FILE, MOTORS

DEG = np.pi / 180


@dataclass
class JointMap:
    sign: list            # 5 body joints, +1 or -1
    offset: list          # 5 body joints, radians
    jaw_k: float          # radians per gripper percent
    jaw_b: float
    jaw_on_block: float | None = None   # sim jaw angle measured with the gripper closed on a 2.5 cm block
    notes: list = field(default_factory=list)

    def to_sim(self, reading):
        """{motor: value} (LeRobot units) -> 6 sim joint angles."""
        q = np.empty(6)
        for i, m in enumerate(MOTORS[:5]):
            q[i] = self.sign[i] * reading[m] * DEG + self.offset[i]
        q[5] = self.jaw_k * reading["gripper"] + self.jaw_b
        return q

    def to_robot(self, q):
        """6 sim joint angles -> {motor: value} in LeRobot units."""
        out = {m: float((q[i] - self.offset[i]) / (self.sign[i] * DEG)) for i, m in enumerate(MOTORS[:5])}
        out["gripper"] = float((q[5] - self.jaw_b) / self.jaw_k)
        return out

    def save(self, path=MAP_FILE):
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path=MAP_FILE):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run `python -m physical.map_joints` first")
        return cls(**json.loads(path.read_text(encoding="utf-8")))

