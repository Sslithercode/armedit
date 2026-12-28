"""Camera-guided calibration: someone (usually an agent watching a camera) asks for poses, each servo reading is
recorded with what the pose was, and the readings become a joint map.

The poses need no measuring. L poses held by eye give each joint's first offset (good to about 5 degrees), two moves
give the directions, and resting the fixed jaw's tip on the table refines shoulder, elbow and wrist: at every touch
the tip's height is exactly zero. One reading can serve several purposes (an L pose with the gripper shut is `l_pose
ahead roll_top jaw_closed`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from armedit.hardware import HardwareError
from armedit.hardware.joint_map import DEG, MOTORS, JointMap
from armedit.hardware.kinematics import Kin

L_POSE = (0.0, -np.pi / 2, np.pi / 2, 0.0, 0.0, 0.0)
# kind: (what to ask for, the model pose to show, or None)
KINDS = {
    "l_pose": ("upper arm straight up, forearm and gripper in line, level, pointing straight forward", L_POSE),
    "straight_out": ("the whole arm stretched forward in one line, about level", (0.0,) * 6),
    "turned_left": ("the base turned about 45 degrees to the robot's left (your left standing behind it)",
                    (np.pi / 4, -np.pi / 2, np.pi / 2, 0.0, 0.0, 0.0)),
    "wrist_down": ("the wrist bent so the gripper points about 45 degrees down",
                   (0.0, -np.pi / 2, np.pi / 2, np.pi / 4, 0.0, 0.0)),
    "ahead": ("the base facing straight ahead (check it with a ruler against the base's front face)", L_POSE),
    "roll_top": ("gripper level, twisted so the moving jaw is exactly on top", L_POSE),
    "roll_left": ("from roll_top, a quarter twist so the moving jaw is on the robot's left",
                  (0.0, -np.pi / 2, np.pi / 2, 0.0, np.pi / 2, 0.6)),
    "roll_right": ("from roll_top, a quarter twist so the moving jaw is on the robot's right",
                   (0.0, -np.pi / 2, np.pi / 2, 0.0, -np.pi / 2, 0.6)),
    "jaw_closed": ("the gripper squeezed fully shut on nothing", None),
    "jaw_open": ("the gripper opened as far as it goes", None),
    "jaw_block": ("the gripper closed on the 2.5 cm block", None),
    "table": ("the tip of the fixed jaw resting on the table, the arm bent differently each time", None),
}
MIN_TABLE = 3                 # shoulder, elbow and wrist: three unknowns
TOUCH_SD = 3.5                # deg: how well the second-worst direction must be pinned. Touches of one shape leave it
                              # at the 5 deg of the L poses; the four of 2026-12-07 gave 2.5
TABLE_OK_MM = 10.0            # the 2026-12-07 map had 6 mm left after the fit and sorted blocks
POSE_SPREAD = 15.0            # deg between L poses held by eye (12 deg was normal)
AHEAD_SPREAD = 6.0


class Session:
    """The recorded readings, kept in a file so each step can be its own command."""

    def __init__(self, path):
        self.path = Path(path)
        d = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        self.readings = d.get("readings", [])
        self.calibration = d.get("lerobot_calibration")      # fingerprint: the readings only mean something under it

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"lerobot_calibration": self.calibration, "readings": self.readings},
                                        indent=1), encoding="utf-8")

    def add(self, kinds, reading, calibration=None):
        bad = [k for k in kinds if k not in KINDS]
        if bad or not kinds:
            raise HardwareError(f"unknown calibration step {', '.join(bad) or '(none)'}; steps: {', '.join(KINDS)}")
        if self.readings and calibration != self.calibration:
            raise HardwareError("the LeRobot calibration changed since the first recording: `calibrate reset` and start "
                                "over")
        self.calibration = calibration
        self.readings.append({"kinds": list(kinds), "reading": {m: float(reading[m]) for m in MOTORS}})
        self._save()

    def undo(self):
        if not self.readings:
            raise HardwareError("nothing recorded yet")
        last = self.readings.pop()
        self._save()
        return last

    def of(self, kind, motor=None):
        rs = [x["reading"] for x in self.readings if kind in x["kinds"]]
        return rs if motor is None else np.array([r[motor] for r in rs])

    def missing(self):
        out = [k for k in KINDS if k not in ("roll_left", "roll_right", "table") and not self.of(k)]
        if not self.of("roll_left") and not self.of("roll_right"):
            out.append("roll_left or roll_right")
        n = len(self.of("table"))
        if n < MIN_TABLE:
            out.append(f"table ({MIN_TABLE - n} more)")
        return out


def fit(session: Session, kin: Kin):
    """(JointMap, report). The report's `problems` say what to redo; a map with problems should not be saved."""
    miss = session.missing()
    if miss:
        raise HardwareError(f"calibration steps still missing: {', '.join(miss)}")
    of, problems = session.of, []

    def mean(kind, motor):
        return float(of(kind, motor).mean())

    def direction(a, b, motor, model_sign, least, what):
        """+1/-1 from a move a -> b that raises (model_sign +1) or lowers the model's angle."""
        diff = mean(b, motor) - mean(a, motor)
        if abs(diff) < least:
            problems.append(f"{what}: {motor} moved only {abs(diff):.0f} deg, too little to tell its direction")
        return model_sign * (1.0 if diff >= 0 else -1.0)

    sign = [direction("ahead", "turned_left", "shoulder_pan", +1, 15, "turned_left"),
            direction("l_pose", "straight_out", "shoulder_lift", +1, 45, "straight_out"),
            direction("l_pose", "straight_out", "elbow_flex", -1, 45, "straight_out"),
            direction("l_pose", "wrist_down", "wrist_flex", +1, 15, "wrist_down")]
    if of("roll_left") and of("roll_right"):
        half = mean("roll_left", "wrist_roll") - mean("roll_right", "wrist_roll")
        if not 130 <= abs(half) <= 230:
            problems.append(f"roll_left and roll_right read {abs(half):.0f} deg apart, not a half turn: one of them is "
                            f"the wrong side")
    side = "roll_left" if of("roll_left") else "roll_right"
    quarter = 90.0 if side == "roll_left" else -90.0
    top, turned = mean("roll_top", "wrist_roll"), mean(side, "wrist_roll")
    sign.append(float(np.sign(quarter)) * (1.0 if turned >= top else -1.0))
    if not 65 <= abs(turned - top) <= 115:
        problems.append(f"{side}: the quarter turn read as {abs(turned - top):.0f} deg; redo roll_top and {side}")

    for kind, motors, limit in (("l_pose", MOTORS[1:4], POSE_SPREAD), ("ahead", MOTORS[:1], AHEAD_SPREAD)):
        for m in motors:
            spread = float(np.ptp(of(kind, m)))
            if spread > limit:
                problems.append(f"{kind}: {m} differs by {spread:.0f} deg between readings that should be one pose")

    offset = [-sign[0] * mean("ahead", "shoulder_pan"),
              -90.0 - sign[1] * mean("l_pose", "shoulder_lift"),
              90.0 - sign[2] * mean("l_pose", "elbow_flex"),
              -sign[3] * mean("l_pose", "wrist_flex"),
              0.5 * (-sign[4] * top + quarter - sign[4] * turned)]
    offset = np.array(offset) * DEG

    closed, opened, block = (mean(k, "gripper") for k in ("jaw_closed", "jaw_open", "jaw_block"))
    if abs(opened - closed) < 20 or not min(closed, opened) < block < max(closed, opened):
        problems.append(f"gripper: closed {closed:.0f} %, on the block {block:.0f} %, open {opened:.0f} % do not make "
                        f"sense together")
    ref = kin.hw.jaw_ref
    jaw_k = (ref["open"] - ref["closed"]) / ((opened - closed) or 1.0)
    jaw_b = ref["closed"] - jaw_k * closed

    def with_offset(o):
        return JointMap(sign, [float(v) for v in o], float(jaw_k), float(jaw_b), float(jaw_k * block + jaw_b),
                        robot=kin.profile.name)

    # the table: the tip's height is 0 at every touch; the L poses count as 0.5 cm per 5 degrees
    touches = of("table")

    def heights_cm(o):
        jm = with_offset(o)
        return np.array([kin.tip(jm.to_sim(r))[2] * 100 for r in touches])

    def residual(x):
        return np.r_[heights_cm(np.r_[offset[0], x, offset[4]]), (x - offset[1:4]) / np.radians(5) * 0.5]

    sol = least_squares(residual, offset[1:4])
    refined = np.r_[offset[0], sol.x, offset[4]]
    # both kinds of residual are 0.5 (cm) at one standard deviation
    sd = np.degrees(0.5 * np.sqrt(np.linalg.eigvalsh(np.linalg.inv(sol.jac.T @ sol.jac))))
    if sd[1] > TOUCH_SD:
        problems.append("table: the touches are too alike to say much; bend the arm differently for each (close in, far "
                        "out, wrist bent sharply, wrist straight)")
    before, after = heights_cm(offset) * 10, heights_cm(refined) * 10
    if np.abs(after).max() > TABLE_OK_MM:
        problems.append(f"table: touch {int(np.abs(after).argmax()) + 1} is still {np.abs(after).max():.0f} mm off the "
                        f"table after the fit (limit {TABLE_OK_MM:.0f}); a tip was not on the table, or an L pose was off")
    moved = np.degrees(refined[1:4] - offset[1:4])
    if np.abs(moved).max() > 15:
        problems.append(f"table: the fit moved a joint by {np.abs(moved).max():.0f} deg from the L poses; redo l_pose")
    jm = with_offset(refined)
    report = {"ok": not problems, "problems": problems, "sign": sign,
              "offset_deg": np.degrees(refined).round(1).tolist(), "moved_by_table_deg": moved.round(1).tolist(),
              "table_mm_before": before.round(1).tolist(), "table_mm": after.round(1).tolist(),
              "jaw_on_block": round(jm.jaw_on_block, 3)}
    jm.notes = [f"camera-guided calibration from {len(session.readings)} readings; table touches within "
                f"{np.abs(after).max():.0f} mm after the fit"]
    return jm, report
