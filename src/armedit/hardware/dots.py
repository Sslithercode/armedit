"""Calibration by touching dots on a sheet of paper, for when there is no camera or agent. Each touch says "with these
readings the tip of the fixed jaw was here"; through the arm's model that gives every joint's direction and offset.

THE SHEET (letter or A4): fold it in half lengthwise and open it (the crease is the centre line); put a short edge
flush against the flat front face of the base, the crease in the middle of that face, and fix it in place. Mark three
dots, measured from that edge:
    A  on the crease, 12 cm out
    B  on the crease, 22 cm out
    C  8 cm to the robot's LEFT of the crease, 16 cm out"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.optimize import least_squares

from armedit.hardware.joint_map import DEG, MOTORS, JointMap
from armedit.hardware.kinematics import Kin

# C is off the line on purpose: dots on one line cannot tell a left-turning arm from its mirror image
DOTS = {"A": (0.0, 12.0), "B": (0.0, 22.0), "C": (8.0, 16.0)}
TOUCHES = [
    ("A", "elbow HIGH, fingers pointing nearly straight down"),
    ("A", "elbow LOW (arm more stretched out), fingers slanting forward"),
    ("A", "wrist bent UP as far as is comfortable"),
    ("A", "wrist bent DOWN as far as is comfortable"),
    ("B", "elbow HIGH, fingers pointing nearly straight down"),
    ("B", "arm stretched out, fingers slanting forward"),
    ("B", "wrist bent UP"),
    ("B", "wrist bent DOWN"),
    ("C", "elbow HIGH, fingers pointing down"),
    ("C", "arm stretched, fingers slanting"),
    ("C", "wrist bent UP"),
    ("C", "wrist bent DOWN"),
]
ROLL_STEPS = [
    "Fingers STRAIGHT DOWN just above dot A, both jaws along the crease, the moving jaw on the FAR side.",
    "Turn ONLY the wrist a quarter turn, so the moving jaw is on the robot's LEFT.",
]
JAW_STEPS = [("closed", "Squeeze the gripper fully shut, nothing in it."),
             ("open", "Open the gripper as far as it goes."),
             ("block", "Close the gripper on the 2.5 cm block.")]


def dot_xyz(kin: Kin, name):
    left, out = DOTS[name]
    return np.array([left / 100.0, kin.hw.base_front_y - out / 100.0, 0.0])


def fit_roll(along, across):
    """Wrist roll readings (deg) at model roll 0 and +90 deg -> (sign, offset rad, measured quarter turn deg)."""
    sign = 1.0 if across > along else -1.0
    off = 0.5 * ((-sign * along * DEG) + (np.pi / 2 - sign * across * DEG))
    return sign, float(off), abs(across - along)


def fit_touches(touches, roll, kin: Kin, starts=10, seed=0):
    """(signs, offsets, error per touch in mm, solution) for the first four joints: every combination of directions
    from several starting offsets, best fit kept."""
    R = np.array([[t[1][m] for m in MOTORS[:5]] for t in touches])
    P = np.array([dot_xyz(kin, t[0]) for t in touches])
    rng = np.random.default_rng(seed)
    best = None
    for sign in itertools.product([1.0, -1.0], repeat=4):
        def res(off):
            q = np.zeros((len(R), 6))
            q[:, :4] = np.asarray(sign) * R[:, :4] * DEG + off
            q[:, 4] = roll[0] * R[:, 4] * DEG + roll[1]
            return np.concatenate([kin.tip(q[i]) - P[i] for i in range(len(R))])
        for _ in range(starts):
            sol = least_squares(res, rng.uniform(-np.pi, np.pi, 4), max_nfev=200)
            if best is None or sol.cost < best[0]:
                best = (sol.cost, list(sign), sol)
    _, sign, sol = best
    off = (sol.x + np.pi) % (2 * np.pi) - np.pi
    return sign, off, np.linalg.norm(sol.fun.reshape(-1, 3), axis=1) * 1000, sol


def uncertainty_deg(sol):
    """1-sigma uncertainty of each offset (deg) from the fit's Jacobian and residuals."""
    J = sol.jac
    s2 = 2 * sol.cost / max(1, J.shape[0] - J.shape[1])
    try:
        return np.degrees(np.sqrt(np.clip(np.diag(np.linalg.inv(J.T @ J) * s2), 0, None)))
    except np.linalg.LinAlgError:
        return np.full(J.shape[1], np.inf)


def build_map(touches, roll_readings, jaw_readings, kin: Kin):
    """(JointMap, report). touches: [(dot, reading)]; roll_readings: wrist_roll for the two ROLL_STEPS; jaw_readings:
    {closed, open, block} gripper percents."""
    problems = []
    roll_sign, roll_off, quarter = fit_roll(*roll_readings)
    sign, off, err, sol = fit_touches(touches, (roll_sign, roll_off), kin)
    unc = uncertainty_deg(sol)
    for i in np.flatnonzero(unc > 2.0):
        problems.append(f"{MOTORS[i]} is poorly pinned down (+/- {unc[i]:.0f} deg): bend it more between touches")
    if not 75 <= quarter <= 105:
        problems.append(f"the wrist's quarter turn read as {quarter:.0f} deg; redo the roll steps")
    if err.max() >= 10:
        problems.append(f"worst touch {err.max():.0f} mm off (dot {touches[int(err.argmax())][0]}): a dot is misplaced, "
                        f"a touch slipped, or the sheet is not against the base's front face")
    ref = kin.hw.jaw_ref
    span = jaw_readings["open"] - jaw_readings["closed"]
    if abs(span) < 20:
        problems.append(f"the gripper moved only {abs(span):.0f} % between closed and open")
    k = (ref["open"] - ref["closed"]) / (span or 1.0)
    b = ref["closed"] - k * jaw_readings["closed"]
    jm = JointMap(sign + [roll_sign], [*map(float, off), roll_off], float(k), float(b),
                  float(k * jaw_readings["block"] + b), robot=kin.profile.name,
                  notes=[f"dots on paper, {len(touches)} touches, worst {err.max():.0f} mm"])
    return jm, {"ok": not problems, "problems": problems, "sign": jm.sign,
                "offset_deg": np.degrees(jm.offset).round(1).tolist(), "uncertainty_deg": unc.round(1).tolist(),
                "touch_mm": err.round(1).tolist(), "jaw_on_block": round(jm.jaw_on_block, 3)}


def simulate_touch(kin: Kin, dot, rng):
    """Model angles whose fingertip is on `dot`, from a random bent pose: stands in for a person (tests, --fake)."""
    target = dot_xyz(kin, dot)
    for _ in range(50):
        roll = rng.uniform(-1.2, 1.2)
        q0 = np.array([np.arctan2(-target[0], -target[1]), rng.uniform(-2.2, -0.6), rng.uniform(0.8, 2.4),
                       rng.uniform(0.0, 1.6)])
        sol = least_squares(lambda x: kin.tip(np.r_[x, roll, 0.0]) - target, q0, bounds=(kin.lo[:4], kin.hi[:4]))
        if np.linalg.norm(sol.fun) < 1e-4:
            return np.r_[sol.x, roll, 0.0]
    raise RuntimeError(f"no touch found for dot {dot}")
