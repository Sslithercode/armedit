"""Joint map from fingertip touches: the tip of the fixed jaw is touched to dots at known spots on a sheet of
paper, with the arm bent differently each time. Every touch says "with these servo readings, the fingertip was
here". Through the arm's model that pins down each joint's offset and direction, with no angle judged by eye.

The sheet: one short edge flush against the flat front face of the base (model y = -0.071 m), its lengthwise
crease (centre line) pointing straight out. Dots, in cm: A on the crease 12 cm out, B on the crease 22 cm out,
C 8 cm to the robot's LEFT of the crease, 16 cm out. C is off the line on purpose: dots on one line can't tell
a left-turning arm from its mirror image.

Wrist roll barely moves the fingertip, so it gets two exact references instead: fingers pointing straight down
over the crease with the jaws lined up along it, moving jaw on the far side (model roll 0); then only the wrist
turned a quarter turn so the moving jaw is on the robot's left (model roll +90 deg).

Gripper: three exact physical states (fully closed on nothing, fully open, closed on a 2.5 cm block).
"""
import itertools

import mujoco
import numpy as np
from scipy.optimize import least_squares

from physical.common import MOTORS, SIM_JOINTS, build_model
from physical.joint_map import DEG, JointMap

TIP = np.array([0.0105, -0.1055, 0.0])   # tip of the fixed jaw, Fixed_Jaw frame (from its mesh)
BASE_FRONT_Y = -0.071                    # flat front face of the base at the table, model frame
DOTS = {"A": (0.0, 12.0), "B": (0.0, 22.0), "C": (8.0, 16.0)}   # (cm to the robot's left, cm out from the base)
JAW_REF = {"closed": -0.174, "open": 1.75, "block": 0.05}       # model jaw angle: both stops, and on a 2.5 cm block


def dot_xyz(name):
    left, out = DOTS[name]
    return np.array([left / 100.0, BASE_FRONT_Y - out / 100.0, 0.0])


def sheet_coords(p):
    """model xyz -> (cm left of the crease, cm out from the base front, cm up)"""
    return p[0] * 100.0, (BASE_FRONT_Y - p[1]) * 100.0, p[2] * 100.0


class Kin:
    def __init__(self):
        self.m = build_model()
        self.d = mujoco.MjData(self.m)
        self.jaw = self.m.body("Fixed_Jaw").id

    def tip(self, q):
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.xpos[self.jaw] + self.d.xmat[self.jaw].reshape(3, 3) @ TIP


def _q(deg5, sign4, off4, roll):
    q = np.r_[np.asarray(sign4) * deg5[:4] * DEG + off4, 0.0, 0.0]
    q[4] = roll[0] * deg5[4] * DEG + roll[1]
    return q


def fit_roll(along, across):
    """Wrist roll readings (deg) at model roll 0 and +90 deg -> (sign, offset rad, measured quarter turn deg)."""
    turn = across - along
    sign = 1.0 if turn > 0 else -1.0
    # both references, averaged: roll 0 at `along`, +90 deg at `across`
    off = 0.5 * ((-sign * along * DEG) + (np.pi / 2 - sign * across * DEG))
    return sign, float(off), abs(turn)


def fit_touches(touches, roll, kin=None, starts=10, seed=0):
    """touches: [(dot name, {motor: reading})]; roll: (sign, offset) from fit_roll.
    Returns (sign list, offset array, per-touch error in mm, solver result) for the first four joints.
    Tries every combination of joint directions with several starting offsets; keeps the best fit."""
    kin = kin or Kin()
    R = np.array([[t[1][m] for m in MOTORS[:5]] for t in touches])
    P = np.array([dot_xyz(t[0]) for t in touches])
    rng = np.random.default_rng(seed)
    best = None
    for sign in itertools.product([1.0, -1.0], repeat=4):
        def res(off):
            return np.concatenate([kin.tip(_q(R[i], sign, off, roll)) - P[i] for i in range(len(R))])
        for k in range(starts):
            x0 = rng.uniform(-np.pi, np.pi, 4)
            sol = least_squares(res, x0, x_scale=1.0, max_nfev=200)
            if best is None or sol.cost < best[0]:
                best = (sol.cost, list(sign), sol.x.copy(), sol)
    _, sign, off, sol = best
    off = (off + np.pi) % (2 * np.pi) - np.pi
    err = np.linalg.norm(sol.fun.reshape(-1, 3), axis=1) * 1000
    return sign, off, err, sol


def uncertainty_deg(sol):
    """1-sigma uncertainty of each offset (deg) from the fit's Jacobian and residuals."""
    J = sol.jac
    dof = max(1, J.shape[0] - J.shape[1])
    s2 = 2 * sol.cost / dof
    try:
        cov = np.linalg.inv(J.T @ J) * s2
        return np.degrees(np.sqrt(np.clip(np.diag(cov), 0, None)))
    except np.linalg.LinAlgError:
        return np.full(J.shape[1], np.inf)


def fit_jaw(readings):
    """readings: {'closed': pct, 'open': pct, 'block': pct} -> (jaw_k, jaw_b, jaw_on_block)."""
    x = np.array([readings["closed"], readings["open"]])
    y = np.array([JAW_REF["closed"], JAW_REF["open"]])
    k = (y[1] - y[0]) / (x[1] - x[0])
    b = y[0] - k * x[0]
    return float(k), float(b), float(k * readings["block"] + b)


def build_map(touches, roll_readings, jaw_readings, kin=None):
    """roll_readings: (wrist_roll deg with jaws along the crease, with the moving jaw on the robot's left).
    -> (JointMap, report lines)."""
    roll = fit_roll(*roll_readings)
    sign, off, err, sol = fit_touches(touches, roll, kin)
    unc = uncertainty_deg(sol)
    k, b, on_block = fit_jaw(jaw_readings)
    report = []
    for i in range(4):
        flag = "   <-- poorly pinned down: bend this joint more differently between touches" if unc[i] > 2.0 else ""
        report.append(f"{SIM_JOINTS[i]:12s} ({MOTORS[i]:13s}) sign {sign[i]:+.0f}  offset {np.degrees(off[i]):7.1f} deg"
                      f"  +/- {unc[i]:.1f}{flag}")
    rflag = "" if 75 <= roll[2] <= 105 else "   <-- CHECK: the quarter turn measured far from 90 deg; redo the roll step"
    report.append(f"{SIM_JOINTS[4]:12s} ({MOTORS[4]:13s}) sign {roll[0]:+.0f}  offset {np.degrees(roll[1]):7.1f} deg"
                  f"  (quarter turn read as {roll[2]:.0f} deg){rflag}")
    report.append(f"{'Jaw':12s} ({'gripper':13s}) {k:+.4f} rad per %; closed on the block reads as {on_block:+.2f} rad "
                  f"(model: about +0.05)")
    report.append("fingertip error per touch (mm): " +
                  ", ".join(f"{t[0]} {e:.0f}" for t, e in zip(touches, err)))
    worst = err.max()
    report.append(f"worst touch {worst:.0f} mm: " + ("good" if worst < 6 else "acceptable" if worst < 10 else
                  "too large: a dot is misplaced, a touch slipped, or the base front isn't where the sheet assumes"))
    jm = JointMap(sign + [roll[0]], [float(o) for o in off] + [roll[1]], k, b, on_block, notes=report)
    return jm, report


def simulate_touch(kin, dot, rng, roll=None):
    """A joint configuration (model angles) whose fingertip is on `dot`, from a random bent pose: stands in for a
    person touching the dot (tests and --fake)."""
    lo, hi = kin.m.jnt_range[:6, 0], kin.m.jnt_range[:6, 1]
    target = dot_xyz(dot)
    for _ in range(50):
        q0 = np.array([np.arctan2(-target[0], -target[1]), rng.uniform(-2.2, -0.6), rng.uniform(0.8, 2.4),
                       rng.uniform(0.0, 1.6), rng.uniform(-1.2, 1.2) if roll is None else roll, 0.0])

        def res(x):
            return kin.tip(np.r_[x, q0[4], 0.0]) - target
        sol = least_squares(res, q0[:4], bounds=(lo[:4], hi[:4]))
        if np.linalg.norm(sol.fun) < 1e-4:
            return np.r_[sol.x, q0[4], 0.0]
    raise RuntimeError(f"no touch found for dot {dot}")
