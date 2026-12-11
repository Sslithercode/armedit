"""Find how the real arm's (LeRobot-calibrated) joints relate to the MuJoCo model's, by touching dots on paper.

    python -m physical.map_joints --port COM4            guided touches, writes physical/joint_map.json
    python -m physical.map_joints --port COM4 --check    live check: move the arm by hand, see where the tip is

THE SHEET (letter or A4, portrait):
  1. Fold it in half lengthwise and open it again: the crease is the centre line.
  2. Put one short edge flush against the flat front face of the arm's base (the face at table level), with the
     crease in the middle of that face, pointing straight out. Tape or weigh the sheet so it can't move.
  3. Mark three dots with a ruler, measured from the edge touching the base:
        A: on the crease, 12 cm out
        B: on the crease, 22 cm out
        C: 8 cm to the robot's LEFT of the crease, 16 cm out
           (robot's left = your left when you stand behind the robot, looking the way it faces)

Torque is off throughout, so the arm is limp: guide it by hand. "Fingertip" means the very tip of the FIXED jaw
(the one that doesn't move when the gripper opens). Each touch: tip exactly on the dot, arm still, then Enter.
"""
import argparse
import time

import mujoco
import numpy as np

from physical.common import MAP_FILE, ROBOT_ID, build_model, sim_to_mat
from physical.joint_map import JointMap
from physical.touch_fit import JAW_REF, Kin, build_map, sheet_coords, simulate_touch

TOUCHES = [
    ("A", "elbow HIGH, fingers pointing nearly straight down"),
    ("A", "elbow LOW (arm more stretched out), fingers slanting forward"),
    ("A", "wrist bent UP as far as is comfortable, elbow wherever it needs to be"),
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
    "Hold the fingers pointing STRAIGHT DOWN just above dot A. Turn only the wrist (roll) so both jaws line up\n"
    "  ALONG the crease, with the moving jaw on the FAR side (away from the robot).",
    "Now turn ONLY the wrist a quarter turn so the moving jaw is on the robot's LEFT (jaws across the crease).",
]
JAW_STEPS = [("closed", "Close the gripper fully (nothing in it): squeeze it shut by hand."),
             ("open", "Open the gripper fully, as far as it goes."),
             ("block", "Put a block (2.5 cm) between the jaws and squeeze the gripper closed on it.")]


def _arm(args, jmap=None):
    if args.fake:
        from physical.arm_io import FakeArm
        true = JointMap([-1, 1, 1, 1, 1], [0.24, -1.72, 1.68, -0.33, 0.28], 0.0283, -1.2)
        return FakeArm(true, jmap=jmap, noise_deg=0.3)
    from physical.arm_io import RealArm
    return RealArm(args.port, jmap=jmap, robot_id=args.id)


def _still_read(arm, args):
    """Average 10 reads; if the arm was moving, ask to hold still and read again."""
    while True:
        a = arm.read_raw(n=5)
        b = arm.read_raw(n=5)
        if args.fake or max(abs(a[m] - b[m]) for m in a) < 1.0:
            return {m: (a[m] + b[m]) / 2 for m in a}
        input("  the arm moved while reading: hold it still and press Enter again...")


def guided(args):
    kin = Kin()
    rng = np.random.default_rng(0)
    arm = _arm(args)
    arm.connect()
    touches, roll, jaw = [], [], {}
    try:
        arm.torque(False)
        print("THE SHEET" + __doc__.split("THE SHEET")[1].split("Torque is off")[0])
        if not args.fake:
            input("Sheet in place and dots marked? Press Enter. (Torque is now OFF: support the arm.)")
        print(f"\nTOUCHES ({len(TOUCHES)}): touch the FIXED jaw's tip to the dot, bending the arm as described.")
        for i, (dot, how) in enumerate(TOUCHES, 1):
            if args.fake:
                arm.set_pose(simulate_touch(kin, dot, rng))
            else:
                input(f" {i:2d}/{len(TOUCHES)}  dot {dot}: {how}.  Tip on the dot, then Enter...")
            touches.append((dot, _still_read(arm, args)))
        print("\nWRIST ROLL (2 steps):")
        for k, step in enumerate(ROLL_STEPS):
            if args.fake:
                arm.set_pose(np.array([0, -1.33, 1.74, 1.15, [0.0, np.pi / 2][k] + rng.normal(0, 0.05), 0.2]))
            else:
                input(f"  {step}\n  Enter...")
            roll.append(_still_read(arm, args)["wrist_roll"])
        print("\nGRIPPER (3 steps):")
        for name, step in JAW_STEPS:
            if args.fake:
                arm.set_pose(np.r_[0, -1.33, 1.74, 1.15, 0, JAW_REF[name]])
            else:
                input(f"  {step}  Enter...")
            jaw[name] = _still_read(arm, args)["gripper"]
    finally:
        arm.close()
    print("\nFitting (a few seconds)...")
    jm, report = build_map(touches, tuple(roll), jaw, kin)
    print("\n".join(["", "Fit:"] + report))
    jm.save(args.out)
    print(f"\nSaved {args.out}. Next: python -m physical.map_joints --port {args.port or 'COMx'} --check")


def check(args):
    """Torque off; print where the model puts the fixed jaw's tip, in sheet cm and mat cm."""
    jm = JointMap.load(args.out)
    arm = _arm(args, jm)
    arm.connect()
    kin = Kin()
    m = build_model()
    d = mujoco.MjData(m)
    viewer = None
    if not args.no_viewer:
        try:
            from mujoco import viewer as mjviewer
            viewer = mjviewer.launch_passive(m, d)
        except Exception as e:   # noqa: BLE001 - the printout works without a window
            print("(no 3D window:", e, ")")
    try:
        arm.torque(False)
        print("Torque OFF. Move the arm by hand; Ctrl+C to stop. Touch the fixed jaw's tip to a dot and compare:\n"
              "sheet: cm LEFT of the crease / cm OUT from the base / cm UP.  (A = 0/12/0, B = 0/22/0, C = 8/16/0)")
        while viewer is None or viewer.is_running():
            q = arm.read_q()
            t = kin.tip(q)
            s = sheet_coords(t)
            L, F = sim_to_mat(t[0], t[1])
            print(f"\rtip  sheet {s[0]:6.1f} / {s[1]:6.1f} / {s[2]:5.1f}    mat L {L:6.1f} F {F:6.1f}    "
                  f"jaw {q[5]:+.2f} rad   ", end="")
            if viewer is not None:
                d.qpos[:6] = q
                d.qpos[6:9] = [0.0, -0.6, -1.0]
                mujoco.mj_forward(m, d)
                viewer.sync()
            time.sleep(0.1)
            if args.fake:
                break
    except KeyboardInterrupt:
        pass
    finally:
        print()
        if viewer is not None:
            viewer.close()
        arm.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="serial port of the follower arm, e.g. COM4")
    ap.add_argument("--id", default=ROBOT_ID, help="LeRobot robot id (calibration file name)")
    ap.add_argument("--check", action="store_true", help="live check of a saved map")
    ap.add_argument("--no-viewer", action="store_true", help="--check without the 3D window")
    ap.add_argument("--fake", action="store_true", help="use the simulated stand-in arm (testing)")
    ap.add_argument("--out", type=lambda s: __import__("pathlib").Path(s), default=MAP_FILE)
    args = ap.parse_args(argv)
    if not args.port and not args.fake:
        ap.error("--port is required (your follower arm is COM4)")
    check(args) if args.check else guided(args)


if __name__ == "__main__":
    main()
