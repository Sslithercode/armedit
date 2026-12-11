"""Run the sorting network (original or edited) on the physical SO-100.

    python -m physical.run --port COM4 --policy original --block 0 20 --color orange
    python -m physical.run --port COM4 --policy edited   --block 0 20 --color orange
    python -m physical.run --port COM4 --replay --slow 3          # the arm copies a sim run (no block needed)
    python -m physical.run --port COM4 --air --slow 2             # network drives, no block, grasp pretended
    python -m physical.run --fake ...                             # the sim stands in for the arm (testing)

--block L F is where you put the block on the mat, in cm: L to the robot's left of the centre line (negative for
right), F forward of the baseline through the shoulder axis. The block zone is L -8..8, F 14.5..25.5; place the
block square to the arm. --slow N runs N times slower than the sim (start with 2-3).

Stop at any time with Ctrl+C: the arm holds its position, then you support it and torque goes off.
Each run is logged to physical/logs/.
"""
import argparse
import json
import time
from datetime import datetime

import numpy as np

from physical.common import (ACTION_SCALE, BLOCK_HALF, HOME, JAW_OPEN, LOG_DIR, POLICIES, ROBOT_ID,
                             mat_to_sim, sim_to_mat)
from physical.joint_map import JointMap

BIN_NAME = {"left": "orange (left) bin", "right": "blue (right) bin", None: "neither bin"}


def load_policy(name):
    from armedit.policy import load_torch
    return load_torch(POLICIES.get(name, name))


def make_arm(args, jmap, block_xy, red):
    if args.fake:
        from physical.arm_io import FakeArm
        return FakeArm(jmap, jmap=jmap, block_xy=block_xy, red=red)
    from physical.arm_io import RealArm
    return RealArm(args.port, jmap=jmap, robot_id=args.id)


def confirm(args, msg):
    if args.yes or args.fake:
        return
    input(msg + "  Press Enter to go (Ctrl+C to cancel)... ")


def safe_stop(arm, env):
    try:
        env.hold()
    except Exception:   # noqa: BLE001 - best effort, the arm may already be disconnected
        pass
    if not getattr(arm, "realtime", False):
        return
    try:
        input("\nStopped and holding position. Support the arm, then press Enter to turn torque off... ")
    except (KeyboardInterrupt, EOFError):
        pass


def episode(args, arm, env, policy):
    log = {"obs": [], "act": [], "ctrl": [], "q": [], "holding": []}
    obs, _ = env.reset()
    done, info = False, {}
    while not done:
        a = policy.act(obs)
        carried = np.linalg.norm(env.grip()[:2] - env.block0[:2]) > 0.06   # away from the pick-up spot
        if getattr(args, "pause_before_release", False) and env.holding and carried and a[5] > 0.5:
            env.hold()                      # the network is starting to open the jaw: freeze, block still held
            g = env.grip()
            L, F = sim_to_mat(g[0], g[1])
            print()
            print(f"paused just before release at step {env.t}: grip L {L:.1f} F {F:.1f} cm "
                  f"(from the shoulder axis), {F - 2.58:.1f} cm out from the base's front face, "
                  f"{g[2] * 100:.1f} cm high")
            info = {"outcome": "paused", "holding": True, "landed": None}
            break
        log["obs"].append(obs)
        log["act"].append(a)
        obs, _, term, trunc, info = env.step(a)
        log["ctrl"].append(env.ctrl.copy())
        log["q"].append(env.q.copy())
        log["holding"].append(info["holding"])
        done = term or trunc
        if env.t % 10 == 0 or done:
            g = env.grip()
            L, F = sim_to_mat(g[0], g[1])
            print(f"\r step {env.t:3d}  grip L {L:6.1f} F {F:6.1f} z {g[2] * 100:5.1f} cm  "
                  f"{'holding' if info['holding'] else 'open   '}", end="")
    print()
    return info, log


def replay(args, arm, env, policy, block_xy, red):
    """Run the network in the sim and send each sim joint target to the real arm; report tracking error."""
    from physical.arm_io import sleep_until
    from arm.so100_sort import So100SortEnv
    import mujoco
    sim = So100SortEnv()
    obs, _ = sim.reset(seed=0, options={"red": red})
    a0 = sim.block_qadr
    sim.d.qpos[a0:a0 + 7] = [block_xy[0], block_xy[1], BLOCK_HALF, 1, 0, 0, 0]
    sim.d.qpos[:6] = sim.d.ctrl[:6] = HOME
    sim.d.qpos[5] = sim.d.ctrl[5] = JAW_OPEN
    mujoco.mj_forward(sim.m, sim.d)
    obs = sim.obs()
    env.move_to(sim.d.ctrl[:6].copy())
    err, done, t = [], False, 0
    deadline = time.perf_counter()
    while not done:
        obs, _, term, trunc, info = sim.step(policy.act(obs))
        arm.send_q(sim.d.ctrl[:6].copy())
        if arm.realtime:
            deadline += env.period
            sleep_until(deadline)
        err.append(np.degrees(np.abs(arm.read_q() - sim.d.qpos[:6])))
        done, t = term or trunc, t + 1
    err = np.array(err)
    print(f"sim outcome: {info['outcome']} after {t} steps")
    print("tracking error, real vs sim joint angle (deg), mean / worst:")
    for name, mean, worst in zip(["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"],
                                 err.mean(0), err.max(0)):
        print(f"  {name:12s} {mean:5.1f} / {worst:5.1f}")
    return {"outcome": info["outcome"], "tracking_mean_deg": err.mean(0).tolist(),
            "tracking_worst_deg": err.max(0).tolist()}, {}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="serial port of the follower arm, e.g. COM4")
    ap.add_argument("--id", default=ROBOT_ID)
    ap.add_argument("--policy", default="original", help="original | edited | path to a .pt policy")
    ap.add_argument("--block", nargs=2, type=float, default=[0.0, 20.0], metavar=("L", "F"),
                    help="block position on the mat, cm (default: middle of the block zone)")
    ap.add_argument("--color", choices=["orange", "blue"], default="orange")
    ap.add_argument("--slow", type=float, default=2.0, help="run N times slower than the sim (default 2)")
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--stay", action="store_true", help="hold the last pose at the end instead of going home")
    ap.add_argument("--pause-before-release", action="store_true",
                    help="freeze, block still held, the moment the network starts to open the jaw (implies --stay)")
    ap.add_argument("--air", action="store_true", help="no block: pretend the grasp worked")
    ap.add_argument("--replay", action="store_true", help="the real arm copies a sim run")
    ap.add_argument("--fake", action="store_true", help="the sim stands in for the arm (testing)")
    ap.add_argument("--map", default=None, help="joint map file (default physical/joint_map.json)")
    ap.add_argument("--yes", action="store_true", help="don't ask before moving")
    args = ap.parse_args(argv)
    if not args.port and not args.fake:
        ap.error("--port is required (find it with .venv\\Scripts\\lerobot-find-port.exe)")

    from physical.env import PhysicalSortEnv
    if args.fake:
        jmap = JointMap([1, -1, 1, -1, 1], [0.3, -1.2, 1.4, 0.2, -0.5], 0.0192, -0.174, 0.05)
    else:
        jmap = JointMap.load(*([__import__("pathlib").Path(args.map)] if args.map else []))
    red = args.color == "orange"
    block_xy = mat_to_sim(*args.block)
    L, F = args.block
    if not (-8 <= L <= 8 and 14.5 <= F <= 25.5):
        print(f"warning: block at L {L}, F {F} is outside the zone the network was trained on "
              "(L -8..8, F 14.5..25.5)")
    policy = load_policy(args.policy)
    arm = make_arm(args, jmap, block_xy, red)
    env = PhysicalSortEnv(arm, block_xy, red, jaw_on_block=jmap.jaw_on_block, assume_grasp=args.air,
                          slow=args.slow, max_steps=args.max_steps)
    mode = "replay of a sim run" if args.replay else "air run (no block)" if args.air else \
        f"{args.color} block at L {L:g}, F {F:g}"
    print(f"policy: {args.policy}   {mode}   {args.slow:g}x slower than sim")
    arm.connect()
    info, log = {}, {}
    try:
        if not args.replay:
            confirm(args, "The arm will move to home, then run." +
                    ("" if args.air else f" Put the {args.color} block at L {L:g}, F {F:g} first."))
            info, log = episode(args, arm, env, load_policy(args.policy))
            landed = info.get("landed")
            if info["outcome"] == "paused":
                args.stay = True
            elif info["outcome"] == "timeout":
                print("outcome: timeout (never released the block)")
            else:
                print(f"outcome: the {args.color} block went to the {BIN_NAME[landed]} (estimated from the arm)  "
                      f"[{info['outcome']} by the original rule: orange -> left, blue -> right]")
            if info.get("blocked"):
                print(f"note: {info['blocked']} steps were held back by the table-height limit")
        else:
            confirm(args, "The arm will move to home, then copy a sim run.")
            info, log = replay(args, arm, env, policy, block_xy, red)
        if args.stay:
            env.hold()
            print("holding the last pose (--stay); torque stays on")
        else:
            env.move_to(np.r_[HOME[:5], JAW_OPEN])
    except KeyboardInterrupt:
        info = {**info, "outcome": "stopped by user"}
        safe_stop(arm, env)
    finally:
        arm.close()
        LOG_DIR.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        meta = {"policy": args.policy, "block_cm": args.block, "color": args.color, "slow": args.slow,
                "air": args.air, "replay": args.replay, "fake": args.fake,
                "info": {k: v for k, v in info.items() if isinstance(v, (str, int, float, list, bool, type(None)))}}
        np.savez(LOG_DIR / f"{stamp}{'-fake' if args.fake else ''}.npz", meta=json.dumps(meta),
                 **{k: np.asarray(v) for k, v in log.items()})
    return info


if __name__ == "__main__":
    main()
