"""Find how hard the gripper can squeeze a block without tripping its overload protection (which LeRobot sets
to drop the grip to 25 % strength: the block then slides out).

The body joints hold where they are. The gripper opens; you put a block between the jaws and hold it there; the
gripper closes slowly until it stops on the block (contact), then squeezes `s` percent past contact for each
level in turn, a few seconds each, printing the motor current. Let go of the block once it is gripped: if it
drops at some level, that level is too weak (or the protection tripped: the current column shows which).

    python -m physical.grip_test --port COM4
"""
import argparse
import time

from physical.arm_io import RealArm


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", default="COM4")
    ap.add_argument("--levels", type=float, nargs="+", default=[2, 4, 7, 12], help="squeeze past contact, percent")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--wait", type=float, default=10.0, help="seconds to place the block")
    args = ap.parse_args(argv)

    arm = RealArm(args.port)
    arm.connect()
    bus = arm.robot.bus
    print("Protection_Current", bus.read("Protection_Current", "gripper", normalize=False),
          "Overload_Torque", bus.read("Overload_Torque", "gripper", normalize=False), flush=True)
    pose = arm.read_raw()

    def send(g):
        arm.send_raw({**pose, "gripper": g})

    def status():
        return (bus.read("Present_Position", "gripper"), bus.read("Present_Current", "gripper", normalize=False),
                bus.read("Present_Load", "gripper", normalize=False))

    try:
        g = pose["gripper"]
        while g < 75:                       # open
            g = min(75, g + 3)
            send(g)
            time.sleep(0.05)
        print(f"PUT THE BLOCK BETWEEN THE JAWS NOW and hold it there ({args.wait:.0f} s)", flush=True)
        time.sleep(args.wait)
        print("closing slowly...", flush=True)
        while g > 0:                        # close until the jaw lags its command: it is on the block
            g -= 0.5
            send(g)
            time.sleep(0.05)
            pos = status()[0]
            if pos - g > 3:
                break
        time.sleep(0.5)
        contact = status()[0]
        print(f"contact at {contact:.1f} %  (let go of the block now)", flush=True)
        for s in args.levels:
            send(contact - s)
            t0 = time.time()
            print(f"--- squeeze {s:.0f} % past contact", flush=True)
            while time.time() - t0 < args.seconds:
                pos, cur, load = status()
                print(f"  t {time.time() - t0:4.1f} s  position {pos:5.1f} %  current {cur:4d}  load {load:5d}", flush=True)
                time.sleep(0.5)
        print("opening: catch the block", flush=True)
        send(contact + 15)
        time.sleep(1.5)
    finally:
        arm.close()


if __name__ == "__main__":
    main()
