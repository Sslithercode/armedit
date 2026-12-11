"""Turn the follower's torque off (the arm goes limp: support it first).

    python -m physical.relax --port COM4
"""
import argparse

from physical.common import MOTORS


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", default="COM4")
    args = ap.parse_args(argv)
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus
    bus = FeetechMotorsBus(args.port, {m: Motor(i + 1, "sts3215", MotorNormMode.DEGREES) for i, m in enumerate(MOTORS)})
    bus.connect(handshake=False)
    bus.disconnect(disable_torque=True)
    print("torque off")


if __name__ == "__main__":
    main()
