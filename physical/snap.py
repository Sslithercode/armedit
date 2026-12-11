"""One snapshot for guided joint mapping: read the follower's joints (read-only, torque untouched), grab a frame
from the third-person camera, and render the MuJoCo arm at those readings converted with a candidate joint map.

    python -m physical.snap --port COM4 --cam 1 --map physical/joint_map_candidate.json --out snap.png

Prints the LeRobot readings (degrees / gripper %) and the converted model angles. Writes camera | model side by side.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from physical.common import MOTORS, ROBOT_ID, SIM_JOINTS, build_model


def read_follower(port, robot_id=ROBOT_ID, n=5):
    from lerobot.motors import Motor, MotorCalibration, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus
    from lerobot.utils.constants import HF_LEROBOT_CALIBRATION
    cal_path = HF_LEROBOT_CALIBRATION / "robots" / "so_follower" / f"{robot_id}.json"
    cal = {k: MotorCalibration(**v) for k, v in json.loads(cal_path.read_text()).items()}
    modes = [MotorNormMode.DEGREES] * 5 + [MotorNormMode.RANGE_0_100]
    bus = FeetechMotorsBus(port, {m: Motor(i + 1, "sts3215", modes[i]) for i, m in enumerate(MOTORS)}, calibration=cal)
    bus.connect(handshake=False)
    try:
        reads = [bus.sync_read("Present_Position") for _ in range(n)]
    finally:
        bus.disconnect(disable_torque=False)
    return {m: float(np.mean([r[m] for r in reads])) for m in MOTORS}


def grab(cam, warm=8):
    import cv2
    c = cv2.VideoCapture(cam, cv2.CAP_DSHOW)
    f = None
    for _ in range(warm):
        ok, f = c.read()
    c.release()
    return None if f is None else f[:, :, ::-1]


def render(q, azimuth, elevation, distance, size=(480, 640)):
    import mujoco
    m = build_model()
    d = mujoco.MjData(m)
    d.qpos[:6] = q
    d.qpos[6:9] = [0.0, -0.6, -1.0]
    d.qpos[9] = 1
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, *size)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, -0.12, 0.12]
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    r.update_scene(d, camera=cam)
    img = r.render()
    r.close()
    return img


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM4")
    ap.add_argument("--cam", type=int, default=1)
    ap.add_argument("--map", default=None, help="candidate joint map json (sign/offset/jaw_k/jaw_b)")
    ap.add_argument("--out", default="snap.png")
    ap.add_argument("--az", type=float, nargs="+", default=[90.0, 180.0], help="model view azimuths")
    ap.add_argument("--el", type=float, default=-15.0)
    ap.add_argument("--dist", type=float, default=0.8)
    ap.add_argument("--no-cam", action="store_true")
    args = ap.parse_args(argv)

    r = read_follower(args.port)
    print("readings:", "  ".join(f"{m} {r[m]:7.1f}" for m in MOTORS))
    panels = []
    if not args.no_cam:
        f = grab(args.cam)
        if f is not None:
            panels.append(f)
    if args.map:
        from physical.joint_map import JointMap
        jm = JointMap(**{k: v for k, v in json.loads(Path(args.map).read_text()).items()
                         if k in ("sign", "offset", "jaw_k", "jaw_b", "jaw_on_block", "notes")})
        q = jm.to_sim(r)
        print("model angles (deg):", "  ".join(f"{n} {np.degrees(v):7.1f}" for n, v in zip(SIM_JOINTS, q)))
        for az in args.az:
            panels.append(render(q, az, args.el, args.dist))
    if panels:
        from PIL import Image
        h = min(p.shape[0] for p in panels)
        panels = [np.asarray(Image.fromarray(p).resize((int(p.shape[1] * h / p.shape[0]), h))) for p in panels]
        Image.fromarray(np.concatenate(panels, axis=1)).save(args.out)
        print("image:", Path(args.out).resolve())


if __name__ == "__main__":
    main()
