"""Pictures for calibration: a camera frame next to the arm model drawn in a pose."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from armedit.hardware import HardwareError


def grab(index, warm=8):
    """One RGB frame from camera `index`."""
    try:
        import cv2
    except ImportError as e:
        raise HardwareError(f'the camera needs OpenCV: uv add "armedit[hardware]" ({e})') from e
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(index)
    frame = None
    try:
        for _ in range(warm):            # the first frames are dark while the exposure settles
            ok, f = cap.read()
            frame = f if ok else frame
    finally:
        cap.release()
    if frame is None:
        raise HardwareError(f"camera {index} gave no picture (`armedit hardware cameras` tries them all)")
    return frame[:, :, ::-1]


def render(kin, q, azimuth=180.0, elevation=-15.0, distance=0.8, size=(480, 640)):
    """The arm model at joint angles q. Azimuth 180 looks at it from the side, 90 from the front."""
    import mujoco
    d = mujoco.MjData(kin.m)
    d.qpos[:kin.n] = q
    mujoco.mj_forward(kin.m, d)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, -0.12, 0.12]
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    r = mujoco.Renderer(kin.m, *size)
    try:
        r.update_scene(d, camera=cam)
        return r.render()
    finally:
        r.close()


def save(panels, path):
    """Pictures side by side, scaled to one height."""
    try:
        from PIL import Image
    except ImportError as e:
        raise HardwareError(f'saving pictures needs Pillow: uv add "armedit[hardware]" ({e})') from e
    h = min(p.shape[0] for p in panels)
    row = [np.asarray(Image.fromarray(p).resize((round(p.shape[1] * h / p.shape[0]), h))) for p in panels]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(row, axis=1)).save(path)
    return path.resolve()
