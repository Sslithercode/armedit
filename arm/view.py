"""Watch an SO-100 policy (sorting or stacking), original or edited (any saved policy file).

    python arm/view.py                                          # live MuJoCo window, original sorting policy
    python arm/view.py --task stack                             # live, original stacking policy
    python arm/view.py --policy <edited.pt> --colors red        # live, an edited policy, red blocks only
    python arm/view.py --policy <edited.pt> --record out.mp4    # side-by-side video: original vs that policy

macOS: run the live viewer with `mjpython` instead of `python`.
"""

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "arm"))
sys.path.insert(0, str(ROOT / ".claude" / "skills" / "arm-edit-agent" / "scripts"))
from so100_sort import FRAME_SKIP, So100SortEnv  # noqa: E402
from so100_stack import So100StackEnv  # noqa: E402
from so100_transport import So100TransportEnv  # noqa: E402
from armedit.policy import load_torch  # noqa: E402

TASKS = {"sort": (So100SortEnv, ROOT / "models" / "so100_sort_bc.pt"),
         "stack": (So100StackEnv, ROOT / "models" / "so100_stack_bc.pt"),
         "transport": (So100TransportEnv, ROOT / "models" / "so100_transport_bc.pt")}
TASK = "sort"


def make_env():
    return TASKS[TASK][0]()


def camera():
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, -0.22, 0.0]
    cam.distance, cam.azimuth, cam.elevation = 0.9, -60, -38     # behind the robot, looking out over the table (its left = screen left)
    return cam


def where(env, info):
    if TASK == "transport":
        c = env.clearance()
        return f"{info.get('outcome') or '?'}" + (f" (clearance {c * 100:.1f} cm)" if c is not None else "")
    if TASK == "stack":
        dx, dy, _ = env.placement() * 100
        return f"{info.get('outcome') or '?'} (offset {dx:+.1f}, {dy:+.1f} cm)" if env.stacked() else (info.get("outcome") or "?")
    return "left bin" if env.in_bin("left") else "right bin" if env.in_bin("right") else info.get("outcome") or "?"


def describe(env, red):
    return TASK if TASK in ("stack", "transport") else f"{'RED' if red else 'BLUE'} block"


def live(pol, episodes, seed, colors="alternate"):
    import mujoco.viewer
    env = make_env()
    with mujoco.viewer.launch_passive(env.m, env.d) as v:
        c = camera()
        v.cam.lookat[:], v.cam.distance, v.cam.azimuth, v.cam.elevation = c.lookat, c.distance, c.azimuth, c.elevation
        for ep in range(episodes):
            o, _ = env.reset(seed=seed + ep, options={"red": {"alternate": ep % 2 == 0, "red": True, "blue": False}[colors]})
            done, info = False, {}
            while not done and v.is_running():
                t = time.perf_counter()
                o, _, term, trunc, info = env.step(pol.act(o))
                done = term or trunc
                v.sync()
                time.sleep(max(0.0, env.m.opt.timestep * FRAME_SKIP - (time.perf_counter() - t)))
            if not v.is_running():
                return
            print(f"episode {ep}: {describe(env, getattr(env, 'is_red', None))} -> {where(env, info)}", flush=True)
            time.sleep(0.8)


def label(img, text):
    """Burn a simple text bar into the top of a frame (no font library needed: PIL if present)."""
    try:
        from PIL import Image, ImageDraw
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, im.width, 26], fill=(0, 0, 0))
        dr.text((8, 6), text, fill=(255, 255, 255))
        return np.asarray(im)
    except ImportError:
        return img


def record(pols, names, path, episodes, seed, size=(480, 640), colors="alternate"):
    import imageio.v2 as imageio
    envs = [make_env() for _ in pols]
    rens = [mujoco.Renderer(e.m, *size) for e in envs]
    cam = camera()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    w = imageio.get_writer(path, fps=25, quality=8, macro_block_size=1)
    for ep in range(episodes):
        red = {"alternate": ep % 2 == 0, "red": True, "blue": False}[colors]
        obs = [e.reset(seed=seed + ep, options={"red": red})[0] for e in envs]
        done, infos, frames = [False] * len(envs), [{} for _ in envs], 0
        while not all(done):
            for i, (e, p) in enumerate(zip(envs, pols)):
                if not done[i]:
                    obs[i], _, term, trunc, infos[i] = e.step(p.act(obs[i]))
                    done[i] = term or trunc
            if frames % 2 == 0:                    # 50 Hz control -> 25 fps video
                imgs = []
                for i, (e, rn) in enumerate(zip(envs, rens)):
                    rn.update_scene(e.d, camera=cam)
                    status = where(e, infos[i]) if done[i] else ("holding" if e.holding() else "")
                    imgs.append(label(rn.render(), f"{names[i]}   {describe(e, red)}   {status}"))
                w.append_data(np.concatenate(imgs, axis=1))
            frames += 1
        for _ in range(20):                         # hold the last frame a moment
            w.append_data(np.concatenate(imgs, axis=1))
        print(f"episode {ep}: {describe(envs[0], red)} -> " +
              ", ".join(f"{n}: {where(e, inf)}" for n, e, inf in zip(names, envs, infos)), flush=True)
    w.close()
    print(f"saved {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=list(TASKS), default="sort")
    ap.add_argument("--policy", help="policy to show (default: the task's original)")
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--seed", type=int, default=300000)
    ap.add_argument("--colors", choices=["alternate", "red", "blue"], default="alternate")
    ap.add_argument("--record", help="write a side-by-side video (original vs edited) here instead of opening a window")
    a = ap.parse_args()
    global TASK
    TASK = a.task
    original = TASKS[TASK][1]
    pol = load_torch(a.policy or original)
    if a.record:
        record([load_torch(original), pol], ["original", Path(a.policy or original).stem], a.record, a.episodes, a.seed,
               colors=a.colors)
    else:
        live(pol, a.episodes, a.seed, a.colors)


if __name__ == "__main__":
    main()
