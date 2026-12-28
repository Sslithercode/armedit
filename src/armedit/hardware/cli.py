"""`armedit hardware <command>`: calibrate a real SO-100, check it, and run networks on it. Results are JSON on
stdout; prompts and progress go to stderr. The arm's port, id, camera and block spot come from [hardware] in
armedit.toml. `--fake` runs a command on a simulated stand-in arm."""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from importlib import import_module
from pathlib import Path

import numpy as np

from armedit.hardware import HardwareError, camera, lerobot_arm
from armedit.hardware import calibrate as C
from armedit.hardware.joint_map import MOTORS, JointMap, check_current, fingerprint
from armedit.hardware.kinematics import Kin

COMMANDS = {
    "run": "run a network on the arm (default: the run's active version)",
    "home": "move the arm to its home pose, gripper open",
    "open": "open the gripper where the arm is",
    "relax": "turn the torque off: the arm goes limp, support it first",
    "calibrate": "make the joint map: record poses step by step, fit, save",
    "check": "where the joint map puts the fingertip right now (read-only)",
    "snap": "a camera picture next to the arm model (read-only)",
    "cameras": "one picture from every camera, to find the right index",
    "grip-test": "how hard the gripper can squeeze before its protection trips",
}
# the stand-in arm's joint map: any map works, the loop only sees readings through it
FAKE_MAP = JointMap([1, -1, 1, -1, 1], [0.3, -1.2, 1.4, 0.2, -0.5], 0.0346, -0.963, 0.05)


def say(text):
    print(text, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- settings and files

class Setup:
    """The workspace's [hardware] settings, overridden by the command's options."""

    def __init__(self, args, ws):
        from armedit.registry import get_robot
        cfg = ws.config.get("hardware", {})
        self.ws, self.fake = ws, getattr(args, "fake", False)
        self.port = getattr(args, "port", None) or cfg.get("port") or None
        self.robot_id = getattr(args, "id", None) or cfg.get("robot_id") or "my_follower"
        if not re.fullmatch(r"[\w-]+", self.robot_id):
            raise HardwareError(f"robot id {self.robot_id!r}: use letters, digits, - and _")
        cam = getattr(args, "camera", None)
        self.camera = cfg.get("camera_index", 0) if cam is None else cam
        self.zones = cfg.get("zones", {})
        self.profile = get_robot(ws.config.get("robot", "so100"))
        d = ws.path("calibration")
        self.map_file = d / f"{self.robot_id}.json"
        self.draft_file = d / f"{self.robot_id}.draft"
        self.session_file = d / f"{self.robot_id}.session"

    def need_port(self):
        if not self.port:
            raise HardwareError("which port is the arm on? Pass --port (e.g. COM4) or set port under [hardware] in "
                                f"{self.ws.root / 'armedit.toml'}; lerobot-find-port finds it")
        return self.port

    def joint_map(self):
        """The saved joint map, refused if the arm was calibrated again since."""
        if self.fake:
            return FAKE_MAP
        jm = JointMap.load(self.map_file)
        check_current(jm, lerobot_arm.calibration_path(self.robot_id))
        return jm

    def read(self):
        return lerobot_arm.read_servos(self.profile, self.need_port(), self.robot_id)

    def save_map(self, jm: JointMap):
        """Install a joint map; one that was there is kept beside it."""
        jm.lerobot_calibration = fingerprint(lerobot_arm.calibration_path(self.robot_id))
        if self.map_file.exists():
            self.map_file.replace(self.map_file.with_name(f"{self.robot_id}.{datetime.now():%Y%m%d-%H%M%S-%f}.json"))
        jm.save(self.map_file)
        return str(self.map_file)


def confirm(args, setup, text):
    """Nothing powered happens without a yes: --yes, or Enter at the prompt."""
    if setup.fake or args.yes:
        return
    say(text)
    try:
        input("Press Enter to go, Ctrl+C to cancel... ")
    except (EOFError, KeyboardInterrupt):
        raise HardwareError("cancelled: nothing moved (without a terminal, pass --yes once the area is clear)") from None


# ---------------------------------------------------------------- which network

def choose_policy(ws, task_key, name="active"):
    """(policy, info). name: `active` (the run's active version), `original` (its base), `<group>/<edit>` (a saved
    edit) or a .pt file."""
    from armedit import versions
    from armedit.ops.context import context
    from armedit.policy import load_torch
    ctx = context(task_key, ws)
    task, rd = ctx["task"], ctx["run"]
    info = {"task": task_key, "policy": name}
    if name in ("active", "original"):
        if name == "original":
            task.base = None                 # the task's own network, even when the run's base has edits merged in
            pol = task.load_policy()
        else:
            pol, info["version"] = task.load_policy(), ctx["version"]
            stack = versions.Stack.load(rd) if ctx["version"] else None
            if stack is not None and stack.meta.get("base_source"):
                info["base_source"] = stack.meta["base_source"]
            on = [x for x in (stack.layers if stack else []) if x["id"] in stack.enabled_ids()]

            def label(x):
                lay = versions.read_layer(rd, x["id"])
                return f"{lay['group']}/{lay['name']}" if lay.get("group") and lay.get("name") else x["id"]
            info["layers"] = [label(x) for x in on]
            info["unverified"] = [label(x) for x in on if x.get("unverified")]
    elif name.endswith(".pt") or Path(name).is_file():
        if not Path(name).is_file():
            raise HardwareError(f"no policy file {name}")
        pol = load_torch(name)
    else:
        saved = {f"{f.parents[2].name}/{f.parent.name}": f for kind in ("edits", "combined")
                 for f in sorted(rd.glob(f"groups/*/{kind}/*/policy_edited.pt"))}
        if name not in saved:
            raise HardwareError(f"no saved edit {name!r}; use active, original, a .pt file, or one of: "
                                f"{', '.join(saved) or '(none saved)'}")
        pol = load_torch(saved[name])
    shape = (pol.layers[0].in_features, pol.layers[-1].out_features)
    want = (len(task.inputs), len(task.actions))
    if shape != want or pol.discrete:
        raise HardwareError(f"{name}: this network has {shape[0]} inputs and {shape[1]} outputs; {task_key} needs "
                            f"{want[0]} and {want[1]} continuous ones")
    return pol, info


# ---------------------------------------------------------------- commands that move the arm

def _progress(live):
    if live["phase"] in ("run", "replay") and live["step"] % 25 == 0:
        say(f"  step {live['step']:3d}  grip L {live['L_cm']:6.1f}  F {live['F_cm']:5.1f}  z {live['z_cm']:5.1f} cm  "
            f"{'holding' if live['holding'] else ''}")


def _powered(args, setup, spec, act, ask, meta=None, **env_kw):
    """Build the arm and its environment, ask, connect, `act(runner)`, close."""
    from armedit.hardware.arm import FakeArm
    from armedit.hardware.runner import Runner
    if not (spec.hardware or {}).get("env"):
        raise HardwareError(f"{spec.key} has no real-arm support (only sorting does)")
    if not setup.fake:
        setup.need_port()
    jm = setup.joint_map()
    red = env_kw.pop("red", True)
    module, cls = spec.hardware["env"].split(":")
    arm = FakeArm(spec, FAKE_MAP, FAKE_MAP, red=red) if setup.fake else None
    env = getattr(import_module(module), cls)(spec, arm, env_kw.pop("block_cm", (0.0, 20.0)), red,
                                              jaw_on_block=jm.jaw_on_block, **env_kw)
    if meta and not env.in_zone():
        say("warning: the block is outside the zone the network was trained on")
    confirm(args, setup, ask + " If it is holding itself up, support it: connecting cuts the torque for a moment.")
    if setup.fake:
        arm.place(env.block0[:2])
    else:
        arm = lerobot_arm.RealArm(setup.port, setup.robot_id, jm)
        env.arm = env.gate.arm = arm
    log_dir = setup.ws.path("logs") / "hardware" / ("fake" if setup.fake else "")
    r = Runner(arm, env, on_step=_progress, log_dir=log_dir if meta else None, meta={**(meta or {}), "fake": setup.fake})
    try:
        arm.connect()
        out = act(r)
    finally:
        arm.close()
        if r.log_path:
            say(f"log: {r.log_path}")
    if not setup.fake:
        say("the torque stays on; to turn it off, support the arm and run `armedit hardware relax`")
    return {**out, "log": str(r.log_path) if r.log_path else None}


def _spec(setup, key):
    from armedit.registry import UnknownTaskError, get_task
    try:
        return get_task(key, setup.ws.root)
    except UnknownTaskError as e:
        raise HardwareError(str(e.args[0])) from None


def cmd_run(args, setup):
    spec = _spec(setup, args.task)
    if not (spec.hardware or {}).get("env"):
        raise HardwareError(f"{spec.key} has no real-arm support (only sorting does)")
    pol, info = choose_policy(setup.ws, args.task, args.policy)
    if info.get("unverified"):
        say(f"warning: these edits are not verified on the layers below them: {', '.join(info['unverified'])} "
            f"(`armedit verify`)")
    if info.get("base_source"):
        say(f"warning: this run's base already has edits in it ({info['base_source']})")
    zone = setup.zones.get(args.task.replace("/", "_"), {})
    block = args.block or zone.get("block_center_cm") or [0.0, 20.0]
    meta = {"network": info, "block_cm": [float(v) for v in block], "color": args.color, "slow": args.slow,
            "air": args.air, "robot_id": setup.robot_id}
    what = "copy a simulated run (no block)" if args.replay else "run with no block, pretending to grasp" if args.air \
        else f"run with the {args.color} block, square to the arm, {block[0]:g} cm left and {block[1]:g} cm forward"
    say(f"network: {info['policy']}  {' + '.join(info.get('layers') or [])}")

    def act(r):
        if args.replay:
            return r.replay(pol)
        return r.episode(pol, pause_before_release=args.pause_before_release, stay=args.stay)
    out = _powered(args, setup, spec, act, f"The arm will go home, then {what}, {args.slow:g}x slower than the "
                   f"simulation. Keep the area clear and a hand near its power plug.", meta=meta, block_cm=block,
                   red=args.color == "orange", slow=args.slow, assume_grasp=args.air, max_steps=args.max_steps)
    if not args.replay:
        out["note"] = "the outcome is estimated from the arm's own readings: look at where the block is"
    return {**out, "network": info}


def cmd_home(args, setup):
    return _powered(args, setup, _spec(setup, "so100/sort"), lambda r: r.home(),
                    "The arm will move to its home pose and open the gripper.")


def cmd_open(args, setup):
    return _powered(args, setup, _spec(setup, "so100/sort"), lambda r: r.open_gripper(), "The gripper will open.")


def cmd_relax(args, setup):
    port = setup.need_port()
    confirm(args, setup, "The arm will go limp. Support it now.")
    lerobot_arm.relax(setup.profile, port)
    return {"torque": "off"}


def cmd_grip_test(args, setup):
    from armedit.hardware.griptest import grip_test
    port, jm = setup.need_port(), setup.joint_map()
    confirm(args, setup, "The gripper will open, close on a block you hold between the jaws, and squeeze.")
    arm = lerobot_arm.RealArm(port, setup.robot_id, jm)
    try:
        arm.connect()
        closed = (setup.profile.hardware.jaw_ref["closed"] - jm.jaw_b) / jm.jaw_k
        with lerobot_arm.explain(port):
            return grip_test(arm, closed, args.levels, args.seconds, args.wait)
    finally:
        arm.close()


# ---------------------------------------------------------------- read-only commands

def _where(kin, jm, reading):
    q = jm.to_sim(reading)
    tip = kin.tip(q)
    return {"model_deg": np.degrees(q).round(1).tolist(), "tip_sheet_cm": [round(float(v), 1) for v in kin.sheet(tip)],
            "tip_mat_cm": [round(float(v), 1) for v in kin.sim_to_mat(tip[0], tip[1])]}


def _rounded(reading):
    return {m: round(reading[m], 1) for m in MOTORS}


def cmd_check(args, setup):
    jm, r = setup.joint_map(), setup.read()
    return {"reading": _rounded(r), **_where(Kin(setup.profile), jm, r),
            "about": "tip of the fixed jaw. sheet: cm left of the centre line / out from the base's front face / up; "
                     "mat: cm left / forward of the shoulder axis"}


def cmd_snap(args, setup):
    kin, out, panels, names = Kin(setup.profile), {"map": None}, [], []
    if not args.no_camera:
        panels.append(camera.grab(setup.camera))
        names.append(f"camera {setup.camera}")
    if not args.no_read:
        r = setup.read()
        out["reading"] = _rounded(r)
        f = Path(args.map) if args.map else setup.draft_file if setup.draft_file.exists() else setup.map_file
        if args.map or f.exists():
            jm = JointMap.load(f)
            out.update(map=str(f), **_where(kin, jm, r))
            panels += [camera.render(kin, jm.to_sim(r), azimuth=a) for a in args.azimuth]
            names += ["model: this reading"] * len(args.azimuth)
    if args.pose:
        pose = C.KINDS[args.pose][1]
        if pose is None:
            out["pose"] = f"{args.pose} has no fixed arm pose to draw: {C.KINDS[args.pose][0]}"
        else:
            panels += [camera.render(kin, pose, azimuth=a) for a in args.azimuth]
            names += [f"model: {args.pose}"] * len(args.azimuth)
    if not panels:
        raise HardwareError("nothing to show: no camera, no joint map and no --pose")
    f = args.out or setup.ws.path("calibration") / "snaps" / f"{datetime.now():%Y%m%d-%H%M%S}.png"
    return {**out, "image": str(camera.save(panels, f)), "panels": names}


def cmd_cameras(args, setup):
    found = {}
    for i in range(args.count):
        try:
            f = camera.grab(i, warm=5)
        except HardwareError as e:
            if "OpenCV" in str(e):
                raise
            continue
        found[i] = str(camera.save([f], setup.ws.path("calibration") / "snaps" / f"camera{i}.png"))
    return {"cameras": found, "about": "set camera_index under [hardware] in armedit.toml to the one that sees the arm"}


# ---------------------------------------------------------------- calibrate

def _session_state(s):
    return {"recorded": [x["kinds"] for x in s.readings], "missing": s.missing()}


def cal_status(args, setup):
    return {**_session_state(C.Session(setup.session_file)), "joint_map": str(setup.map_file) if setup.map_file.exists()
            else None, "steps": {k: v[0] for k, v in C.KINDS.items()}}


def cal_record(args, setup):
    s = C.Session(setup.session_file)
    r = setup.read()
    s.add(args.kinds, r, fingerprint(lerobot_arm.calibration_path(setup.robot_id)))
    out = {"recorded": args.kinds, "reading": _rounded(r), "missing": s.missing()}
    if not s.missing():
        jm, rep = C.fit(s, Kin(setup.profile))
        jm.save(setup.draft_file)
        out["fit"] = {k: rep[k] for k in ("ok", "problems", "table_mm")}
    return out


def cal_undo(args, setup):
    s = C.Session(setup.session_file)
    return {"removed": s.undo()["kinds"], **_session_state(s)}


def cal_reset(args, setup):
    """Start over; the old session is kept beside the new one."""
    kept = None
    if setup.session_file.exists():
        kept = setup.session_file.with_name(f"{setup.robot_id}.{datetime.now():%Y%m%d-%H%M%S-%f}.session")
        setup.session_file.replace(kept)
    setup.draft_file.unlink(missing_ok=True)
    return {"old_session": str(kept) if kept else None}


def _save_or_refuse(setup, jm, rep, save):
    if save and not rep["ok"]:
        raise HardwareError("not saved, the fit has problems:\n  " + "\n  ".join(rep["problems"]))
    return {**rep, "saved": setup.save_map(jm) if save else None}


def cal_fit(args, setup):
    s = C.Session(setup.session_file)
    jm, rep = C.fit(s, Kin(setup.profile))
    if s.calibration != fingerprint(lerobot_arm.calibration_path(setup.robot_id)):
        raise HardwareError("the LeRobot calibration changed after these readings: `calibrate reset` and record again")
    jm.save(setup.draft_file)
    out = _save_or_refuse(setup, jm, rep, args.save)
    if args.save:
        setup.draft_file.unlink(missing_ok=True)
    return out


def cal_import(args, setup):
    src, cal = Path(args.file), lerobot_arm.calibration_path(setup.robot_id)
    jm = JointMap.load(src)
    fingerprint(cal)                     # says so if there is no calibration
    if cal.stat().st_mtime > src.stat().st_mtime and not args.force:
        raise HardwareError(f"the LeRobot calibration {cal} is newer than {src}, so this map may not fit it. If you are "
                            f"sure the arm was not calibrated again after the map was made, pass --force")
    return {"saved": setup.save_map(jm)}


def cal_dots(args, setup):
    from armedit.hardware import dots as D
    kin, rng = Kin(setup.profile), np.random.default_rng(0)
    true = JointMap([-1, 1, 1, 1, 1], [0.24, -1.72, 1.68, -0.33, 0.28], 0.0283, -1.2)

    def ask(text, q):
        """One reading: from the arm when the person says so, or (--fake) of the model pose q()."""
        if setup.fake:
            return {m: v + rng.normal(0, 0.2) for m, v in true.to_robot(q()).items()}
        while True:
            say(text)
            try:
                input("  Enter when the arm is still... ")
            except EOFError:
                raise HardwareError("`calibrate dots` asks questions, so it needs a terminal; an agent should use "
                                    "`calibrate record`") from None
            try:
                return setup.read()
            except HardwareError as e:
                if "moved" not in str(e):
                    raise
                say(f"  {e}")
    if not setup.fake:
        setup.need_port()
    say(D.__doc__.split("THE SHEET", 1)[1].join(["THE SHEET", ""]))
    say("The arm must be limp (`armedit hardware relax`). Each touch: the tip of the FIXED jaw exactly on the dot.")
    touches = [(dot, ask(f"{i}/{len(D.TOUCHES)}  dot {dot}: {how}", lambda dot=dot: D.simulate_touch(kin, dot, rng)))
               for i, (dot, how) in enumerate(D.TOUCHES, 1)]
    down = np.array([0, -1.33, 1.74, 1.15, 0, 0.2])
    roll = [ask(text, lambda v=v: down + [0, 0, 0, 0, v, 0])["wrist_roll"]
            for text, v in zip(D.ROLL_STEPS, (0, np.pi / 2))]
    ref = setup.profile.hardware.jaw_ref
    jaw = {k: ask(text, lambda k=k: np.r_[down[:5], ref[k]])["gripper"] for k, text in D.JAW_STEPS}
    say("fitting...")
    jm, rep = D.build_map(touches, roll, jaw, kin)
    return _save_or_refuse(setup, jm, rep, not setup.fake)


# ---------------------------------------------------------------- parser

def build_parser():
    ap = argparse.ArgumentParser(prog="armedit hardware", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, port=True, fake=False, moves=False):
        p.add_argument("--workspace", help="workspace folder (default: $ARMEDIT_WORKSPACE or the nearest armedit.toml)")
        p.add_argument("--id", help="LeRobot robot id (default: robot_id in armedit.toml)")
        if port:
            p.add_argument("--port", help="serial port, e.g. COM4 (default: port in armedit.toml)")
        if fake:
            p.add_argument("--fake", action="store_true", help="a simulated stand-in arm instead of the real one")
        if moves:
            p.add_argument("--yes", action="store_true", help="do not ask first (the area is clear)")
        return p

    p = common(sub.add_parser("run", help=COMMANDS["run"]), fake=True, moves=True)
    p.set_defaults(fn=cmd_run)
    p.add_argument("--task", default="so100/sort")
    p.add_argument("--policy", default="active", help="active | original | <group>/<edit> | file.pt")
    p.add_argument("--block", nargs=2, type=float, metavar=("L", "F"),
                   help="where the block is, cm left of the centre line (negative: right) and forward of the shoulder "
                        "axis (default: block_center_cm in armedit.toml)")
    p.add_argument("--color", choices=["orange", "blue"], default="orange")
    p.add_argument("--slow", type=float, default=3.0, help="times slower than the simulation, 1 or more (default 3)")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--stay", action="store_true", help="hold the last pose at the end instead of going home")
    p.add_argument("--pause-before-release", action="store_true", help="stop, block held, just before letting go")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--air", action="store_true", help="no block: pretend the grasp worked")
    g.add_argument("--replay", action="store_true", help="the arm copies a simulated run; reports tracking")

    for name, fn, fake in (("home", cmd_home, True), ("open", cmd_open, True), ("relax", cmd_relax, False)):
        common(sub.add_parser(name, help=COMMANDS[name]), fake=fake, moves=True).set_defaults(fn=fn)

    cal = sub.add_parser("calibrate", help=COMMANDS["calibrate"], formatter_class=argparse.RawDescriptionHelpFormatter,
                         description="Steps to record:\n" + "\n".join(f"  {k:13s}{v[0]}" for k, v in C.KINDS.items()))
    cs = cal.add_subparsers(dest="step", required=True)
    common(cs.add_parser("status", help="what is recorded and what is missing"), port=False).set_defaults(fn=cal_status)
    p = common(cs.add_parser("record", help="read the servos and record what the pose is (read-only)"))
    p.add_argument("kinds", nargs="+", metavar="STEP", help=", ".join(C.KINDS))
    p.set_defaults(fn=cal_record)
    common(cs.add_parser("undo", help="drop the last recording"), port=False).set_defaults(fn=cal_undo)
    common(cs.add_parser("reset", help="start over (the old session is kept)"), port=False).set_defaults(fn=cal_reset)
    p = common(cs.add_parser("fit", help="fit a joint map to the recordings"), port=False)
    p.add_argument("--save", action="store_true", help="install it as this arm's joint map")
    p.set_defaults(fn=cal_fit)
    p = common(cs.add_parser("import", help="install a joint map file made earlier"), port=False)
    p.add_argument("file")
    p.add_argument("--force", action="store_true", help="even if LeRobot's calibration file is newer than the map")
    p.set_defaults(fn=cal_import)
    common(cs.add_parser("dots", help="without a camera: touch dots on a sheet of paper (interactive)"),
           fake=True).set_defaults(fn=cal_dots)

    common(sub.add_parser("check", help=COMMANDS["check"])).set_defaults(fn=cmd_check)
    p = common(sub.add_parser("snap", help=COMMANDS["snap"]))
    p.add_argument("--camera", type=int, help="camera index (default: camera_index in armedit.toml)")
    p.add_argument("--no-camera", action="store_true")
    p.add_argument("--no-read", action="store_true", help="do not read the servos")
    p.add_argument("--pose", choices=list(C.KINDS), help="also draw the pose of this calibration step")
    p.add_argument("--map", help="joint map to draw the reading with (default: the draft fit, else the saved map)")
    p.add_argument("--azimuth", type=float, nargs="+", default=[180.0], help="180 from the side, 90 from the front")
    p.add_argument("--out", help="png to write (default: calibration/snaps/<time>.png)")
    p.set_defaults(fn=cmd_snap)
    p = common(sub.add_parser("cameras", help=COMMANDS["cameras"]), port=False)
    p.add_argument("--count", type=int, default=5, help="how many indices to try")
    p.set_defaults(fn=cmd_cameras)
    p = common(sub.add_parser("grip-test", help=COMMANDS["grip-test"]), moves=True)
    p.add_argument("--levels", type=float, nargs="+", default=[2, 4, 7, 12], help="squeeze past contact, percent")
    p.add_argument("--seconds", type=float, default=6.0)
    p.add_argument("--wait", type=float, default=10.0, help="seconds to place the block")
    p.set_defaults(fn=cmd_grip_test)
    return ap


def main(argv=None) -> int:
    from armedit.workspace import NoWorkspaceError, find_workspace
    args = build_parser().parse_args(argv)
    try:
        setup = Setup(args, find_workspace(args.workspace))
        result = args.fn(args, setup)
    except (HardwareError, NoWorkspaceError) as e:
        sys.exit(str(e))
    print(json.dumps(result, indent=1, default=float))
    return 0
