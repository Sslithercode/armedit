"""The physical SO-100 behind the viewer's Real tab (sorting networks only).

One controller owns the arm. Each action (home, run, open the gripper) runs in a background thread, connects to the
arm, does its work and disconnects again with torque left on (the arm holds its last pose), so the command-line
tools in physical/ can use the port between actions. Only one action runs at a time; Stop sets a flag the
action checks every control step, after which the arm holds where it is.

The network the arm runs is built exactly as the Sim tab builds it (server.build_ops -> sim.build_policy), and the
inputs it sees are made by physical.env.PhysicalSortEnv (joint map, forward kinematics, the block where it was put,
the holding estimate, the table-height limit and the gripper squeeze limit).

Writes nothing under runs/, models/, arm/, tasks/ or .claude/skills/: run logs go to physical/logs/ as they do
from physical.run, camera stills stay in memory.
"""
import threading
import time

import numpy as np

from dashboard import paths  # noqa: F401  (sys.path for armedit)

PORT = "COM4"
CAMERA = 1
BLOCK_LF = (0.0, 20.0)          # the taped pick-up zone: on the centre line, 20 cm from the shoulder axis
HOME_SECONDS = 3.0
FRONT_FACE_CM = 2.58            # base's flat front face, cm in front of the shoulder axis
SPEEDS = (1.0, 2.0, 3.0)        # x slower than the sim's real time
FAKE = False                    # tests: the MuJoCo stand-in arm instead of the hardware


class Busy(Exception):
    pass


class Unavailable(Exception):
    pass


def available():
    """(ok, why not). The joint map must exist; the hardware itself is only touched by an action."""
    try:
        from physical.common import MAP_FILE
    except Exception as e:  # noqa: BLE001
        return False, f"physical/ could not be loaded: {e}"
    if not FAKE and not MAP_FILE.exists():
        return False, "no joint map (physical/joint_map.json): map the joints first"
    return True, None


class Controller:
    def __init__(self):
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.state = "idle"             # idle | homing | running | paused | opening | error
        self.message = "Ready."
        self.live = None                # {step, grip_L, grip_F, grip_out, grip_z, holding, joints_deg}
        self.result = None              # the last run's summary
        self.camera = None              # (jpeg bytes, unix time)
        self.camera_error = None
        self.network = None             # what the last run ran: {task, group, edit, changed}

    # ------------------------------------------------------------ public
    def status(self):
        ok, why = available()
        return {"available": ok, "why": why, "state": self.state, "busy": self._busy(), "message": self.message,
                "live": self.live, "result": self.result, "network": self.network,
                "camera_time": self.camera[1] if self.camera else None, "camera_error": self.camera_error,
                "port": "stand-in arm (sim)" if FAKE else PORT, "block": {"L": BLOCK_LF[0], "F": BLOCK_LF[1],
                "out_cm": BLOCK_LF[1] - FRONT_FACE_CM}}

    def stop(self):
        self._stop.set()
        if self._busy():
            self.message = "Stopping: the arm will hold where it is."
        return self.status()

    def home(self):
        return self._start("homing", "Moving home…", self._do_home)

    def open_gripper(self):
        return self._start("opening", "Opening the gripper…", self._do_open)

    def run(self, task, policy, ops_summary, color, slow, pause_before_release):
        if slow not in SPEEDS:
            raise ValueError(f"speed must be one of {SPEEDS}")
        if color not in ("orange", "blue"):
            raise ValueError("colour must be orange or blue")
        self.network = ops_summary
        return self._start("running", "Going home, then running the network…",
                           lambda arm: self._do_run(arm, policy, color == "orange", slow, pause_before_release))

    def camera_jpeg(self):
        return self.camera[0] if self.camera else None

    # ------------------------------------------------------------ machinery
    def _busy(self):
        return self._thread is not None and self._thread.is_alive()

    def _start(self, state, message, work):
        ok, why = available()
        if not ok:
            raise Unavailable(why)
        with self._lock:
            if self._busy():
                raise Busy(f"the arm is busy ({self.state})")
            self._stop.clear()
            self.state, self.message = state, message
            self._thread = threading.Thread(target=self._wrap, args=(work,), daemon=True)
            self._thread.start()
        return self.status()

    def _wrap(self, work):
        arm = None
        try:
            arm = self._connect()
            end_state = work(arm) or "idle"
            self.state = end_state
        except Exception as e:  # noqa: BLE001 - shown on the page, never a dead thread with a stale state
            self.state = "error"
            self.message = f"{type(e).__name__}: {e}"
        finally:
            if arm is not None:
                try:
                    arm.close()
                except Exception:  # noqa: BLE001
                    pass

    def _connect(self):
        from physical.joint_map import JointMap
        if FAKE:
            from physical.arm_io import FakeArm
            from physical.common import mat_to_sim
            jm = _fake_map()
            arm = FakeArm(jm, jmap=jm, block_xy=mat_to_sim(*BLOCK_LF), red=True)
            arm.realtime = False
            return arm
        from physical.arm_io import RealArm
        arm = RealArm(PORT, JointMap.load())
        arm.connect()
        return arm

    def _env(self, arm, red=True, slow=3.0):
        from physical.common import mat_to_sim
        from physical.env import PhysicalSortEnv
        jm = getattr(arm, "jmap", None)
        return PhysicalSortEnv(arm, mat_to_sim(*BLOCK_LF), red, jaw_on_block=jm.jaw_on_block if jm else None,
                               slow=slow)

    def _sleep_step(self, arm, deadline, period):
        from physical.arm_io import sleep_until
        if arm.realtime:
            sleep_until(deadline)
        return deadline + period

    def _move(self, arm, target, seconds):
        """Straight line in joint space from where the arm is; False if stopped on the way (the arm then holds)."""
        from physical.common import DT
        q0 = arm.read_q()
        n = max(1, int(seconds / DT))
        t = time.perf_counter() + DT
        for i in range(1, n + int(0.5 / DT) + 1):
            if self._stop.is_set():
                arm.send_q(arm.read_q())
                return False
            arm.send_q(q0 + (target - q0) * min(1.0, i / n))
            self._update_live(arm, i, holding=False)
            t = self._sleep_step(arm, t, DT)
        return True

    def _update_live(self, arm, step, holding, env=None):
        from physical.common import sim_to_mat
        q = arm.read_q() if env is None else env.q
        if env is not None:
            g = env.grip()
        else:
            g = _fk_grip(q)
        L, F = sim_to_mat(g[0], g[1])
        self.live = {"step": int(step), "grip_L": round(float(L), 1), "grip_F": round(float(F), 1),
                     "grip_out": round(float(F) - FRONT_FACE_CM, 1), "grip_z": round(float(g[2]) * 100, 1),
                     "holding": bool(holding), "joints_deg": [round(float(v), 1) for v in np.degrees(q)]}

    def _do_home(self, arm):
        from physical.common import HOME, JAW_OPEN
        target = np.r_[HOME[:5], JAW_OPEN]
        if not self._move(arm, target, HOME_SECONDS):
            self.message = "Stopped on the way home: the arm is holding where it stopped."
            return "idle"
        self.message = "At home, gripper open."
        return "idle"

    def _do_open(self, arm):
        r = arm.read_raw()
        g = r["gripper"]
        while g < 70 and not self._stop.is_set():
            g = min(70.0, g + 3.0)
            arm.send_raw({**r, "gripper": g})
            if arm.realtime:
                time.sleep(0.05)
        self.message = "Gripper open."
        return "idle"

    def _do_run(self, arm, policy, red, slow, pause_before_release):
        from physical.common import HOME, JAW_OPEN, sim_to_mat
        self.result = None
        if not self._move(arm, np.r_[HOME[:5], JAW_OPEN], HOME_SECONDS):
            self.message = "Stopped on the way home: the arm is holding where it stopped."
            return "idle"
        env = self._env(arm, red, slow)
        obs, _ = env.reset(go_home=False)
        log = {"obs": [], "act": [], "q": [], "holding": []}
        info, outcome, release = {}, None, None
        self.message = "Running the network…"
        while True:
            if self._stop.is_set():
                env.hold()
                outcome = "stopped"
                break
            a = policy.act(obs)
            carried = np.linalg.norm(env.grip()[:2] - env.block0[:2]) > 0.06
            if pause_before_release and env.holding and carried and a[5] > 0.5:
                env.hold()
                outcome = "paused"
                release = env.grip().copy()
                break
            was, g_before = env.holding, env.grip().copy()
            log["obs"].append(obs)
            log["act"].append(a)
            obs, _, term, trunc, info = env.step(a)
            log["q"].append(env.q.copy())
            log["holding"].append(info["holding"])
            if was and not env.holding:
                release = g_before
            self._update_live(arm, env.t, info["holding"], env)
            if term or trunc:
                outcome = info["outcome"]
                break
        self._save_log(log, red, slow, outcome)
        res = {"outcome": outcome, "steps": int(env.t), "colour": "orange" if red else "blue",
               "landed": info.get("landed"), "release": None}
        if release is not None:
            L, F = sim_to_mat(release[0], release[1])
            res["release"] = {"L": round(float(L), 1), "F": round(float(F), 1),
                              "out_cm": round(float(F) - FRONT_FACE_CM, 1), "z_cm": round(float(release[2]) * 100, 1)}
        self.result = res
        if outcome == "paused":
            self.message = "Paused just before release, holding the block. Open the gripper or go home when ready."
            end = "paused"
        elif outcome == "stopped":
            self.message = "Stopped: the arm is holding where it stopped."
            end = "idle"
        else:
            ok = outcome in ("success", "wrong_bin")
            if ok:
                self.message = "Done. Going home…"
                self._move(arm, np.r_[HOME[:5], JAW_OPEN], HOME_SECONDS)
            self.message = {"success": "Done: released over the bin for its colour (estimated from the arm).",
                            "wrong_bin": "Done: released over the other colour's bin (estimated from the arm).",
                            "timeout": "Timed out: the network never let go (no block in the gripper?). "
                                       "The arm is holding where it ended.",
                            "dropped": "Done: released outside both bins (estimated from the arm)."}.get(
                outcome, f"Ended: {outcome}")
            end = "idle"
        self._grab_camera()
        return end

    def _save_log(self, log, red, slow, outcome):
        try:
            from datetime import datetime
            from physical.common import LOG_DIR
            LOG_DIR.mkdir(exist_ok=True)
            np.savez(LOG_DIR / f"{datetime.now():%Y%m%d-%H%M%S}-dashboard.npz",
                     **{k: np.array(v) for k, v in log.items()},
                     meta=np.array({"source": "dashboard", "network": self.network, "red": red, "slow": slow,
                                    "outcome": outcome}, dtype=object))
        except Exception:  # noqa: BLE001 - a log that cannot be written never fails the run
            pass

    def _grab_camera(self):
        if FAKE:
            return
        try:
            import cv2
            from physical.snap import grab
            f = grab(CAMERA)
            if f is None:
                self.camera_error = f"camera {CAMERA} gave no picture"
                return
            ok, buf = cv2.imencode(".jpg", f[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                self.camera, self.camera_error = (buf.tobytes(), time.time()), None
        except Exception as e:  # noqa: BLE001
            self.camera_error = f"camera: {e}"


def _fk_grip(q):
    import mujoco
    from physical.common import build_model
    global _FK
    try:
        m, d, gid = _FK
    except NameError:
        m = build_model()
        d = mujoco.MjData(m)
        gid = m.site("grip").id
        _FK = (m, d, gid)
    d.qpos[:6] = q
    mujoco.mj_kinematics(m, d)
    return d.site_xpos[gid].copy()


def _fake_map():
    from physical.joint_map import JointMap
    return JointMap([1, 1, 1, 1, 1], [0, 0, 0, 0, 0], 0.03, -0.3, jaw_on_block=0.05)


CONTROLLER = Controller()
