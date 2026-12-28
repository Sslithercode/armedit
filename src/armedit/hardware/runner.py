"""Runs things on the arm: go home, open the gripper, let a network drive, copy a simulated run.

One Runner drives one connected arm. `stop()` may be called from another thread (a stop button): the arm then holds
where it is. Ctrl+C does the same. `on_step` gets a small dict after every step. Whatever ends a run, its log is
written and the torque stays on."""
from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path

import numpy as np

from armedit.hardware import HardwareError
from armedit.hardware.env import SortHardwareEnv

HOME_SECONDS = 3.0
ENDED_WELL = ("success", "wrong_bin", "dropped")


class _Stopped(Exception):
    pass


class Runner:
    def __init__(self, arm, env: SortHardwareEnv, on_step=None, log_dir=None, meta=None):
        self.arm, self.env, self.on_step = arm, env, on_step
        self.log_dir, self.meta = log_dir, dict(meta or {})
        self._stop = threading.Event()
        self.log_path = None

    def stop(self):
        self._stop.set()

    # ------------------------------------------------------------ machinery
    def _check_stop(self):
        if self._stop.is_set():
            raise _Stopped

    def _report(self, phase, step, q, holding=False):
        if self.on_step is not None:
            g = self.env.kin.grip(q)
            L, F = self.env.kin.sim_to_mat(g[0], g[1])
            self.on_step({"phase": phase, "step": int(step), "L_cm": round(float(L), 1), "F_cm": round(float(F), 1),
                          "z_cm": round(float(g[2]) * 100, 1), "holding": bool(holding),
                          "joints_deg": np.degrees(q).round(1).tolist()})
        self._check_stop()

    def _guard(self, work, result):
        """Run `work`; on a stop or an error the arm holds. Fills result["outcome"]. A stop pressed before the start
        counts; it is spent once it has stopped something."""
        try:
            self._check_stop()
            work()
        except (_Stopped, KeyboardInterrupt):
            self._stop.clear()
            result["outcome"], result["end"] = "stopped", "holding where it stopped"
            self._hold()
        except Exception as e:
            result["outcome"] = f"error: {type(e).__name__}: {e}"
            self._hold()
            if isinstance(e, HardwareError):
                raise
            raise HardwareError(f"the run ended on an error: {e}\nThe arm keeps its last target with the torque on; "
                                f"support it before `armedit hardware relax`") from e
        return result

    def _hold(self):
        try:
            self.env.gate.hold()
        except Exception:   # noqa: BLE001 - best effort: the arm may be gone, and its servos hold their last target
            pass

    def _write_log(self, kind, result, log):
        if self.log_dir is None:
            return
        try:
            d = Path(self.log_dir)
            d.mkdir(parents=True, exist_ok=True)
            self.log_path = d / f"{datetime.now():%Y%m%d-%H%M%S-%f}-{kind}.npz"
            np.savez(self.log_path, meta=json.dumps({**self.meta, "kind": kind, **result}, default=float),
                     **{k: np.asarray(v) for k, v in log.items()})
        except OSError as e:
            print(f"warning: the run's log could not be written: {e}")

    # ------------------------------------------------------------ actions
    def move(self, target, seconds=HOME_SECONDS, phase="move"):
        """Straight line in joint space from where the arm is held, then half a second for the servos to arrive."""
        env, target = self.env, np.asarray(target, dtype=float)
        here = self.arm.read_q()
        q0 = env.gate.pose(here)
        env.gate.check_path(q0, target)
        env.gate.start(q0)
        env.start_clock()
        n, q = max(1, round(seconds / env.dt)), here
        for i in range(1, n + round(0.5 / env.dt) + 1):
            env.gate.send(q0 + (target - q0) * min(1.0, i / n), q)
            env.tick(env.dt)
            q = self.arm.read_q()
            self._report(phase, i, q)

    def home(self):
        return self._guard(lambda: self.move(self.env.home_q, phase="home"), {"outcome": "home"})

    def open_gripper(self):
        """Open the jaw where the arm is."""
        def work():
            q = self.env.gate.pose(self.arm.read_q())
            q[5] = max(q[5], self.env.home_q[5])
            self.move(q, seconds=1.0, phase="open")
        return self._guard(work, {"outcome": "open"})

    def episode(self, policy, pause_before_release=False, stay=False):
        """Go home, then let the network drive until it lets the block go, runs out of steps or is stopped. Afterwards
        the arm goes home, unless it still might hold the block (timeout, pause, stop) or `stay`."""
        env = self.env
        log = {"obs": [], "act": [], "ctrl": [], "q": [], "holding": []}
        out = {"outcome": None, "landed": None, "steps": 0, "release": None, "end": None}

        def where(g):
            L, F = env.kin.sim_to_mat(g[0], g[1])
            return {"L_cm": round(float(L), 1), "F_cm": round(float(F), 1), "z_cm": round(float(g[2]) * 100, 1)}

        def work():
            self.move(env.home_q, phase="home")
            obs = env.reset()
            while True:
                a = np.asarray(policy.act(obs), dtype=float)
                g, was = env.grip(), env.holding
                if pause_before_release and was and a[5] > 0.5 and np.linalg.norm(g[:2] - env.block0[:2]) > 0.06:
                    env.gate.hold()          # the network is starting to open the jaw away from the pick-up spot
                    out.update(outcome="paused", release=where(g), end="holding the block")
                    return
                new, _, term, trunc, info = env.step(a)
                for k, v in (("obs", obs), ("act", a), ("ctrl", env.ctrl), ("q", env.q), ("holding", env.holding)):
                    log[k].append(np.array(v))
                obs = new
                out.update(steps=env.t, landed=info["landed"], blocked=info["blocked"])
                if was and not env.holding:
                    out["release"] = where(g)
                self._report("run", env.t, env.q, env.holding)
                if term or trunc:
                    out["outcome"] = info["outcome"]
                    break
            if stay or out["outcome"] not in ENDED_WELL:
                env.gate.hold()
                out["end"] = "holding its last pose"
                return
            try:
                self.move(env.home_q, phase="home")
                out["end"] = "home"
            except (_Stopped, KeyboardInterrupt, HardwareError) as e:     # the run itself is over: keep its outcome
                self._stop.clear()
                self._hold()
                out["end"] = f"holding its last pose ({e or 'stopped on the way home'})"
        try:
            return self._guard(work, out)
        finally:
            self._write_log("air" if env.assume_grasp else "run", out, log)

    def replay(self, policy):
        """Run the network in the simulation and send its joint targets to the arm; report how well it followed."""
        env = self.env
        log = {"q": [], "sim_q": []}
        out = {"outcome": None, "steps": 0, "end": None}

        def work():
            self.move(env.home_q, phase="home")
            sim = env.sim_twin()
            obs, done, q = sim.observe(), False, self.arm.read_q()
            env.gate.start(q)
            env.start_clock()
            while not done:
                obs, _, term, trunc, info = sim.step(policy.act(obs))
                env.gate.send(sim.d.ctrl[:6].copy(), q)
                env.tick()
                q = self.arm.read_q()
                log["q"].append(q)
                log["sim_q"].append(sim.d.qpos[:6].copy())
                done = term or trunc
                out["steps"] += 1
                self._report("replay", out["steps"], q)
            err = np.degrees(np.abs(np.array(log["q"]) - log["sim_q"]))
            out.update(outcome=info["outcome"], blocked=env.gate.blocked, tracking_mean_deg=err.mean(0).round(2).tolist(),
                       tracking_worst_deg=err.max(0).round(2).tolist())
            self.move(env.home_q, phase="home")
            out["end"] = "home"
        try:
            return self._guard(work, out)
        finally:
            self._write_log("replay", out, log)
