"""Episode runner for the dashboard: one episode of a task's policy (original or edited) recorded step by step.

The loop mirrors armedit.rollouts.run_episode (reset with the seed, policy.act(obs), env.step), so an episode here
has the same outcome and the same observations as the library's. Per step it also records the body poses (for the
3D replay), the phase and the activity of each neuron card.

Phase rule, decided from the observation alone (distances in xy, 3 cm threshold):
    holding, more than 3 cm from the target (stack: the base, sort: the block's bin, transport: the pad)  -> carry
    holding, within 3 cm of the target                                                                    -> place
    not holding and the block already at its target (sort: inside its bin; else within 3 cm)                  -> home
    not holding and the gripper within 3 cm of the block (3D)                                             -> grasp
    otherwise                                                                                             -> reach

Activity of a card, per step:
    unit "L1.n63"             its activation in that layer
    set "L2.n121+n219"        the mean of its members' activations
    direction card            projection of the layer's activity (the observation for layer "input") on the card's
                              unit vector, minus the projection of the saved mean (armedit.workflow._direction)
    new unit "U.<name>"       armedit.workflow.unit_s
A card that cannot be computed (no group given, missing card or direction file) gets an all-zero trace.
"""
import json
import multiprocessing as mp
import os
import re
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import numpy as np
import yaml

from dashboard import paths  # noqa: F401  (puts the armedit scripts on sys.path)
from armedit import analysis, edit as edit_mod, workflow  # noqa: E402
from armedit.task import Task  # noqa: E402

PHASES = ("reach", "grasp", "carry", "place", "home")
NEAR = 0.03
_TASKS, _BASE, _EDITED = {}, {}, {}
_CACHE = OrderedDict()   # recorded episodes, least recently used first
CACHE_MAX = 64


# ---------------------------------------------------------------- task / policy

def _task(name):
    if name not in _TASKS:
        if name not in paths.TASKS:      # e.g. a batch worker process: agent runs are read from their meta files
            paths.refresh_tasks()
        _TASKS[name] = Task(paths.TASKS[name]["adapter"])
    return _TASKS[name]


def _key(ops):
    return json.dumps(ops, sort_keys=True, default=str)


def build_policy(task, ops):
    t = _task(task)
    if task not in _BASE:
        _BASE[task] = t.load_policy()
    if not ops:
        return _BASE[task]
    k = (task, _key(ops))
    if k not in _EDITED:
        _EDITED[k] = edit_mod.apply(_BASE[task], workflow.resolve_ops(t, ops, paths.TASKS[task]["run"]))[0]
    return _EDITED[k]


def val_seeds(task):
    return [int(s) for s in _task(task).seeds["val_rollouts"]]


# ---------------------------------------------------------------- phases and readouts

def _phases(task, t, obs):
    env_name = paths.TASKS[task]["env"]
    ix = {n: i for i, n in enumerate(t.inputs)}
    col = lambda n: obs[:, ix[n]]  # noqa: E731
    hold = col("holding") > 0.5
    near_block = np.linalg.norm(np.stack([col("rel_x"), col("rel_y"), col("rel_z")], 1), axis=1) < NEAR
    if env_name == "so100_stack":
        d = np.hypot(col("over_x"), col("over_y"))
        at_target = (d < NEAR) & (np.abs(col("over_z")) < 0.02)
    elif env_name == "so100_transport":
        d = np.hypot(col("to_target_x"), col("to_target_y"))
        at_target = d < NEAR
    else:  # sort: the block's own bin
        from so100_sort import BIN
        red = col("block_is_red") > 0.5
        cx = np.where(red, BIN["left"][0], BIN["right"][0])
        cy = np.where(red, BIN["left"][1], BIN["right"][1])
        d = np.hypot(col("block_x") - cx, col("block_y") - cy)
        at_target = (np.abs(col("block_x") - cx) < 0.06) & (np.abs(col("block_y") - cy) < 0.06)   # inside the bin (BIN_HALF)
    out = []
    for h, nb, tg, dist in zip(hold, near_block, at_target, d):
        if h:
            out.append("place" if dist < NEAR else "carry")
        elif tg:
            out.append("home")
        elif nb:
            out.append("grasp")
        else:
            out.append("reach")
    return out


def readout(task, env, outcome):
    kind = paths.TASKS[task]["env"]
    if kind == "so100_sort" and outcome == "wrong_bin":   # placed, in the other bin (e.g. after a bin swap)
        from so100_sort import BIN, BIN_HALF
        b = env.block()
        for name, c in BIN.items():
            if abs(b[0] - c[0]) < BIN_HALF and abs(b[1] - c[1]) < BIN_HALF:
                dx, dy = float(b[0] - c[0]) * 100, float(b[1] - c[1]) * 100
                return {"text": f"block lands in the {name} bin, {dx:+.1f}, {dy:+.1f} cm from its centre "
                                f"(environment: wrong_bin)", "value": None}
    if outcome != "success":
        return {"text": f"{outcome}: block not placed", "value": None}
    if kind == "so100_stack":
        dx = float(env.placement()[0]) * 100
        return {"text": f"block lands {dx:+.1f} cm from centre", "value": dx}
    if kind == "so100_sort":
        from so100_sort import BIN
        c = BIN[env.target_bin()]
        b = env.block()
        dx, dy = float(b[0] - c[0]) * 100, float(b[1] - c[1]) * 100
        return {"text": f"block lands {dx:+.1f}, {dy:+.1f} cm from the bin centre", "value": dx, "value_y": dy}
    c = float(env.clearance()) * 100
    return {"text": f"clearance {c:.1f} cm", "value": c}


# ---------------------------------------------------------------- activities

def _card_yaml(task, group, cid):
    if not group:
        return None
    p = paths.TASKS[task]["run"] / "groups" / group / "cards" / f"{cid}.yaml"
    try:
        return yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return None


def _direction_file(raw):
    f = raw.get("direction_file")
    if not f:
        return None
    from pathlib import Path
    p = Path(f)
    return p if p.is_absolute() else paths.ROOT / p


def _flipped_input(task, ops, name, obs):
    """An input as the network reads it under the edit: x + a (1 - 2x), a = the amount of its flip_input op."""
    i = _task(task).inputs.index(name)
    a = sum(float(o.get("amount", 1.0)) for o in ops or []
            if o.get("op") == "flip_input" and o.get("input") in (name, i, str(i)))
    x = obs[:, i]
    return x + a * (1 - 2 * x)


def _activity(task, group, ops, policy, obs, cards):
    """{card_id: list[float]} for every card; zeros when a card cannot be computed."""
    n = len(obs)
    out = {}
    t = _task(task)
    acts = None
    resolved = None
    for c in cards:
        cid = c["id"]
        trace = np.zeros(n)
        try:
            kind = c.get("kind")
            if acts is None and n:
                acts = analysis.forward(policy, obs)[1]
            m = re.fullmatch(r"(L\d+)\.(n\d+(?:\+n\d+)*)", cid)
            if kind in ("unit", "set") and m and n:
                units = [int(u[1:]) for u in m.group(2).split("+")]
                trace = np.mean([acts[m.group(1)][:, u] for u in units], axis=0)
            elif kind == "direction" and n:
                raw = _card_yaml(task, group, cid)
                f = _direction_file(raw) if raw else None
                if f is not None:
                    layer, u, mean, _ = workflow._direction({"direction_file": str(f)})
                    x = obs if layer == "input" else acts[layer]
                    trace = x @ u - float(mean @ u)
            elif kind == "input" and cid.startswith("I.") and n:
                trace = _flipped_input(task, ops, cid[2:], obs)
            elif (kind == "new_unit" or cid.startswith("U.")) and n:
                if resolved is None:
                    resolved = workflow.resolve_ops(t, ops or [], paths.TASKS[task]["run"])
                idx = [i for i, o in enumerate(resolved) if o.get("op") == "add_unit" and o.get("name") == cid[2:]]
                if idx:
                    trace = workflow.unit_s(_BASE[task], resolved[:idx[0] + 1], obs)
        except Exception:  # a card we cannot compute stays flat, never an error for the episode
            trace = np.zeros(n)
        out[cid] = [float(v) for v in np.asarray(trace, float)]
    return out


# ---------------------------------------------------------------- episode

def _body_names(m):
    return [m.body(b).name for b in range(1, m.nbody)]


def _episode(task, seed, ops, cards, group, record):
    t = _task(task)
    policy = build_policy(task, ops)
    env = t.make_env()
    obs, _ = env.reset(seed=int(seed))
    bodies = _body_names(env.m)
    obss, poses = [], []
    r, term, trunc, info, done = 0.0, False, False, {}, False
    while not done:
        a = policy.act(obs)
        obss.append(np.asarray(obs, dtype=np.float32))
        if record:
            poses.append([[*map(float, env.d.xpos[b]), *map(float, env.d.xquat[b])] for b in range(1, env.m.nbody)])
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
    outcome = t.outcome(float(r), bool(term), bool(trunc), info)
    if record:   # colours the env set for this episode (sorting's block is red or blue), by scene geom index
        static = scene(task)["geoms"]
        colours = {str(i): _r(_geom_rgba(env.m, g), 3) for i, g in enumerate(_visual_geoms(env.m))}
        geom_rgba = {i: c for i, c in colours.items() if not np.allclose(c, static[int(i)]["rgba"], atol=1e-3)}
    res = {"steps": len(obss), "outcome": outcome, "readout": readout(task, env, outcome),
           "final_obs": [float(v) for v in obs]}
    if record:
        arr = np.array(obss)
        res.update(bodies=bodies, geom_rgba=geom_rgba, poses=poses, obs=arr.tolist(), phase=_phases(task, t, arr),
                   activity=_activity(task, group, ops, policy, arr, cards))
    env.close()
    return res


def run_episode(task, seed, ops, cards, group=None):
    k = (task, int(seed), _key(ops), group, tuple(c["id"] for c in cards))
    if k in _CACHE:
        _CACHE.move_to_end(k)
        return _CACHE[k]
    res = _CACHE[k] = _episode(task, seed, ops, cards, group, True)
    while len(_CACHE) > CACHE_MAX:
        _CACHE.popitem(last=False)
    return res


# ---------------------------------------------------------------- scene geometry

_SCENE = {}
_GEOM_TYPES = {"mesh": "mesh", "box": "box", "plane": "plane", "sphere": "sphere", "cylinder": "cylinder",
               "capsule": "capsule"}
_CAMERA = {"lookat": [0.0, -0.22, 0.0], "distance": 0.9, "azimuth": -60, "elevation": -38}   # arm/view.py camera()


def _r(a, nd=5):
    return [round(float(v), nd) for v in np.ravel(a)]


def _visual_geoms(m):
    """Geom ids drawn by the 3D view, in scene() order: visual groups 0-2 (not the group-3 collision shapes)."""
    import mujoco
    out = []
    for g in range(m.ngeom):
        if int(m.geom_group[g]) not in (0, 1, 2):
            continue
        if mujoco.mjtGeom(int(m.geom_type[g])).name.replace("mjGEOM_", "").lower() in _GEOM_TYPES:
            out.append(g)
    return out


def _geom_rgba(m, g):
    rgba = m.geom_rgba[g]
    mat = int(m.geom_matid[g])
    if mat >= 0 and np.allclose(rgba, np.array([0.5, 0.5, 0.5, 1.0])):   # MuJoCo's default: the material colours it
        rgba = m.mat_rgba[mat]
    return rgba


def scene(task):
    """Static geometry for the 3D view: visual geoms (groups 0-2, not the group-3 collision shapes) with their pose
    relative to their body, the meshes they use, and the camera. Bodies are those of run_episode, same order."""
    if task in _SCENE:
        return _SCENE[task]
    import mujoco
    env = _task(task).make_env()
    m = env.m
    bodies = _body_names(m)
    mesh_ix, meshes, geoms = {}, [], []
    for g in _visual_geoms(m):
        tname = mujoco.mjtGeom(int(m.geom_type[g])).name.replace("mjGEOM_", "").lower()
        rgba = _geom_rgba(m, g)
        mi = None
        if tname == "mesh":
            d = int(m.geom_dataid[g])
            if d not in mesh_ix:
                v0, vn = int(m.mesh_vertadr[d]), int(m.mesh_vertnum[d])
                f0, fn = int(m.mesh_faceadr[d]), int(m.mesh_facenum[d])
                mesh_ix[d] = len(meshes)
                meshes.append({"vertices": _r(m.mesh_vert[v0:v0 + vn]),
                               "faces": [int(i) for i in np.ravel(m.mesh_face[f0:f0 + fn])]})
            mi = mesh_ix[d]
        b = int(m.geom_bodyid[g])
        geoms.append({"body": b - 1 if b > 0 else -1, "type": tname, "size": _r(m.geom_size[g]),
                      "pos": _r(m.geom_pos[g]), "quat": _r(m.geom_quat[g]), "rgba": _r(rgba, 3), "mesh": mi})
    env.close()
    _SCENE[task] = {"bodies": bodies, "geoms": geoms, "meshes": meshes, "camera": dict(_CAMERA)}
    return _SCENE[task]


# ---------------------------------------------------------------- batches

def _batch_job(args):
    task, seed, ops = args
    r = _episode(task, seed, ops, [], None, False)
    return r["outcome"], r["readout"]["value"], r["readout"].get("value_y")


_POOL = None
# Each worker loads torch + MuJoCo (~0.5 GB): one per core on a 24-thread, 16 GB laptop ran out of memory
# (MemoryError / BrokenProcessPool) during the Task 6 browser check. 6 keeps a 30-episode batch near 10 s.
MAX_WORKERS = 6


def batch_mean(task, seeds, ops):
    global _POOL
    seeds = [int(s) for s in seeds]
    jobs = [(task, s, ops) for s in seeds]
    workers = max(1, min(MAX_WORKERS, (os.cpu_count() or 3) - 2))
    if workers == 1 or len(jobs) < 2:
        rows = [_batch_job(j) for j in jobs]
    else:
        if _POOL is None:
            _POOL = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"))
        try:
            rows = list(_POOL.map(_batch_job, jobs))
        except BrokenProcessPool:   # a dead worker breaks the pool for good: drop it so the next batch starts fresh
            _POOL.shutdown(wait=False, cancel_futures=True)
            _POOL = None
            raise
    outcomes = {}
    for o, _, _ in rows:
        outcomes[o] = outcomes.get(o, 0) + 1
    vals = [v for o, v, _ in rows if o == "success" and v is not None]
    vals_y = [vy for o, _, vy in rows if o == "success" and vy is not None]
    return {"n": len(rows), "mean": float(np.mean(vals)) if vals else None,
            "mean_y": float(np.mean(vals_y)) if vals_y else None, "outcomes": outcomes}
