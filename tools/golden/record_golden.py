"""Record golden reference files from the OLD code (arm/, tasks/, .claude/skills/arm-edit-agent/scripts).

    uv run python tools/golden/record_golden.py [--out tests/golden] [--skip-cli]
"""
import argparse
import glob
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / ".claude" / "skills" / "arm-edit-agent" / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT / "arm"))
from armedit.task import Task  # noqa: E402
from armedit.policy import load_torch  # noqa: E402
from armedit.rollouts import run_episode  # noqa: E402

TASKS = ["so100_sort", "so100_stack", "so100_transport"]
EXPERT = {"so100_sort": ("so100_sort", "ScriptedExpert", "So100SortEnv"),
          "so100_stack": ("so100_stack", "StackExpert", "So100StackEnv"),
          "so100_transport": ("so100_transport", "TransportExpert", "So100TransportEnv")}


def sha1(a):
    return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()


def episode_record(task, policy, seed):
    out = run_episode(task, policy, seed, record=True)
    obs = out.pop("_states").astype(np.float32)
    env = task.make_env()
    o, _ = env.reset(seed=int(seed))
    acts, done = [], False
    while not done:
        a = policy.act(o)
        acts.append(a)
        o, _, term, trunc, _ = env.step(a)
        done = term or trunc
    env.close()
    acts = np.asarray(acts, dtype=np.float32)
    assert len(acts) == len(obs), (len(acts), len(obs))
    return obs, acts, out


def record_episodes(task, policy, seeds):
    arrays, meta = {}, {}
    for s in seeds:
        obs, acts, out = episode_record(task, policy, s)
        arrays[f"obs_{s}"], arrays[f"act_{s}"] = obs, acts
        arrays[f"outcome_{s}"] = np.array(out["outcome"])
        arrays[f"return_{s}"] = np.array(float(out["return"]))
        arrays[f"metrics_{s}"] = np.array(json.dumps(out, sort_keys=True))
        meta[s] = (out["outcome"], len(obs))
    return arrays, meta


def record_expert(name, out):
    import importlib
    mod, ex_cls, env_cls = EXPERT[name]
    m = importlib.import_module(mod)
    env, ex = getattr(m, env_cls)(), getattr(m, ex_cls)()
    o, _ = env.reset(seed=0)
    O, C, A, done, info = [], [], [], False, {}
    while not done:
        c = env.clean_obs() if hasattr(env, "clean_obs") else o
        a = ex.act(c)
        O.append(o); C.append(c); A.append(a)
        o, _, term, trunc, info = env.step(a)
        done = term or trunc
    np.savez(out / f"expert_{name}.npz", obs=np.array(O, np.float32), clean_obs=np.array(C, np.float32),
             act=np.array(A, np.float32), outcome=np.array(info["outcome"]))
    print(f"expert {name}: T={len(A)} outcome={info['outcome']}")


def record_train_dataset(out):
    import collections
    import train_bc  # arm/train_bc.py (old trainer)
    episodes, task = 20, "sort"
    rng = np.random.default_rng(0)
    jobs = [(task, s, float(rng.uniform(0, 0.4))) for s in range(episodes)]   # exactly as main(): max_sigma 0.4
    res = [train_bc._collect(j) for j in jobs]
    X = np.concatenate([r[0] for r in res]).astype(np.float32)
    Y = np.concatenate([r[1] for r in res]).astype(np.float32)
    rec = {"function": "arm/train_bc.py::_collect((task, seed, sigma)) -> (obs_array, expert_action_array, outcome)",
           "call": "rng=np.random.default_rng(0); jobs=[('sort', s, float(rng.uniform(0, 0.4))) for s in range(20)]; "
                   "res=[_collect(j) for j in jobs]; X=concat(res[i][0]).astype(float32); Y=concat(res[i][1]).astype(float32)",
           "task": task, "episodes": episodes, "seed_base": 0, "max_sigma_default": 0.4,
           "sigmas": [j[2] for j in jobs],
           "env_noise": "_collect uses rng=default_rng(seed+7) action noise N(0,sigma) clipped to [-1,1]; label = clean expert action",
           "X_shape": list(X.shape), "Y_shape": list(Y.shape), "X_sha1": sha1(X), "Y_sha1": sha1(Y),
           "per_episode_len": [len(r[0]) for r in res], "per_episode_outcome": [r[2] for r in res],
           "demo_outcomes": dict(collections.Counter(r[2] for r in res)),
           "per_episode_X_sha1": [sha1(r[0]) for r in res], "per_episode_Y_sha1": [sha1(r[1]) for r in res]}
    (out / "train_dataset_sort.json").write_text(json.dumps(rec, indent=1))
    print("train dataset sort:", rec["X_shape"], rec["demo_outcomes"])


def run_cli(args, out_json_name=None):
    cmd = [sys.executable, str(SCRIPTS / "ae.py")] + args
    env = dict(os.environ, PYTHONHASHSEED="0")
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)
    if r.returncode:
        raise RuntimeError(f"{cmd}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return r.stdout


def src_hashes():
    h = {}
    files = (list((ROOT / "arm").glob("*.py")) + list((ROOT / "tasks").glob("*.py")) +
             list(SCRIPTS.glob("ae.py")) + list((SCRIPTS / "armedit").glob("*.py")) +
             list((SCRIPTS / "armedit").glob("*.yaml")))
    for f in sorted(files):
        h[f.relative_to(ROOT).as_posix()] = hashlib.sha1(f.read_bytes()).hexdigest()
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "tests" / "golden"))
    ap.add_argument("--skip-cli", action="store_true")
    ap.add_argument("--tasks", default=",".join(TASKS))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = a.tasks.split(",")

    for name in tasks:
        task = Task(ROOT / "tasks" / f"{name}.py")
        arrays, meta = record_episodes(task, task.load_policy(), range(5))
        np.savez(out / f"episodes_{name}.npz", **arrays)
        print(name, {s: m[0] for s, m in meta.items()})
        record_expert(name, out)

    edits = {}
    edit_dirs = {"sort/bin_swap/swap_bins": ("so100_sort", "runs/so100_sort/groups/bin_swap/edits/swap_bins"),
                 "sort/placement/top_left": ("so100_sort", "runs/so100_sort/groups/placement/edits/top_left"),
                 "sort/release_height/lower_release": ("so100_sort", "runs/so100_sort/groups/release_height/edits/lower_release")}
    for p in sorted(glob.glob(str(ROOT / "runs/so100_stack/groups/*/edits/*"))):
        rel = Path(p).relative_to(ROOT).as_posix()
        parts = rel.split("/")
        edit_dirs[f"stack/{parts[3]}/{parts[5]}"] = ("so100_stack", rel)
    for key, (name, rel) in edit_dirs.items():
        if name not in tasks:
            continue
        task = Task(ROOT / "tasks" / f"{name}.py")
        pol = load_torch(ROOT / rel / "policy_edited.pt")
        per = {}
        for s in range(100, 105):
            obs, acts, o = episode_record(task, pol, s)
            per[str(s)] = {"outcome": o["outcome"], "return": float(o["return"]), "length": len(obs),
                           "metrics": o, "obs_sha1": sha1(obs), "act_sha1": sha1(acts),
                           "obs": obs.tolist(), "act": acts.tolist()}
        edits[key] = {"task": name, "policy": rel + "/policy_edited.pt", "seeds": per}
        print("edit", key, {s: v["outcome"] for s, v in per.items()})
    (out / "edits.json").write_text(json.dumps(edits))

    if "so100_sort" in tasks:
        record_train_dataset(out)

    if not a.skip_cli:
        tmp = Path(tempfile.mkdtemp(prefix="golden_"))
        try:
            if "so100_sort" in tasks:
                d = tmp / "sort_editcheck"
                shutil.copytree(ROOT / "runs" / "so100_sort", d)
                txt = run_cli(["edit-check", "--task", "tasks/so100_sort.py", "--run", str(d),
                               "--group", "release_height", "--name", "lower_release"])
                (out / "edit_check_lower_release.json").write_text(json.dumps(json.loads(txt[txt.index("{"):]), indent=1))
                print("edit-check done")
            for name in tasks:
                d = tmp / f"setup_{name}"
                run_cli(["setup", "--task", f"tasks/{name}.py", "--run", str(d), "--no-bank"])
                shutil.copy(d / "setup.json", out / f"setup_{name}.json")
                print("setup done", name)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    import mujoco, torch
    man = {"mujoco": mujoco.__version__, "torch": torch.__version__, "numpy": np.__version__,
           "python": platform.python_version(), "platform": platform.platform(), "source_sha1": src_hashes(),
           "nondeterministic": []}
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
