"""Train a policy by copying a task's scripted expert (behavior cloning with DART noise).

    armedit train so100/sort [--episodes N] [--out PATH]    # collect, train, evaluate, save a .pt (+ .json)

Perception noise: environments that perceive objects with noise (stacking) return noisy observations;
the expert acts on env.clean_obs() (the truth) and the policy learns from the noisy observation, so it
learns to act well from imperfect perception.

DART: while collecting, the *executed* action is the expert's plus noise, but the *recorded* label is
the expert's clean action. The policy then sees the off-course states its own small mistakes lead to,
and learns how the expert recovers from them. The result is a plain ReLU MLP (armedit.policy.MLPPolicy,
tanh output) with the observation normalization folded into its first layer, so `load_torch` loads it.
"""
from __future__ import annotations

import argparse
import collections
import functools
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import armedit
from armedit.policy import MLPPolicy, save_torch


@functools.lru_cache(maxsize=None)
def _spec(key, workspace):
    from armedit.registry import get_task
    return get_task(key, Path(workspace) if workspace else None)


def _collect(args):
    """One noisy demonstration: (observations, clean expert actions, outcome)."""
    key, workspace, seed, sigma = args
    spec = _spec(key, workspace)
    env, ex = spec.make_env(), spec.make_expert()
    rng = np.random.default_rng(seed + 7)
    o, _ = env.reset(seed=seed)
    X, Y, done, info = [], [], False, {}
    while not done:
        a = ex.act(env.clean_obs() if hasattr(env, "clean_obs") else o)
        X.append(o)
        Y.append(a)
        o, _, term, trunc, info = env.step(np.clip(a + rng.normal(0, sigma, 6), -1, 1))
        done = term or trunc
    return np.array(X), np.array(Y), info["outcome"]


def _evaluate(args):
    key, workspace, seed, path = args
    from armedit.policy import load_torch
    torch.set_num_threads(1)
    pol = load_torch(path)
    env = _spec(key, workspace).make_env()
    o, _ = env.reset(seed=seed)
    done, info = False, {}
    while not done:
        o, _, term, trunc, info = env.step(pol.act(o))
        done = term or trunc
    place = env.placement()[:2].tolist() if hasattr(env, "placement") and info["outcome"] == "success" else None
    return getattr(env, "is_red", None), info["outcome"], env.t, place


def _map(fn, jobs, workers, chunksize=1):
    if workers <= 1:
        return [fn(j) for j in jobs]
    with mp.get_context("spawn").Pool(workers) as pool:
        return pool.map(fn, jobs, chunksize=chunksize)


def evaluate(key, workspace, path, seeds, workers):
    ws = str(workspace) if workspace else None
    rows = _map(_evaluate, [(key, ws, s, str(path)) for s in seeds], workers)
    out = collections.Counter(r[1] for r in rows)
    res = {"n": len(rows), "success": out["success"] / len(rows), "outcomes": dict(out),
           "mean_steps": float(np.mean([r[2] for r in rows]))}
    if rows[0][0] is not None:
        res["by_color"] = {c: dict(collections.Counter(r[1] for r in rows if r[0] == (c == "red"))) for c in ("red", "blue")}
    places = np.array([r[3] for r in rows if r[3] is not None])
    if len(places):
        res["placement_offset_cm"] = {"mean": (places.mean(0) * 100).round(2).tolist(), "sd": (places.std(0) * 100).round(2).tolist()}
    return res


def collect_dataset(key, workspace, episodes, max_sigma=0.4, seed=0, workers=1):
    """The DART dataset: (X float32, Y float32, outcome counts). Episode seeds are seed..seed+episodes-1."""
    rng = np.random.default_rng(seed)
    ws = str(workspace) if workspace else None
    jobs = [(key, ws, seed + s, float(rng.uniform(0, max_sigma))) for s in range(episodes)]
    res = _map(_collect, jobs, workers, chunksize=8)
    X = np.concatenate([r[0] for r in res]).astype(np.float32)
    Y = np.concatenate([r[1] for r in res]).astype(np.float32)
    return X, Y, collections.Counter(r[2] for r in res)


def check_out_path(out: Path) -> Path:
    out = Path(out).resolve()
    pkg = Path(armedit.__file__).resolve().parent
    if out == pkg or pkg in out.parents:
        raise ValueError(f"refusing to write {out}: it is inside the installed armedit package ({pkg}); "
                         f"use a path in your workspace, e.g. <workspace>/models/")
    return out


def train_bc(task, out, episodes: int = 3000, epochs: int | None = None, seed: int = 0, workers: int | None = None,
             max_sigma: float = 0.4, hidden: int = 256, eval_episodes: int = 200, workspace=None) -> dict:
    """Collect DART demonstrations of `task` (a TaskSpec), train an MLP on them, save it to `out` (.pt, plus a
    .json with the settings and evaluation) and return the evaluation statistics. `workspace` is needed
    for a task defined in a workspace file (worker processes reload the task from it)."""
    out = check_out_path(out)
    if task.make_expert is None:
        raise ValueError(f"task {task.key} has no scripted expert (make_expert) to copy")
    epochs = 40 if epochs is None else epochs
    workers = max(1, (mp.cpu_count() or 2) - 2) if workers is None else workers
    t0 = time.time()
    torch.manual_seed(seed)   # seeds weight init and batch order; the pre-package trainer left torch unseeded
    X, Y, demo = collect_dataset(task.key, workspace, episodes, max_sigma, seed, workers)
    print(f"collected {len(X)} samples from {episodes} noisy demos in {time.time() - t0:.0f}s; demo outcomes {dict(demo)}",
          flush=True)

    mu, sd = X.mean(0), X.std(0) + 1e-3
    Xn = torch.as_tensor((X - mu) / sd)
    Yt = torch.as_tensor(np.clip(Y, -0.97, 0.97))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                        nn.Linear(hidden, Y.shape[1])).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, epochs))
    n = len(Xn)
    perm = torch.randperm(n)
    val = perm[: n // 20]
    tr = perm[n // 20:]
    for ep in range(epochs):
        net.train()
        idx = tr[torch.randperm(len(tr))]
        for i in range(0, len(idx), 1024):
            b = idx[i:i + 1024]
            loss = ((torch.tanh(net(Xn[b].to(dev))) - Yt[b].to(dev)) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if ep % 10 == 9 or ep == epochs - 1:
            with torch.no_grad():
                vl = ((torch.tanh(net(Xn[val].to(dev))) - Yt[val].to(dev)) ** 2).mean().item()
            print(f"epoch {ep + 1}: train {loss.item():.4f}  val {vl:.4f}", flush=True)

    # fold the normalization into the first layer: W(x - mu)/sd + b = (W/sd) x + (b - W mu/sd)
    net = net.cpu()
    pol = MLPPolicy([X.shape[1], hidden, hidden, Y.shape[1]], "relu", "tanh")
    W0, b0 = net[0].weight.data, net[0].bias.data
    pol.layers[0].weight.data = W0 / torch.as_tensor(sd)[None, :]
    pol.layers[0].bias.data = b0 - (W0 * torch.as_tensor(mu / sd)[None, :]).sum(1)
    pol.layers[1].load_state_dict(net[2].state_dict())
    pol.layers[2].load_state_dict(net[4].state_dict())
    with torch.no_grad():
        chk = (torch.tanh(net(Xn[:512])) - pol.to_action(pol(torch.as_tensor(X[:512])))).abs().max().item()
    assert chk < 1e-4, f"folding the normalization changed the outputs by {chk}"
    out.parent.mkdir(parents=True, exist_ok=True)
    save_torch(pol.eval(), out)

    ev = evaluate(task.key, workspace, out, range(100000, 100000 + eval_episodes), workers)
    meta = {"task": task.key, "episodes": episodes, "samples": int(len(X)), "demo_outcomes": dict(demo), "epochs": epochs,
            "hidden": hidden, "max_sigma": max_sigma, "seed": seed, "eval_seeds": [100000, 100000 + eval_episodes],
            "eval": ev, "minutes": round((time.time() - t0) / 60, 1)}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(ev, indent=1))
    print(f"saved {out} ({meta['minutes']} min)")
    return ev


def build_parser():
    ap = argparse.ArgumentParser(prog="armedit train", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task_key", nargs="?", metavar="task", help="task, e.g. so100/sort (default so100/sort)")
    ap.add_argument("--task", dest="task_opt", help="old spelling; a bare name like 'sort' means so100/sort")
    ap.add_argument("--workspace", help="workspace folder (default: $ARMEDIT_WORKSPACE or the nearest armedit.toml)")
    ap.add_argument("--out", help="where to save the policy (default <workspace>/models/<robot>_<task>_bc.pt)")
    ap.add_argument("--episodes", type=int, default=3000)
    ap.add_argument("--max-sigma", type=float, default=0.4, help="DART noise std, drawn per episode from [0, max]")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 2))
    ap.add_argument("--eval", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0,
                    help="seeds demos, weight init and batch order; training is reproducible (the old trainer did not seed torch)")
    return ap


def main(argv=None, default_models_dir: Path | None = None) -> int:
    """`armedit train`. `default_models_dir` (the legacy arm/train_bc.py shim, see SDP/legacy, passes its models/
    folder) replaces the workspace models folder as the default output place."""
    from armedit.workspace import NoWorkspaceError, find_workspace
    a = build_parser().parse_args(argv)
    key = a.task_key or a.task_opt or "so100/sort"
    if "/" not in key:
        key = f"so100/{key}"
    try:
        ws = find_workspace(Path(a.workspace) if a.workspace else None)
    except NoWorkspaceError as e:
        if a.workspace or (a.out is None and default_models_dir is None):
            sys.exit(str(e))
        ws = None
    from armedit.registry import UnknownTaskError, get_task
    try:
        task = get_task(key, ws.root if ws else None)
    except UnknownTaskError as e:
        sys.exit(str(e.args[0]))
    if a.out:
        out = Path(a.out)
    else:
        models = Path(default_models_dir) if default_models_dir else ws.path("models")
        out = models / f"{task.robot}_{task.name}_bc.pt"
    try:
        train_bc(task, out, episodes=a.episodes, epochs=a.epochs, seed=a.seed, workers=a.workers, max_sigma=a.max_sigma,
                 hidden=a.hidden, eval_episodes=a.eval, workspace=ws.root if ws else None)
    except ValueError as e:
        sys.exit(str(e))
    return 0


if __name__ == "__main__":
    sys.exit(main())
