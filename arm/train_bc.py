"""Train an SO-100 policy by copying its scripted expert (behavior cloning with DART noise).

    python arm/train_bc.py --task sort        # collect, train, evaluate, save models/so100_sort_bc.pt
    python arm/train_bc.py --task stack       # same for stacking: models/so100_stack_bc.pt
    python arm/train_bc.py --task transport   # same for transport over a wall: models/so100_transport_bc.pt
    python arm/train_bc.py --task stack --episodes 4000

Perception noise: environments that perceive objects with noise (stacking) return noisy observations;
the expert acts on env.clean_obs() (the truth) and the policy learns from the noisy observation, so it
learns to act well from imperfect perception.

DART: while collecting, the *executed* action is the expert's plus noise, but the *recorded* label is
the expert's clean action. The policy then sees the off-course states its own small mistakes lead to,
and learns how the expert recovers from them. The result is a plain ReLU MLP (armedit.policy.MLPPolicy,
tanh output) with the observation normalization folded into its first layer, so the skill loads it
directly with load_torch.
"""

import argparse
import collections
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "arm"))
sys.path.insert(0, str(ROOT / ".claude" / "skills" / "arm-edit-agent" / "scripts"))
from armedit.policy import MLPPolicy, save_torch  # noqa: E402

TASKS = {   # task -> (module, env class, expert class, output model)
    "sort": ("so100_sort", "So100SortEnv", "ScriptedExpert", ROOT / "models" / "so100_sort_bc.pt"),
    "stack": ("so100_stack", "So100StackEnv", "StackExpert", ROOT / "models" / "so100_stack_bc.pt"),
    "transport": ("so100_transport", "So100TransportEnv", "TransportExpert", ROOT / "models" / "so100_transport_bc.pt"),
}


def _make(task):
    import importlib
    mod, env_cls, ex_cls, _ = TASKS[task]
    m = importlib.import_module(mod)
    return getattr(m, env_cls)(), getattr(m, ex_cls)()


def _collect(args):
    task, seed, sigma = args
    env, ex = _make(task)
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
    task, seed, path = args
    from armedit.policy import load_torch
    torch.set_num_threads(1)
    pol = load_torch(path)
    env, _ = _make(task)
    o, _ = env.reset(seed=seed)
    done, info = False, {}
    while not done:
        o, _, term, trunc, info = env.step(pol.act(o))
        done = term or trunc
    place = env.placement()[:2].tolist() if hasattr(env, "placement") and info["outcome"] == "success" else None
    return getattr(env, "is_red", None), info["outcome"], env.t, place


def evaluate(task, path, seeds, workers):
    with mp.get_context("spawn").Pool(workers) as pool:
        rows = pool.map(_evaluate, [(task, s, str(path)) for s in seeds])
    out = collections.Counter(r[1] for r in rows)
    res = {"n": len(rows), "success": out["success"] / len(rows), "outcomes": dict(out),
           "mean_steps": float(np.mean([r[2] for r in rows]))}
    if rows[0][0] is not None:
        res["by_color"] = {c: dict(collections.Counter(r[1] for r in rows if r[0] == (c == "red"))) for c in ("red", "blue")}
    places = np.array([r[3] for r in rows if r[3] is not None])
    if len(places):
        res["placement_offset_cm"] = {"mean": (places.mean(0) * 100).round(2).tolist(), "sd": (places.std(0) * 100).round(2).tolist()}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(TASKS), default="sort")
    ap.add_argument("--episodes", type=int, default=3000)
    ap.add_argument("--max-sigma", type=float, default=0.4, help="DART noise std, drawn per episode from [0, max]")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 2))
    ap.add_argument("--eval", type=int, default=200)
    a = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(0)
    OUT = TASKS[a.task][3]
    jobs = [(a.task, s, float(rng.uniform(0, a.max_sigma))) for s in range(a.episodes)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(_collect, jobs, chunksize=8)
    X = np.concatenate([r[0] for r in res]).astype(np.float32)
    Y = np.concatenate([r[1] for r in res]).astype(np.float32)
    demo = collections.Counter(r[2] for r in res)
    print(f"collected {len(X)} samples from {a.episodes} noisy demos in {time.time() - t0:.0f}s; demo outcomes {dict(demo)}",
          flush=True)

    mu, sd = X.mean(0), X.std(0) + 1e-3
    Xn = torch.as_tensor((X - mu) / sd)
    Yt = torch.as_tensor(np.clip(Y, -0.97, 0.97))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = nn.Sequential(nn.Linear(X.shape[1], a.hidden), nn.ReLU(), nn.Linear(a.hidden, a.hidden), nn.ReLU(),
                        nn.Linear(a.hidden, Y.shape[1])).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    n = len(Xn)
    perm = torch.randperm(n)
    val = perm[: n // 20]
    tr = perm[n // 20:]
    for ep in range(a.epochs):
        net.train()
        idx = tr[torch.randperm(len(tr))]
        for i in range(0, len(idx), 1024):
            b = idx[i:i + 1024]
            loss = ((torch.tanh(net(Xn[b].to(dev))) - Yt[b].to(dev)) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if ep % 10 == 9 or ep == a.epochs - 1:
            with torch.no_grad():
                vl = ((torch.tanh(net(Xn[val].to(dev))) - Yt[val].to(dev)) ** 2).mean().item()
            print(f"epoch {ep + 1}: train {loss.item():.4f}  val {vl:.4f}", flush=True)

    # fold the normalization into the first layer: W(x - mu)/sd + b = (W/sd) x + (b - W mu/sd)
    net = net.cpu()
    pol = MLPPolicy([X.shape[1], a.hidden, a.hidden, Y.shape[1]], "relu", "tanh")
    W0, b0 = net[0].weight.data, net[0].bias.data
    pol.layers[0].weight.data = W0 / torch.as_tensor(sd)[None, :]
    pol.layers[0].bias.data = b0 - (W0 * torch.as_tensor(mu / sd)[None, :]).sum(1)
    pol.layers[1].load_state_dict(net[2].state_dict())
    pol.layers[2].load_state_dict(net[4].state_dict())
    with torch.no_grad():
        chk = (torch.tanh(net(Xn[:512])) - pol.to_action(pol(torch.as_tensor(X[:512])))).abs().max().item()
    assert chk < 1e-4, f"folding the normalization changed the outputs by {chk}"
    OUT.parent.mkdir(exist_ok=True)
    save_torch(pol.eval(), OUT)

    ev = evaluate(a.task, OUT, range(100000, 100000 + a.eval), a.workers)
    meta = {"task": a.task, "episodes": a.episodes, "samples": int(len(X)), "demo_outcomes": dict(demo), "epochs": a.epochs,
            "hidden": a.hidden, "max_sigma": a.max_sigma, "eval_seeds": [100000, 100000 + a.eval], "eval": ev,
            "minutes": round((time.time() - t0) / 60, 1)}
    OUT.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(ev, indent=1))
    print(f"saved {OUT} ({meta['minutes']} min)")


if __name__ == "__main__":
    main()
