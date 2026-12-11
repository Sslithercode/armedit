"""Fixed state bank: every state the policy visits on fixed seeds, split by episode.

train and val live in <run>/bank/; test lives in <run>/heldout/ and is only read by final-eval.
"""

import json
from pathlib import Path

import numpy as np


def build(runner, run_dir: Path):
    task = runner.task
    (run_dir / "bank").mkdir(parents=True, exist_ok=True)
    (run_dir / "heldout").mkdir(parents=True, exist_ok=True)
    summary = {}
    for split in ("train", "val", "test"):
        seeds = list(task.seeds[split])
        eps = runner.episodes(seeds, record=True)
        obs = np.concatenate([e["_states"] for e in eps]).astype(np.float32)
        seed_col = np.concatenate([np.full(len(e["_states"]), e["seed"]) for e in eps])
        target = run_dir / ("heldout" if split == "test" else "bank") / f"{split}.npz"
        np.savez_compressed(target, obs=obs, seed=seed_col)
        summary[split] = {"seeds": [seeds[0], seeds[-1]], "states": int(len(obs)),
                          "mean_return": float(np.mean([e["return"] for e in eps]))}
    (run_dir / "bank" / "meta.json").write_text(json.dumps(summary, indent=1))
    return summary


def top_up_val(runner, run_dir: Path, n):
    """Record n more episodes' states (seeds from task.seeds["val_extra"]) into bank/val_extra.npz, used
    alongside val by the step-3 MCC check. Never touches the test split."""
    seeds = list(runner.task.seeds["val_extra"])[:int(n)]
    if not seeds:
        return {"seeds": [], "states": 0}
    eps = runner.episodes(seeds, record=True)
    obs = np.concatenate([e["_states"] for e in eps]).astype(np.float32)
    seed_col = np.concatenate([np.full(len(e["_states"]), e["seed"]) for e in eps])
    (run_dir / "bank").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(run_dir / "bank" / "val_extra.npz", obs=obs, seed=seed_col)
    out = {"seeds": [seeds[0], seeds[-1]], "episodes": len(seeds), "states": int(len(obs))}
    if int(n) > len(seeds):
        out["capped"] = f"asked for {n}; the val_extra seed range holds {len(seeds)} (override SEEDS['val_extra'] in the adapter)"
    return out


def load(run_dir: Path, split: str, allow_test=False):
    run_dir = Path(run_dir)
    if split == "test":
        if not allow_test:
            raise PermissionError("the test split is held out; only final-eval reads it")
        return dict(np.load(run_dir / "heldout" / "test.npz"))
    p = run_dir / "bank" / f"{split}.npz"
    if not p.exists():
        raise FileNotFoundError(f"no state bank at {p}; run `armedit setup --task ...` first")
    return dict(np.load(p))
