# Writing the task adapter

The adapter is the only task-specific code. Copy `templates/task_template.py` to
`<workspace>/tasks/<name>.py`. The working example is the built-in task `so100/sort` (the armedit package's
`armedit/tasks/so100/sort.py`): an SO-100 arm sorting blocks by color in MuJoCo, a 23-256-256-6 ReLU MLP
loaded with `load_torch`, joint actions, phase and color variables, release-point metrics and outcomes.

## Required
- `NAME`: short id; the run directory is `runs/<NAME>/`.
- `DESCRIPTION`: the user's description, verbatim. It's your vocabulary source and the claim `setup`
  checks against.
- `make_env()`: a fresh gymnasium-compatible env (`reset(seed=...)`, `step(action)`).
- `load_policy()`: returns an `armedit.policy.MLPPolicy`.
- `ACTIONS`: names of discrete actions, or of continuous action dimensions (for an arm: joint names).
- `VARIABLES`: `{name: (fn(obs_batch) -> array, "continuous" | "binary")}`.

## Optional
- `outcome(last_reward, terminated, truncated, info) -> str`: how an episode ended ("success",
  "wrong_bin", "dropped", "timeout"). Outcomes other than "success" and "rest" (a neutral ending) count
  as bad when checking an edit's safety.
- `SUCCESS_RETURN`: return counted as success (also defines "damaging" in the survey).
- `METRICS`: `{name: fn(actions) -> float}` or `{name: fn(actions, states) -> float}`: per-episode
  metrics. Behavior groups use them as member metrics, applied to the in-scope steps only, so write
  them as per-step averages (a mean, not a sum). Simple per-step quantities can instead be written
  directly in group.yaml as `"step: <formula>"`.
- `SEEDS`: override default seed ranges, e.g. `{"val_rollouts": (100, 160)}` for noisier tasks.

## Loading models
```python
from armedit.policy import load_hub, load_sb3, load_torch
load_torch("<workspace>/models/so100_sort_bc.pt")   # a saved MLPPolicy (what `armedit train so100/sort` writes)
load_torch("<workspace>/runs/so100/sort/groups/placement/edits/top_left/policy_edited.pt")   # an edited copy
load_sb3("<workspace>/models/arm_policy.zip", "td3")        # a Stable-Baselines3 zip: dqn | ppo | a2c | sac | td3 | ddpg
load_hub("<org>/<repo>", "<model>.zip", "sac")  # an SB3 model from the Hugging Face hub
```
SB3 doesn't store the activation; defaults are ReLU (dqn/sac/td3/ddpg) and tanh (ppo/a2c). Pass
`activation=` if the model was trained otherwise. Only the actor is loaded. The skill supports plain
MLPs (Linear + activation); refuse other architectures (convolutional, transformer) with a clear
message: they're out of scope.

Check right after writing the adapter that the loaded policy reproduces its known performance
(`setup` does this). A wrong activation or a missing observation normalizer shows up as a policy that
suddenly can't do its job.

## Choosing variables: this decides what rules can say
1. All raw observation fields, with readable names (`q_elbow`, `c_jaw`, `grip_x`, `block_x`).
2. Derived quantities the description mentions or implies: distances (`grip_block_dist`,
   `grip_to_left_bin`), positions relative to a target (`grip_dx_bin`), contact flags (`holding`),
   categorical facts as binaries (`block_is_red`), speeds.
3. Phase indicators if the task has phases (reach, grasp, carry, release, home), computed from state,
   and useful combinations (`carry_red` = holding a red block).
4. Keep it under ~20: every variable multiplies the condition search.

Binary variables should be `int` 0/1 arrays. Continuous ones should be on natural scales.

## SO-100 arm notes
- The MuJoCo scene must be wrapped as a gymnasium `Env` whose observation is exactly what the policy
  was trained on (joint angles, velocities, object and goal positions), in the same order and units.
- `ACTIONS` are the 6 joint names (`Rotation`, `Pitch`, `Elbow`, `Wrist_Pitch`, `Wrist_Roll`, `Jaw`);
  members, `targets` and edits then name a joint (`--target Rotation`).
- Define `outcome` from the task: success (block in the correct bin), wrong_bin, dropped, timeout.
- For sorting, useful `METRICS`: per-color placement (`placed_red`, `wrongbin_blue`), where the block is
  let go and where it comes to rest relative to its bin (`release_dx`, `land_dx_red`), joint effort,
  jaw activity. Write per-episode values as `fn(actions, states)` and return NaN when the metric doesn't
  apply (e.g. a red-block metric on a blue episode).
- Edits like "put red blocks in the right bin" target outcomes, so prefer `run` + `check-rule`
  experiments around the bin-choice rules before planning an edit.
