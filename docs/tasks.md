# Write your own task

A task is everything armedit needs to know about one policy and its environment, in one `TaskSpec`
(`armedit.tasks.base.TaskSpec`, a frozen dataclass). The quickest start is the template:

```
armedit new-task pick_lift --workspace my-workspace
```

This writes `my-workspace/tasks/pick_lift.py`, a small working SO-100 task (pick up one block, lift it above
`LIFT_Z`). `armedit tasks --workspace my-workspace` then lists `so100/pick_lift`. Names are lowercase letters, digits
and underscores, starting with a letter; Python keywords, Windows device names (`con`, `nul`, `com1`, ...) and
built-in task names are refused, and an existing file is never overwritten.

## The file

The file defines a module-level `TASK = TaskSpec(...)`. The template builds it from three parts:

- `TaskEnv(ArmEnv)`: the gymnasium environment. Set `max_steps`, `obs_names` and `grasp_object`; implement
  `add_objects` (scene), `observe` (the observation vector), `reset_task` (randomize a start) and `task_step`
  (return reward, terminated, info; put `info["outcome"]` there).
- `TaskExpert(parts.PickExpert)`: a scripted demonstrator, a pure function of the observation, used by `armedit train`.
- `TASK`: the record below.

## TaskSpec fields

| Field | Meaning |
| --- | --- |
| `robot` | Robot name, `"so100"`. |
| `name` | Task name; the registry key is `robot/name` (`TaskSpec.key`). |
| `description` | One or two sentences; `armedit tasks` prints the first. |
| `make_env` | Callable returning the gymnasium environment. |
| `make_expert` | Callable returning the scripted expert, or `None` (then `armedit train` cannot copy it). |
| `inputs` | Names of the observation entries, in order. |
| `actions` | Names of the action outputs (the template uses `PROFILE.sim_joints`). |
| `variables` | `{name: (function, kind)}`: named quantities computed from batches of observations, kind `"continuous"` or `"binary"`; behaviors are described with these. |
| `metrics` | `{name: function}`: per-episode measurements (the template: `jaw_activity`, `arm_effort`). |
| `outcome` | Function `(last_reward, terminated, truncated, info)` returning an outcome label, or `None`. |
| `success_return` | Episode return that counts as success, or `None`. |
| `seeds` | `{split: range}` of episode seeds (the template uses `DEFAULT_SEEDS`). |
| `default_model` | File name of the default policy: in `<workspace>/models/` for a task file in your workspace (the template's `so100_<name>_bc.pt` is what `armedit train` writes), in the package's `armedit/tasks/<robot>/models/` for a built-in task. |
| `hardware` | Optional dict of real-arm settings (default `None`: `armedit hardware run` refuses the task). `env` names the class that rebuilds the inputs on the arm (`"module:Class"`); see `so100/sort`. |
| `policy_loader` | Optional callable loading the policy, for classic adapter files (default `None`). |

## Train a policy for it

```
armedit train so100/pick_lift --workspace my-workspace
```

`train` collects noisy demonstrations of the expert, fits an MLP and writes the `.pt` plus a `.json` with the
settings and evaluation, by default to `my-workspace/models/so100_pick_lift_bc.pt`: the task's `default_model`,
so every command on the task uses it from then on:

```
armedit setup --task so100/pick_lift --workspace my-workspace
```

(`--out` saves elsewhere, for example to compare settings; commands keep using `default_model`.) Training is seeded (`--seed`), so a run can be repeated. Outputs must go in your workspace.
`armedit train --help` lists the options (`--episodes`, `--epochs`, `--hidden`, `--workers`, `--eval`).

## Add a task from a package

Other packages can register tasks and robots through entry points in the groups `armedit.tasks` and `armedit.robots`
(see `[project.entry-points]` in this repository's `pyproject.toml`); the value points at a `TaskSpec` or robot profile.
