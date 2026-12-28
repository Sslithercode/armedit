# armedit

Understand, audit and edit small robot-arm control policies without retraining.

[![Armedit finds the neurons behind release height and lowers it](docs/media/armedit-trailer.gif)](docs/media/armedit-trailer.mp4)

**[Watch the 29-second trailer with sound](docs/media/armedit-trailer.mp4).** The animation is an illustrated,
simplified version of the workflow. The 8.4 to 4.4 cm release height is from simulation; the two clips near the end
are a real SO-100, with the height edit at 11% (5.6 cm) and 100% (2.2 cm) and the corner edit on in both.

armedit finds the neurons behind a behavior of a trained policy (for example "which bin does the arm choose?"),
checks them against random interventions, and edits the weights through them with side-effect checks and exact
undo. Robot arms come first: the SO-100 arm in MuJoCo, with three built-in tasks (`so100/sort`, `so100/stack`,
`so100/transport`). Any small MLP control policy from PyTorch or Stable-Baselines3 can be wrapped as a task.

## Install

Python 3.10 or newer. Use [uv](https://docs.astral.sh/uv/):

```
uv add "armedit[all] @ git+https://github.com/Sslithercode/armedit"
```

Extras: `dashboard`, `hardware` (real arm, needs Python 3.12), `mcp`, `hub`, `all`, `dev`. The core install
(`uv add "armedit @ git+https://github.com/Sslithercode/armedit"`) is enough for everything on this page.

## First steps

```
armedit init my-workspace        # armedit.toml, folders, and example runs you can inspect
armedit tasks --workspace my-workspace
```

`armedit tasks` lists the registered tasks, plus any you add to the workspace:

```
so100/sort        An SO-100 robot arm picks up a block from the table and drops it into a bin by color ...
so100/stack       An SO-100 robot arm picks up a small red block from the table and stacks it on top of a larger blue base block
so100/transport   An SO-100 robot arm picks up a red block on its right, lifts it, carries it over a 4 cm wall ...
```

A workspace is the folder where your runs, saved edits, traces, calibration and own tasks live. Every command finds
it from `--workspace`, `$ARMEDIT_WORKSPACE`, or the nearest `armedit.toml` above the current folder.

## One worked command

`armedit init` copies example runs for `so100/sort`. Ask where one behavior group (`bin_swap`) stands:

```
armedit status --task so100/sort --workspace my-workspace --group bin_swap
```

It prints which checkpoints passed and the next command to run (JSON). Other commands work the same way
(`--task`, `--workspace`, then the command's own options); `armedit <command> --help` lists them. The example runs hold behavior-group
cards (`status --group ...`), not whole-network rules, so `armedit rulebook --task so100/sort --show` is empty
until you verify rules of your own.

## Versions

An accepted edit (`edit-accept`) is stored as a layer over the run's original policy, which is never changed.
`armedit history` lists the layers and versions; `disable`, `enable`, `revert` and `checkout` change which ones
run, and `verify` re-checks a layer on the layers now below it. For deployment, write the active version as one
weights file:

```
armedit merge --task so100/sort --workspace my-workspace --out sort_edited.pt
```

It also writes `sort_edited.pt.manifest.json`: the base, each layer's id and request, the version and the
weights hash.

## On a real SO-100

With the `hardware` extra, the sorting networks run on the real arm. `run` drives the run's active version, so
`enable`, `disable` and `revert` decide what the arm does:

```
armedit hardware run --fake                     # try it on a simulated stand-in arm first
armedit hardware run --block 0 20 --color orange
```

The arm needs a joint map first: Claude can guide you through it with a camera, using the skill. Calibration, the
safety limits and every command are in [docs/hardware.md](docs/hardware.md).

## Your own task and policy

```
armedit new-task pick_lift --workspace my-workspace    # writes my-workspace/tasks/pick_lift.py
armedit train so100/pick_lift --workspace my-workspace
```

`new-task` writes a small working task (pick up a block and lift it) to edit; `train` copies the task's scripted
expert into an MLP policy, saved as `my-workspace/models/so100_pick_lift_bc.pt`. Every command on
`so100/pick_lift` (`armedit setup --task so100/pick_lift --workspace my-workspace`, and so on) then uses that
policy. See [docs/tasks.md](docs/tasks.md).

## Where things are

| Path | What it is |
| --- | --- |
| `src/armedit/` | The package: the `armedit` CLI (`cli/`), operations (`ops/`), workspaces (`workspace.py`), the registry of robots and tasks (`registry.py`, entry-point groups `armedit.robots` and `armedit.tasks`), the task record (`tasks/base.py`), shared environment parts (`envs/`, `tasks/so100/parts.py`), the SO-100 robot (`robots/so100/`), the trainer (`train/`) and the packaged example runs (`examples/`). |
| `src/armedit/hardware/` | The real arm: calibration, the safety gate, the run loop, the LeRobot driver and a simulated stand-in arm. |
| `tests/` | The package tests (`tests/golden/`: reference outputs recorded from the original research code; `tests/fixtures/`: small test inputs). |
| `docs/` | User docs (`tasks.md`, `hardware.md`) and design notes (`docs/superpowers/`). |
| `tools/` | Maintainer scripts (`build_examples.py` rebuilds the packaged example runs). |
| `skill/arm-edit-agent/` | The Claude Code skill, which drives the same operations through the installed package. To use it, install armedit in your project, copy `skill/arm-edit-agent/` into the project's `.claude/skills/` (or `~/.claude/skills/`), and run `armedit init`; the skill then runs `armedit <command> --task <robot/task> --workspace <dir> ...`. |

The original research code (the local dashboard, the old environments and task adapters, and the golden-file
recorder) is archived outside the repository. Plan 3 brings the dashboard into the package.

## Status

Done: the foundation (plan 1 of 4: installable package, workspaces, registry, CLI, training and the task template),
versioned edits, and the real-arm runner (`armedit.hardware`, sorting only).

- Plan 2: an MCP server, the Claude skill on top of the package, and standardized agent traces.
- Plan 3: the dashboard moves into the package.
- Plan 4: CI and full docs.

The design is in `docs/superpowers/specs/2026-12-10-armedit-library-design.md`.

## License

Copyright (C) 2026 Sslithercode. armedit is free software under the [GNU Affero General Public License v3.0](LICENSE)
(AGPL-3.0-only): if you distribute a modified version, or let people use one over a network, you must offer them its
source under the same license. It comes with no warranty.

The SO-100 model in `src/armedit/robots/so100/assets/` is from MuJoCo Menagerie and keeps its own
[Apache-2.0 license](src/armedit/robots/so100/assets/LICENSE).
