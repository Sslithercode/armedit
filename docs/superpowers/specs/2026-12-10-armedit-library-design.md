# armedit as a library, MCP server and skill: design

Date: 2026-12-10. Status: draft for approval.

## Intent and why

armedit lets an LLM agent (Claude, through a skill) find the neurons behind one behavior of a trained robot-arm
policy and edit the weights to change that behavior, with checks and exact undo, without retraining. It works
today, but only inside this research folder: the core library is hidden in `.claude/skills/arm-edit-agent/scripts/`,
every part finds the others through `sys.path` inserts, the MuJoCo environments and task adapters are split and
duplicated, the real-arm layer copies the simulation's constants, and one flat list of ~100 dependencies installs
everything.

The goal is a **fresh install that just works** for **an SO-100 owner who wants the whole thing**: the library,
the trained networks, the simulation, the dashboard, the real arm, an MCP server and the Claude skill. It ships
the SO-100 model only, none of the research material. More robots (with their own simulations) will be added
later, so robots and tasks must be pluggable from the start. Every agent session must leave a complete,
replayable trace in a standard format, because the traces will be used **to train and tune models**; a reviewer
view of them is the most important next step after this work, not part of it.

## Goals

1. `uv add "armedit[all]"` (from the git repo in v1) on a clean machine, then `armedit init`, gives a working
   workspace: the three SO-100 tasks, their trained networks, a worked example of saved edits, the dashboard, the
   MCP server and the skill, with no other download.
2. One Python package, `armedit`, with optional extras so the core does not pull in the dashboard, LeRobot or MCP.
3. Robots and tasks are found through a registry. The SO-100 is the only robot in v1, but adding a robot is a
   new robot profile (model files, joints, limits, home pose, real-arm driver), not a change to the core.
4. One standard task definition: environment, scripted expert, observation and action names, variables, metrics,
   seeds and default network, in one place. `armedit train <task>` and `armedit new-task` work the same for every
   task.
5. One operations layer used by the CLI, the MCP server and the dashboard. The skill calls the MCP tools.
6. A standard trace of every agent session: every model turn, tool call and result, and every finding and edit it
   produced, linked by IDs, complete enough to replay and to export as training data.
7. User data lives in a workspace outside the package. Machine settings live in a config file, not in code.
8. The rebuilt code reproduces today's results exactly (see Constraints).

## Non-goals (v1)

- SO-101 or any second robot (designed for, not built). Networks for other robots.
- New tasks, vision policies, composing clashing edits, repeated real-arm statistics.
- The trace reviewer view (next step after this).
- Resuming an interrupted agent session from its trace (wanted later; the trace format should keep enough
  state, such as the session id, the run checkpoints and the last completed step, that this can be added).
- Real-arm support for stacking and transport (sorting only, as today).
- Publishing to PyPI (install from the git repo in v1). The `hardware` extra keeps LeRobot's git pin, which PyPI
  does not accept; moving to a released LeRobot version (and re-validating the real arm against it) is the step
  that comes with publishing, not part of v1.
- Hosting models or runs on the Hugging Face Hub.

## Anti-goals (failure even if it technically works)

- A fresh install that pulls the 2.5 GB menagerie, the studies, old runs or SDP material.
- Any change in what the methods compute: different rollouts, metrics or check results for the same seeds.
- A real-arm run possible without a calibration and the safety limits active.
- Traces that silently miss model turns or tool calls, or that cannot be tied back to the edits they produced.
- Any part reaching another through `sys.path` or paths relative to the source tree.
- Writing user data inside the installed package.

## Constraints

- Development on Windows 11; must also work on Linux (and should on macOS). Package manager: uv (`uv add`, never
  pip). PowerShell and Git Bash both used.
- Python: today pinned to 3.12 because the LeRobot hardware commands needed it. The core should support 3.10 to
  3.12+; only the `hardware` extra may pin narrower. The builder confirms the range against LeRobot's pin.
- LeRobot is installed from a pinned git commit (`6a0137d…`); keep that pin for the `hardware` extra.
- The SO-100 model (`mujoco_menagerie/trs_so_arm100`, 3.8 MB, Apache-2.0) is vendored into the package with its
  LICENSE and attribution.
- **Equivalence.** Before any code moves, record golden files on fixed seeds: for each task and network, the
  observation and action sequence and outcome of the first N episodes; the setup/null-baseline numbers; and the
  edit-check results of the saved edits (sort: `swap_bins`, `top_left`, `lower_release`; stack: the 1 cm edit).
  After the rebuild these must match exactly (floats to 1e-6 where nondeterminism allows, discrete outcomes
  exactly). The dashboard's existing test that its episode matches the library's to 1e-6 is kept.
  *Scope of "exactly" (builder's call, recorded here):* exact equivalence is a hard gate under the lock file on
  Windows, where the golden files are recorded. Linux CI runs the same comparison with float tolerance and treats
  any discrete flip (outcome, pass/fail) as a failure to investigate, not an automatic gate, until Linux golden
  files exist. User installs get compatible-release bounds (`~=`) on mujoco and torch rather than exact pins.
- The rollout cache is keyed by weights hash and intervention spec; it must also include an environment version
  and the mujoco, torch and numpy versions, so a cache from another environment or library version is never
  reused.
- Existing safety behaviour of the real layer is kept: step cap, table-height limit, settled-grip check, gripper
  squeeze limit; a stop must always work.
- The dashboard rule stays: it never writes to runs, models, tasks or the skill, only to its own workspace
  folders. The agent's protection check (protected paths) is kept and pointed at the new locations.
- Not a git repo today. The rebuild happens in place: research material moves to `SDP/` (excluded from git and
  from the package), then `git init`. Commits only when the user asks.

## Approaches considered

- **A. One package with optional extras and an entry-point registry (chosen).** One repo, one install; extras
  gate heavy dependencies; robots and tasks register through Python entry points so a future robot can live in
  armedit or ship as its own `armedit-<robot>` package without core changes. Trade-off: core and robot release
  together. Chosen because it matches "one fresh install with SO-100 included", has one version to manage, and
  moving a robot out to its own package later is mechanical.
- **B. Several packages in one repo** (`armedit-core`, `armedit-so100`, `armedit-hardware`, `armedit-dashboard`,
  `armedit-mcp`). Cleanest boundaries, but five versions, five builds and cross-pinning for one robot and one
  maintainer.
- **C. Small core plus content downloaded on demand** (robots, tasks, networks from the Hub). Smallest install,
  but needs hosting and a network, and "fresh install just works" then depends on a download. Too early.

## Design

### Package layout

```
armedit/                       repo root
  pyproject.toml               one package, extras below, entry points
  src/armedit/
    core/        today's armedit/ modules: policy, bank, analysis, interventions, edit, checks, sideeffects,
                 behavior, structure, conditions, rulebook, workflow, rollouts, thresholds.yaml
    ops/         the operations layer: one function per command (setup, survey, profile, localize, ...,
                 edit-check, edit-undo, status). Takes typed arguments, returns structured results, writes the
                 same run records as today. No argparse, no printing.
    cli/         `armedit` command (argparse or similar) over ops + workspace/train/dashboard/hardware/mcp/skill
    mcp/         MCP server over ops (one tool per operation) + trace capture of every call it serves
    robots/
      base.py    RobotProfile
      so100/     profile.py, assets/ (vendored trs_so_arm100: XML, meshes, LICENSE)
    envs/
      base.py    ArmEnv: builds the scene from a RobotProfile plus task objects, grasp assist, control loop
      ik.py      shared IK / waypoint helpers used by the scripted experts
    tasks/
      base.py    TaskSpec (see below) and the adapter the core consumes
      sort.py, stack.py, transport.py
      models/    so100_sort_bc.pt, so100_stack_bc.pt, so100_transport_bc.pt + .json stats
    train/       behavior cloning (today's arm/train_bc.py), driven by TaskSpec
    trace/       session record schema, writer, importers, export
    workspace.py finding and creating workspaces, reading armedit.toml
    registry.py  entry-point lookup for robots and tasks
    dashboard/   server + static files (package data), reads the workspace
    hardware/    today's physical/, generalized over RobotProfile; LeRobot driver and FakeArm (sim) driver
    skill/       SKILL.md, references/, templates/, evals/ (installed by `armedit skill install`)
    examples/    a curated example workspace (runs for the saved edits, no caches)
  tests/
```

### Extras

| Extra | Adds | Used by |
|---|---|---|
| (core) | numpy, torch, scipy, scikit-learn, pyyaml, mujoco, gymnasium | library, ops, CLI, tasks, training |
| `dashboard` | fastapi, uvicorn, python-multipart | `armedit dashboard` |
| `hardware` | lerobot (pinned commit), pyserial, opencv | `armedit hardware ...`, dashboard Real tab |
| `mcp` | the MCP Python SDK | `armedit mcp` |
| `all` | all of the above | the SO-100 owner |
| `dev` | pytest, build tools | tests, CI |

Mujoco and gymnasium are core because the tasks ship with the package and nothing works without a simulation.
The builder derives exact lower bounds from what is used today; no blanket pinning of every transitive package
(the lock file does that for development).

### Robot profile

A `RobotProfile` holds everything about one arm, used by both simulation and the real layer:
name; model XML path (package resource); joint names in the simulator and the motor names of the real driver;
joint ranges; home pose; action scale; grip-point and finger-tip site definitions (today added in each env's
`build_model`); jaw angles (open, closed, grasp, release); the default real driver (LeRobot `so100_follower`) and
its default robot id. Registered under entry point group `armedit.robots` (`so100 = armedit.robots.so100:PROFILE`).
Per-arm calibration (the joint map today in `physical/joint_map.json`) is **not** in the profile: it is created
by `armedit hardware calibrate` and stored in the workspace.

### Standard task definition

**A task belongs to one robot (user's decision).** Positions of blocks, bins, walls and pads depend on the arm's
reach, so each robot gets its own task definitions and networks: `so100/sort` now, later `so101/sort` as a
separate task. Duplication is kept low by building tasks from shared parts (scene pieces, observation builders,
expert helpers, metric functions), not by making one task robot-independent. Registry names are
`<robot>/<task>`; run folders are `runs/<robot>/<task>/` (the example records are migrated from today's
`runs/so100_sort/`). v1 does not need to make scenes or observations robot-generic.

A `TaskSpec` replaces today's pair of `arm/so100_<task>.py` + `tasks/so100_<task>.py`. It declares:
- `name`, `description`, `robot` (profile name)
- `scene(spec, robot)`: adds the task's objects (blocks, bins, wall, pads) to the robot's scene
- observation spec (named inputs, how each is computed, optional perception noise), action names
- `reset`, `reward`/`outcome`, `max_steps`, seeds (defaults as today, overridable)
- `expert`: the scripted expert (for training only)
- `variables` and `metrics` (today's adapter VARIABLES and METRICS, unchanged in meaning)
- `default_model`: the shipped network
- optional `hardware`: what is needed to run it on hardware (block zone, bin zones, success check). Sort only in v1.

`ArmEnv(task, robot)` is the single gymnasium environment class; the three tasks become three specs. The core's
existing adapter interface (`NAME`, `make_env`, `load_policy`, `ACTIONS`, `VARIABLES`, ...) is produced from the
TaskSpec, so `core/` needs no change beyond imports. Adapter *files* (path to a .py) keep working too, for agents
that write a quick adapter for a policy outside the registry. Tasks register under `armedit.tasks`.

*Where new tasks live (builder's call).* The registry merges three sources: built-in tasks, entry points of
installed packages, and the workspace's `tasks/` folder (one TaskSpec or adapter file per task, scanned at
start-up). Run records name tasks by registry name, never by file path. The workspace `tasks/` folder is the only
place the agent may create a task (through the MCP write-task tool); shipped tasks stay read-only.

`armedit new-task <name>` writes a TaskSpec skeleton into the workspace's `tasks/`; `armedit train <task>` runs behavior cloning with the
task's expert and writes the network into the workspace (shipped networks stay read-only in the package).

### Workspace

`armedit init [dir]` creates:
```
armedit.toml        robot, real-arm port, camera index, block zone, paths
runs/<task>/        the skill's records (cards, rulebook, plans, edits, cache) as today
saved/              dashboard-saved edits        agent_runs/   dashboard-launched agent runs
traces/             session records              calibration/  joint maps per arm id
models/             networks trained here        logs/         real-arm logs
```
and copies the example runs into `runs/` so the dashboard has content on day one. Commands find the workspace
from `--workspace`, then `ARMEDIT_WORKSPACE`, then the nearest `armedit.toml` above the current directory. Run
records store paths relative to the workspace (task names, not file paths), so a workspace can be moved.
COM4, the camera index, the taped block zone and the paper-mat offsets move from code to `armedit.toml`.

### Operations layer, CLI and MCP

Today `ae.py` (800 lines) mixes argument parsing, logic and printing. It is split: `ops/` holds one function
per command returning a result object (with the same pass/fail fields that today go to `log.jsonl` and the
checkpoint files); `cli/` formats results for people; `mcp/` exposes each op as a tool with a JSON schema
generated from its signature, returning the result as structured content. The command set and the workflow's
checkpoint rules (a step refuses to run before its prerequisite passes unless `force_reason` is given) are kept.

Some operations take minutes (localize ~40 s, edit-check several minutes). The MCP server must handle that
without client timeouts and report progress; whether by progress notifications on a long call or by
start/poll job tools is the builder's choice, but it must work with Claude Code's default MCP timeout settings
or set them in the installed config.

*Agent file writes go through MCP (builder's call).* Today the agent writes `group.yaml`, `plan.yaml`,
`notes.md` and adapter files with Claude Code's Edit tool, which the MCP server cannot see. In the rebuild these
become MCP tools (write group, write request, write plan, write note, write task), and the skill and the
dashboard's agent permissions deny Edit/Write on the workspace's `runs/` and `tasks/`. Every record the agent
produces then passes through the MCP server and is captured in the trace even when the transcript is missing.

`armedit skill install [--project|--user]` copies the skill into `.claude/skills/arm-edit-agent/` (project) or
the user's skills folder and registers the MCP server (`armedit mcp`) in the matching Claude Code config. The
SKILL.md and references are rewritten to call the MCP tools by name instead of `python .../ae.py`; the CLI stays
for people and for the dashboard's Verify.

### Traces (for training and tuning)

One **session** = one agent working on one request. Stored as `traces/<session_id>/`:
- `session.json`: schema version, session id, start/end, request text, task, robot, armedit version, skill
  version, model id(s), outcome (edit saved / failed / stopped), usage totals (tokens, cost), links to the run
  records it produced.
- `events.jsonl`: every event in order with an id, parent id and timestamp: user message, assistant message
  (full content as recorded), tool call (name, exact input), tool result (exact output, error flag, duration),
  approval asked and answered, and `record_written` (path in the workspace and content hash of each card, plan,
  check and edit file).
- `records/`: a copy of each run record the session wrote, as it was at the time, so the trace stays complete
  when the run folder later changes.

Two sources feed it, joined by the Claude session id:
1. **The MCP server** records every tool call it serves (exact arguments, results, duration, files written). This
   is always available, however the skill was started.
2. **The model's side** (assistant turns, non-armedit tool calls, usage): imported from Claude Code's own
   session transcript. The skill install adds a Claude Code hook that, at session end, imports the transcript
   into the trace; dashboard-launched runs import their `stream-json` files the same way. A session with no
   transcript is marked `partial`, never silently incomplete.

*Scope, boundary and join (builder's calls).* Only Claude sessions that called at least one armedit MCP tool are
imported; other Claude Code work on the machine is never read into traces. A trace is keyed by the Claude
session id; resumes of the same session (including the dashboard's approval segments) append to the same trace,
and each new request inside it starts a new `request` segment. The session id is passed explicitly, never
guessed from time windows: a SessionStart hook installed with the skill writes it where the MCP server reads it
(or the server takes it from its launch environment for dashboard runs); the builder picks the mechanism.
Export redacts absolute paths and the user's home directory.

`armedit traces export --format <...>` writes training data: one record per session as a message list
(user / assistant / tool_use / tool_result), with the request, outcome and check results as labels. The schema is
versioned and documented in the package; the reviewer view (next step) will read the same files.

### Dashboard

Unchanged in what it shows. It reads the workspace instead of the repo root, gets the task list from the
registry, the Real tab uses the robot profile and the workspace calibration, the agent launcher starts Claude
with the MCP server configured, and launched runs are written as traces. `paths.py`'s `sys.path` insert goes away.

### Real arm

`physical/` becomes `armedit.hardware`: a driver interface (LeRobot driver for the SO-100, FakeArm sim driver for
tests), calibration (`armedit hardware calibrate`, today's map_joints/touch_fit), the input rebuilder (today's
`env.py`, now reading constants from the RobotProfile and the TaskSpec's `hardware` section instead of copying the
sim's), and `armedit hardware run --policy <name or path>`. The fixed `POLICIES` dict becomes a lookup over the
shipped networks and the workspace's saved edits. A run refuses to start without a calibration for the arm id.

### What moves to SDP/

`studies/`, `PLAN.md`, `instructions.md`, `sim.py`, `MUJOCO_LOG.TXT`, `requirements.txt`, `videos/`,
`.superpowers/`, `mujoco_menagerie/` (after vendoring the SO-100 folder), the full current `runs/` (the curated
examples are copied into the package first), old caches, `docs/` history (specs, plans, progress notes; a new
`docs/` holds user documentation), and the arm's own calibration and logs (copied into a local workspace for
continued use). `.venv-py314/` is deleted only with the user's OK.

### Testing and release

- Golden-file equivalence tests (above), the existing skill (~50), dashboard (~100) and physical tests moved and
  passing, plus tests for the registry, workspace, ops/CLI/MCP parity (same op through CLI and MCP gives the same
  result) and trace capture (a scripted fake session yields a complete trace; the dashboard already has a fake
  Claude for tests).
- A fresh-install test: build the wheel, install it into a clean environment, `armedit init`, run a short
  episode of each task, start the dashboard and the MCP server, list tools.
- CI on Windows and Linux; tests need no hardware and no Claude API key.
- AGPL-3.0 license (the user's choice, 2026-12-28; the vendored SO-100 model stays Apache-2.0), README quickstart, a
  "write your own task" and "add a robot" guide.
- Run records gain `schema_version` and `armedit_version`; edit cards keep the policy hash so a saved edit loads
  after an upgrade.

## Left to the builder

Internal module boundaries inside `ops/`; the CLI library; how the MCP server handles long operations (within
the constraint above); exact dependency lower bounds; how golden files are stored; the trace export formats
beyond the message-list one; the order of work, as long as the golden files are recorded before any code moves.
