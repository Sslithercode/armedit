# armedit Foundation (plan 1 of 4) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the research folder into an installable `armedit` package (src layout, extras, registry, SO-100 robot
profile, standard tasks, workspace, `armedit` CLI over an operations layer) that reproduces today's results exactly.

**Architecture:** Golden files are recorded from the old code first. Research material is archived to `SDP/` and the
folder becomes a git repo. The existing library modules move into `src/armedit/` keeping their import names
(`armedit.workflow`, `armedit.edit`, ...), so the old dashboard and physical layer keep working through this plan;
new subpackages (`robots`, `envs`, `tasks`, `ops`, `cli`, `workspace`, `registry`, `train`) are added beside them.
Old entry points (`arm/`, `tasks/*.py`, `ae.py`) become thin shims over the package; plan 3 removes them.

**Tech Stack:** Python 3.12 (dev), uv, hatchling, numpy, torch, scipy, scikit-learn, pyyaml, mujoco, gymnasium,
pytest.

**Spec:** `docs/superpowers/specs/2026-12-10-armedit-library-design.md`

**Later plans:** 2. MCP server, skill install, traces. 3. Dashboard and `armedit.hardware` (removes the shims, the old
`dashboard/paths.py` sys.path insert and `physical/`). 4. CI, fresh-install test, license, docs.

## Global Constraints

- Package manager: uv (`uv add`, `uv sync`, `uv run`); never pip.
- Golden files are recorded (Task 1) before any code moves. Equivalence is a hard gate on Windows under `uv.lock`:
  observations/actions to 1e-6, outcomes, pass/fail and integer counts exactly.
- No `sys.path` inserts and no paths relative to the source tree in new code; package data through
  `importlib.resources`.
- User data never written inside the installed package.
- Core dependencies only: numpy, torch, scipy, scikit-learn, pyyaml, mujoco, gymnasium. `dashboard`, `hardware`,
  `mcp`, `all`, `dev` extras. mujoco and torch with `~=` bounds; others lower bounds only.
- `requires-python = ">=3.10"`; the `hardware` extra keeps LeRobot at git rev `6a0137d2ef9c015466a0330c4df25464b7576a36`.
- Registry names are `<robot>/<task>` (`so100/sort`, `so100/stack`, `so100/transport`); run folders
  `runs/<robot>/<task>/`.
- The vendored SO-100 model keeps its Apache-2.0 LICENSE and README.
- Existing behaviour that must survive: the workflow's checkpoint refusal (`--force-reason`), `log.jsonl` per run,
  `results/<command>.json`, stacked edits through `base/current.pt` / `ARMEDIT_BASE`.
- Commit at the end of each task (the user asked for this rebuild; still never push).
- Do not delete `.venv-py314/` (needs the user's OK) and do not touch `SDP/` contents other than adding archives.

## Review Focus

1. A workspace path containing spaces (`C:\Users\...\My Robots\ws`): every command and the rollout worker pool work. Test in Task 8.
2. Running a command outside any workspace: a clear error naming `armedit init` and `--workspace`, not a traceback or a `runs/` folder created in the current directory. Test in Task 8.
3. A run folder whose cache was written by the old code: never reused (cache key changes), no crash. Test in Task 7.
4. An unknown task name or a typo (`so100/sorting`): error lists the registered names. Test in Task 7.
5. Two workspace tasks with the same name as a built-in: the built-in wins and a warning names the shadowed file. Test in Task 7.

---

### Task 1: Record golden files from the old code

**Files:**
- Create: `tools/golden/record_golden.py`
- Create: `tests/golden/` (output: `episodes_<task>.npz`, `edits.json`, `setup_<task>.json`, `edit_check_lower_release.json`, `MANIFEST.json`)

**Interfaces:**
- Produces: golden files read by `tests/test_equivalence.py` (Tasks 5, 6, 9). `episodes_<task>.npz` holds, per seed in
  0..4 for `so100_sort|so100_stack|so100_transport`: `obs_<seed>` (T,23 float32), `act_<seed>` (T,6 float32),
  `outcome_<seed>` (str), `return_<seed>` (float), and `metrics_<seed>` as a JSON string. `edits.json`: for each saved
  edit (`sort/bin_swap/swap_bins`, `sort/placement/top_left`, `sort/release_height/lower_release`, and the stack
  1 cm edit found under `runs/so100_stack/groups/*/edits/*`), the same per-seed record for seeds 100..104 with the
  edit's `policy_edited.pt`. `MANIFEST.json`: mujoco/torch/numpy versions, platform, git-less source hashes.

- [ ] **Step 1: Write `record_golden.py`** using the old code exactly as it is today: `sys.path` insert of
  `.claude/skills/arm-edit-agent/scripts`, `armedit.task.Task("tasks/so100_<task>.py")`, and
  `armedit.rollouts.run_episode(task, policy, seed, record=True)`. For actions, record `policy.act(obs)` per step
  (re-run the loop; `run_episode` returns states only). For edits load `armedit.policy.load_torch(<edit>/policy_edited.pt)`.
- [ ] **Step 2: Record setup and edit-check outputs on copies.** Copy `runs/so100_sort` to a temp dir and run
  `python .claude/skills/arm-edit-agent/scripts/ae.py edit-check --task tasks/so100_sort.py --run <tmp> --group release_height --name lower_release`;
  save the printed JSON as `edit_check_lower_release.json`. For each task run `ae.py setup --task ... --run <fresh tmp> --no-bank`
  and save `setup.json` as `setup_<task>.json`.
- [ ] **Step 3: Run it.** `uv run python tools/golden/record_golden.py`. Expected: files above exist; the script
  prints per task 5 outcomes matching today's success rates' character (sort mostly `success`).
- [ ] **Step 4: Run it a second time into a temp dir and diff** (determinism check). Expected: identical files.
  If any value differs between two runs, record which in `MANIFEST.json` as `nondeterministic` and use tolerance
  for it only.
- [ ] **Step 5:** No commit yet (repo created in Task 2); files are committed there.

### Task 2: Archive research material, create the repo

**Files:**
- Create: `.gitignore`, `SDP/archive/` (moved content)
- Move to `SDP/archive/`: `studies/`, `PLAN.md`, `instructions.md`, `sim.py`, `MUJOCO_LOG.TXT`, `requirements.txt`,
  `videos/`, `.superpowers/`, `docs/project-progress-and-decisions.md`, `docs/TODO.md`, `docs/specs/`,
  `docs/physical/`, `docs/superpowers/plans/` older than 2026-12-10, `.claude/skills/arm-edit-agent/evals/` (copied
  back into the package in plan 2).
- Copy (not move) to `SDP/archive/runs_2026-12-10/`: `runs/` (the old dashboard still reads `runs/`; it stays,
  git-ignored, until plan 3).

- [ ] **Step 1: Move/copy as listed.** Keep `mujoco_menagerie/` in place for now (vendored in Task 4, moved in Task 4 Step 5).
- [ ] **Step 2: Write `.gitignore`:** `.venv*/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, `SDP/`, `runs/`,
  `mujoco_menagerie/`, `dashboard/saved/`, `dashboard/agent_runs/`, `physical/logs/`, `*.sqlite`, `/workspace*/`,
  `.claude/settings.local.json`, `dist/`, `build/`.
- [ ] **Step 3: `git init`, then `git status --short | wc -l`** and check no file over 5 MB is staged
  (`git ls-files -s` after add; `find . -size +5M -not -path './.venv*' -not -path './SDP/*' -not -path './runs/*' -not -path './mujoco_menagerie/*'`
  prints nothing except `models/*.pt` if larger).
- [ ] **Step 4: Run the old test suites** to confirm nothing referenced moved files:
  `uv run pytest .claude/skills/arm-edit-agent/scripts/tests dashboard/tests physical/tests -q`. Expected: same pass
  count as before the move (record the count before Step 1).
- [ ] **Step 5: Commit** `chore: archive research material to SDP/, start repo` (includes `tests/golden/`, `tools/`).

### Task 3: Package skeleton with the core modules

**Files:**
- Create: `src/armedit/__init__.py` (`__version__ = "0.1.0"`), `src/armedit/py.typed`
- Move: `.claude/skills/arm-edit-agent/scripts/armedit/*.py` and `thresholds.yaml` → `src/armedit/` (same module names)
- Move: `.claude/skills/arm-edit-agent/scripts/tests/test_tools.py` → `tests/test_core.py`
- Modify: `pyproject.toml` (rewrite), `uv.lock` (regenerated)
- Modify: `.claude/skills/arm-edit-agent/scripts/ae.py` (keep; its `sys.path` insert now finds no `armedit/` beside it and falls through to the installed package)

**Interfaces:**
- Produces: `import armedit.<module>` for policy, task, rollouts, bank, analysis, interventions, edit, checks,
  sideeffects, behavior, structure, conditions, rulebook, workflow; `armedit.checks.thresholds()` reads the packaged
  `thresholds.yaml` through `importlib.resources` when the run has none.

- [ ] **Step 1: Rewrite `pyproject.toml`:** `[build-system]` hatchling; `[project] name="armedit"`, `dynamic` version
  from `src/armedit/__init__.py`, `requires-python=">=3.10"`, core deps (Global Constraints), extras:
  `dashboard = ["fastapi>=0.110", "uvicorn>=0.29", "python-multipart>=0.0.9", "httpx>=0.27"]`,
  `hardware = ["lerobot", "pyserial>=3.5", "opencv-python-headless>=4.9"]`, `mcp = ["mcp>=1.0"]`,
  `dev = ["pytest>=8", "pytest-timeout"]`, `all = ["armedit[dashboard,hardware,mcp]"]`;
  `[project.scripts] armedit = "armedit.cli.main:main"`; `[tool.uv.sources] lerobot = {git=..., rev=...}`;
  `[tool.uv] dev-dependencies` none (use the `dev` extra); hatch wheel `packages = ["src/armedit"]` with package data
  `*.yaml`, `*.xml`, `*.stl`, `*.pt`, `*.json`, `*.md`. Drop box2d, mediapipe, pygame, httpx2, opencv-contrib,
  stable-baselines3 and the other unused pins. Keep `[tool.uv.extra-build-dependencies]` only if still needed (it isn't
  once box2d is gone).
- [ ] **Step 2: `uv sync --extra all --extra dev`.** Expected: resolves; `uv run python -c "import armedit, armedit.workflow; print(armedit.__version__)"` prints `0.1.0`.
- [ ] **Step 3: Move the modules and the test** (git mv). Fix `test_core.py` imports (drop its `sys.path` lines).
- [ ] **Step 4: Run** `uv run pytest tests/test_core.py -q`. Expected: 49 passed (same as before).
- [ ] **Step 5: Run the old suites again** (`dashboard/tests physical/tests`). Expected: same counts as Task 2 Step 4.
- [ ] **Step 6: Commit** `refactor: installable armedit package with the core modules`.

### Task 4: SO-100 robot profile and vendored model

**Files:**
- Create: `src/armedit/robots/__init__.py`, `src/armedit/robots/base.py`, `src/armedit/robots/so100/__init__.py`,
  `src/armedit/robots/so100/profile.py`, `src/armedit/robots/so100/assets/` (copy of `mujoco_menagerie/trs_so_arm100/`: `scene.xml`, `so_arm100.xml`, `assets/`, `LICENSE`, `README.md`)
- Test: `tests/test_robots.py`

**Interfaces:**
- Produces:
  ```python
  @dataclass(frozen=True)
  class Site: body: str; name: str; pos: tuple[float, float, float]; size: tuple[float, float, float]; rgba: tuple[float, float, float, float]
  @dataclass(frozen=True)
  class RobotProfile:
      name: str                       # "so100"
      scene_xml: Path                 # resolved package resource
      sim_joints: tuple[str, ...]     # ("Rotation","Pitch","Elbow","Wrist_Pitch","Wrist_Roll","Jaw")
      motor_names: tuple[str, ...]    # ("shoulder_pan","shoulder_lift","elbow_flex","wrist_flex","wrist_roll","gripper")
      home: tuple[float, ...]         # (0.0, -1.6, 1.6, 1.2, 0.0, 0.8)
      action_scale: tuple[float, ...] # (0.04, 0.04, 0.04, 0.04, 0.04, 0.12)
      frame_skip: int                 # 10
      jaw: dict[str, float]           # {"open": 0.9, "closed": -0.1, "grasp": 0.15, "release": 0.6}
      grasp_radius: float             # 0.02
      grasp_body: str                 # "Fixed_Jaw"
      sites: tuple[Site, ...]         # grip (-0.0080,-0.0914,0) size (0.004,0,0) rgba (0,1,0,.5); finger_tip (-0.0080,-0.12,0) size (0.003,0,0) rgba (0,0,1,.5)
      hardware_driver: str            # "lerobot:so100_follower"
      default_robot_id: str           # "my_follower"
      def spec(self) -> mujoco.MjSpec  # MjSpec.from_file(scene_xml) with the sites added, in this order
  PROFILE: RobotProfile               # in armedit.robots.so100
  ```

- [ ] **Step 1: Write failing tests:** `test_so100_profile_values` (asserts the values above),
  `test_spec_compiles_with_sites` (`PROFILE.spec().compile()` has sites `grip`, `finger_tip` on body `Fixed_Jaw`,
  `nu == 6`), `test_assets_are_package_data` (`scene_xml` exists and is under the installed `armedit` package),
  `test_license_vendored`.
- [ ] **Step 2: Run** `uv run pytest tests/test_robots.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `base.py` and `so100/profile.py`; copy the assets.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Move `mujoco_menagerie/` to `SDP/archive/`** and point the old `arm/so100_sort.py` `SCENE` at
  `armedit.robots.so100.PROFILE.scene_xml` (one-line change; old code keeps working).
  Run old suites: same counts.
- [ ] **Step 6: Commit** `feat: SO-100 robot profile with vendored model`.

### Task 5: ArmEnv, TaskSpec, and the sorting task

**Files:**
- Create: `src/armedit/envs/__init__.py`, `src/armedit/envs/base.py`, `src/armedit/envs/ik.py`,
  `src/armedit/tasks/__init__.py`, `src/armedit/tasks/base.py`, `src/armedit/tasks/so100/__init__.py`,
  `src/armedit/tasks/so100/sort.py`, `src/armedit/tasks/so100/parts.py` (shared scene pieces, observation helpers,
  metric helpers used by more than one task), `src/armedit/tasks/so100/models/so100_sort_bc.pt` + `.json`
- Test: `tests/test_equivalence.py`, `tests/test_taskspec.py`

**Interfaces:**
- Consumes: `RobotProfile`, `armedit.policy.load_torch`.
- Produces:
  ```python
  class ArmEnv(gym.Env):            # envs/base.py
      def __init__(self, robot: RobotProfile, render_mode: str | None = None)
      # subclasses implement:
      def add_objects(self, spec: mujoco.MjSpec) -> None
      def reset_task(self, rng: np.random.Generator) -> None
      def observe(self) -> np.ndarray
      def task_step(self) -> tuple[float, bool, dict]   # reward, terminated, info
      max_steps: int
      # provided: grip(), holding(), grasp assist (weld on close within grasp_radius, release past jaw["release"]),
      # control loop (ctrl += action_scale * a, clipped to joint ranges, frame_skip substeps), render()
  class Expert(Protocol):
      def act(self, obs: np.ndarray) -> np.ndarray
  @dataclass(frozen=True)
  class TaskSpec:                   # tasks/base.py
      robot: str; name: str; description: str
      make_env: Callable[[], gym.Env]
      make_expert: Callable[[], Expert] | None
      inputs: tuple[str, ...]; actions: tuple[str, ...]
      variables: dict[str, tuple[Callable, str]]
      metrics: dict[str, Callable]
      outcome: Callable | None
      success_return: float | None
      seeds: dict[str, range]
      default_model: str            # resource name under armedit/tasks/<robot>/models/
      hardware: dict | None = None  # sort: block zone, bin zones (plan 3 uses it)
      @property
      def key(self) -> str          # f"{robot}/{name}"
      def load_default_policy(self) -> MLPPolicy
  SORT: TaskSpec                    # armedit.tasks.so100.sort
  ```
  `SortEnv(ArmEnv)` reproduces `arm/so100_sort.py::So100SortEnv`; `SortExpert` reproduces `ScriptedExpert`.
  Variables, metrics, outcome, inputs, actions and description move verbatim from `tasks/so100_sort.py`.

- [ ] **Step 1: Write failing tests.** `test_equivalence.py::test_sort_episodes_match_golden` (for seeds 0..4 run
  `SORT.make_env()` with `SORT.load_default_policy()`; obs and actions match `episodes_so100_sort.npz` to 1e-6,
  outcome and return exactly, metrics to 1e-6), `test_sort_expert_matches_old` (for seed 0, 300 steps, new expert
  actions equal old `ScriptedExpert` actions to 1e-9, old imported from `arm/so100_sort.py` while it exists),
  `test_taskspec.py::test_sort_key_and_fields` (`SORT.key == "so100/sort"`, 23 inputs, 6 actions, `success_return == 0.5`).
- [ ] **Step 2: Run.** Expected: FAIL (import errors).
- [ ] **Step 3: Implement** `ArmEnv` and `SortEnv`. Keep the MjSpec build order identical to `build_model()` in
  `arm/so100_sort.py` (robot sites, block body, bins in `BIN` order, weld equality) and the RNG call order in `reset`;
  both decide bit-equality. Move the shared IK into `envs/ik.py` unchanged.
- [ ] **Step 4: Run tests.** Expected: PASS. If an obs differs, compare `model.nbody`/body order with the old
  compiled model before touching anything else.
- [ ] **Step 5: Make `arm/so100_sort.py` a shim** re-exporting `So100SortEnv = SortEnv`-compatible names
  (`ACTIONS`, `BIN`, `BIN_HALF`, `OBS_NAMES`, constants used by `physical/common.py` and `tasks/so100_sort.py`).
  Run old suites: same counts.
- [ ] **Step 6: Commit** `feat: ArmEnv, TaskSpec and the so100/sort task`.

### Task 6: Stacking and transport tasks

**Files:**
- Create: `src/armedit/tasks/so100/stack.py`, `src/armedit/tasks/so100/transport.py`, their models (`so100_stack_bc.pt`, `so100_transport_bc.pt` + `.json`)
- Modify: `tests/test_equivalence.py`, `arm/so100_stack.py`, `arm/so100_transport.py` (shims)

**Interfaces:**
- Produces: `STACK: TaskSpec` (`so100/stack`, max_steps 350, perception noise 0.003 m), `TRANSPORT: TaskSpec`
  (`so100/transport`, max_steps 350, noise 0.003 m), both from `ArmEnv` and `parts.py`.

- [ ] **Step 1: Write failing tests** `test_stack_episodes_match_golden`, `test_transport_episodes_match_golden`
  (as in Task 5, including the noisy observations: the noise RNG must be drawn in the same order).
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement**, moving anything used by two or more tasks into `parts.py`.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Shims** for the two old env files; old suites same counts.
- [ ] **Step 6: Commit** `feat: so100/stack and so100/transport tasks`.

### Task 7: Registry, adapters from task names, cache key

**Files:**
- Create: `src/armedit/registry.py`
- Modify: `src/armedit/task.py` (accept a `TaskSpec` or a registry name as well as an adapter path), `src/armedit/rollouts.py` (`code_hash`, worker `_init`), `pyproject.toml` (entry points)
- Modify: `tasks/so100_sort.py`, `tasks/so100_stack.py`, `tasks/so100_transport.py` (become 3-line shims over the registry)
- Test: `tests/test_registry.py`

**Interfaces:**
- Produces:
  ```python
  def robots() -> dict[str, RobotProfile]                         # entry point group "armedit.robots"
  def tasks(workspace: Path | None = None) -> dict[str, TaskSpec]  # built-ins + group "armedit.tasks" + <workspace>/tasks/*.py
  def get_task(name: str, workspace: Path | None = None) -> TaskSpec  # KeyError message lists registered names
  def get_robot(name: str) -> RobotProfile
  ```
  Entry points: `[project.entry-points."armedit.robots"] so100 = "armedit.robots.so100:PROFILE"`;
  `[project.entry-points."armedit.tasks"] "so100/sort" = "armedit.tasks.so100.sort:SORT"` (and stack, transport).
  A workspace task file defines a module-level `TASK: TaskSpec` or is a classic adapter file (NAME, make_env, ...);
  classic files register as `<workspace>/<NAME>` only if NAME has no `/`, under robot `custom`.
  `armedit.task.Task(source)`: `source` is a `TaskSpec`, a registry name, or a path to an adapter file (unchanged
  behaviour); `Task.ref` is the string a worker can rebuild it from (name or absolute path).
  Cache key: `code_hash(task)` also hashes `armedit.__version__`, `mujoco.__version__`, `torch.__version__`,
  `numpy.__version__`, and for a `TaskSpec` the source of its module and of `armedit.envs`.

- [ ] **Step 1: Write failing tests:** `test_builtin_tasks_listed` (keys == {so100/sort, so100/stack, so100/transport}),
  `test_unknown_task_lists_names` (`get_task("so100/sorting")` raises `KeyError` whose message contains `so100/sort`),
  `test_workspace_task_discovered` (tmp workspace `tasks/mytask.py` with `TASK = dataclasses.replace(SORT, name="mytask")` → `so100/mytask` listed),
  `test_builtin_wins_over_workspace_duplicate` (workspace file defining `so100/sort` → built-in returned, `warnings` names the file),
  `test_task_from_name_runs_episode` (`Task("so100/sort")` + `run_episode` seed 0 equals golden),
  `test_old_cache_not_reused` (a `cache.sqlite` written with the old `code_hash` yields a miss: `Runner` recomputes, result equals golden),
  `test_cache_key_includes_versions` (monkeypatch `torch.__version__` → different `code_hash`).
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** Workers receive `Task.ref`, not `task.path`.
- [ ] **Step 4: Run** `uv run pytest tests -q`. Expected: all PASS.
- [ ] **Step 5: Shim the three `tasks/*.py` adapter files** (`from armedit.registry import get_task; globals().update(get_task("so100/sort").as_adapter_namespace())` — add `as_adapter_namespace() -> dict` to `TaskSpec` returning NAME, DESCRIPTION, make_env, load_policy, ACTIONS, INPUTS, VARIABLES, METRICS, SUCCESS_RETURN, outcome, MODEL; NAME stays `so100_sort` here for the old dashboard). Old suites: same counts.
- [ ] **Step 6: Commit** `feat: task registry, tasks by name, versioned cache key`.

### Task 8: Workspace and `armedit init`

**Files:**
- Create: `src/armedit/workspace.py`, `src/armedit/examples/` (curated example runs), `tools/build_examples.py`
- Test: `tests/test_workspace.py`

**Interfaces:**
- Produces:
  ```python
  @dataclass
  class Workspace:
      root: Path
      config: dict                    # parsed armedit.toml
      def run_dir(self, task_key: str) -> Path      # root/"runs"/robot/task, created
      def path(self, name: str) -> Path             # "saved","agent_runs","traces","calibration","models","logs","tasks"
  def init_workspace(root: Path, robot: str = "so100", examples: bool = True) -> Workspace
  def find_workspace(explicit: Path | None = None) -> Workspace   # --workspace, $ARMEDIT_WORKSPACE, nearest armedit.toml upward
  class NoWorkspaceError(RuntimeError)   # message names `armedit init` and `--workspace`
  ```
  `armedit.toml` written by init:
  ```toml
  robot = "so100"
  [hardware]
  port = ""            # e.g. "COM4" or "/dev/ttyACM0"
  robot_id = "my_follower"
  camera_index = 0
  [hardware.zones.so100_sort]
  block_center_cm = [0.0, 20.0]   # mat cm: left, forward of the shoulder axis (today's taped zone)
  ```
  The builder copies the exact current values from `physical/common.py` and `physical/run.py` defaults into the
  template.
  `tools/build_examples.py` copies from `SDP/archive/runs_2026-12-10/`: for sort the groups `bin_swap`, `placement`,
  `release_height` (cards, rulebook, status, request/plan/plan_check/edit_card, `policy_edited.pt`, notes) and for
  stack the group holding the 1 cm edit; never `cache*.sqlite`, `bank/`, `heldout/`, `_retired/`, `results/`. It
  rewrites any `--task tasks/so100_<t>.py` and absolute paths inside YAML/JSON to task keys / workspace-relative
  paths and writes to `src/armedit/examples/runs/so100/<task>/`. `init_workspace` copies them to `runs/`.

- [ ] **Step 1: Write failing tests:** `test_init_creates_layout` (folders saved, agent_runs, traces, calibration,
  models, logs, tasks, runs; `armedit.toml` parses with `robot == "so100"`), `test_init_copies_examples`
  (`runs/so100/sort/groups/release_height/edits/lower_release/edit_card.yaml` exists; no `*.sqlite` anywhere),
  `test_examples_have_no_absolute_paths` (no `:\\` or `/Users/` or `tasks/so100_` in any example text file),
  `test_find_workspace_order` (explicit > env var > upward search), `test_no_workspace_error`
  (`find_workspace()` in an empty tmp dir raises `NoWorkspaceError` containing `armedit init`),
  `test_workspace_with_spaces` (init in `tmp/"My Robots"/ws`; `run_dir("so100/sort")` exists; a 2-episode parallel
  `Runner` run there returns results).
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement**; run `uv run python tools/build_examples.py`.
- [ ] **Step 4: Run tests.** Expected: PASS. Check `du -sh src/armedit/examples` < 5 MB.
- [ ] **Step 5: Commit** `feat: workspaces, armedit.toml and example runs`.

### Task 9: Operations layer and the `armedit` CLI

**Files:**
- Create: `src/armedit/ops/__init__.py`, `src/armedit/ops/commands.py` (command table), `src/armedit/ops/context.py`,
  `src/armedit/ops/inspect.py` (setup, survey, profile, check-rule, split-jobs, groups, check-group, trace, probe,
  regimes, run, gap, rulebook, final-eval), `src/armedit/ops/edits.py` (edit-screen, edit-check, edit-undo),
  `src/armedit/ops/groups.py` (the `addg` workflow commands), `src/armedit/cli/__init__.py`, `src/armedit/cli/main.py`
- Modify: `.claude/skills/arm-edit-agent/scripts/ae.py` → shim: `from armedit.cli.main import legacy_main; legacy_main()`
- Test: `tests/test_ops.py`, `tests/test_cli.py`, `tests/test_equivalence.py`

**Interfaces:**
- Produces:
  ```python
  @dataclass(frozen=True)
  class Param: name: str; type: type; required: bool = False; default: Any = None; choices: tuple | None = None; help: str = ""; flag: bool = False
  @dataclass(frozen=True)
  class Command: name: str; fn: Callable[[dict, SimpleNamespace], dict]; help: str; params: tuple[Param, ...]; group: bool = False
  COMMANDS: dict[str, Command]        # every command of today's ae.py, same names, params, defaults, choices, help
  def run_op(name: str, task: str, workspace: Workspace, **kwargs) -> dict
      # builds the context (task by registry name or adapter path, run dir from the workspace,
      # thresholds, ARMEDIT_BASE for stacked edits), fills defaults, runs, writes results/<cmd>.json and log.jsonl
      # exactly as today's emit(), and returns the result instead of printing
  ```
  CLI: `armedit init [DIR]`, `armedit tasks` (list), `armedit <command> --task so100/sort [--workspace W] ...` for
  every entry of `COMMANDS` (argparse generated from `Param`s), `armedit train`, `armedit new-task` (Task 10).
  `legacy_main()` accepts today's `ae.py` arguments (`--task tasks/so100_sort.py --run runs/so100_sort`) so the old
  dashboard's Verify and SKILL.md keep working until plans 2 and 3.
  Group commands keep `--group` and `--force-reason`; the checkpoint refusal is unchanged.

- [ ] **Step 1: Write failing tests:** `test_command_table_matches_old_parser` (for each subcommand of the old
  `ae.py` parser, imported from the archived copy `SDP/archive/ae_py_2026-12-10.py` saved in Step 3: same option
  names, defaults, choices, required flags), `test_run_op_returns_and_logs` (`run_op("rulebook", "so100/sort", ws, show=True)`
  returns a dict, appends one line to `log.jsonl`, writes `results/rulebook.json`),
  `test_group_step_refuses_before_prerequisite` (`run_op("sensitivity", ...)` on a group whose localize has not
  passed raises/returns the same refusal as today; with `force_reason` it runs and logs to `decisions.md`),
  `test_cli_lists_tasks` (`armedit tasks` prints the three keys), `test_legacy_ae_args` (shim with
  `--task tasks/so100_sort.py` resolves `so100/sort` via the adapter shim),
  `test_equivalence.py::test_edit_check_lower_release_matches_golden` (on a workspace from `init_workspace`, `run_op("edit-check", "so100/sort", ws, group="release_height", name="lower_release")`
  equals `edit_check_lower_release.json` on every numeric field to 1e-6 and every boolean/string exactly),
  `test_setup_matches_golden` (per task, `setup` with `no_bank=True` equals `setup_<task>.json` except timing fields).
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Archive the old `ae.py`** to `SDP/archive/ae_py_2026-12-10.py`, then move its `cmd_*` functions and
  helpers (`parse_unit`, `context`, `runner`, `seeds`, `trim`, `survey_path`) into `ops/` unchanged except: `emit`
  returns the result instead of printing; `context` takes `(task, workspace, run=None)`; every `log.jsonl` line and
  `results/*.json` gains `armedit_version`, and `edit_card.yaml`, `plan.yaml` and `status.yaml` gain
  `schema_version: 1` and `armedit_version` (the golden comparisons ignore these two fields and timing fields).
- [ ] **Step 4: Implement `COMMANDS`, `run_op`, `cli/main.py`, `legacy_main`, the `ae.py` shim.**
- [ ] **Step 5: Run** `uv run pytest tests -q` and the old suites. Expected: all PASS; old suites same counts
  (the dashboard's Verify test exercises `ae.py` through the shim).
- [ ] **Step 6: Commit** `feat: operations layer and armedit CLI`.

### Task 10: Training and new tasks

**Files:**
- Create: `src/armedit/train/__init__.py`, `src/armedit/train/bc.py`, `src/armedit/tasks/template.py` (TaskSpec skeleton text)
- Modify: `src/armedit/cli/main.py`, `arm/train_bc.py` (shim calling `armedit.train.bc.main`)
- Test: `tests/test_train.py`

**Interfaces:**
- Produces:
  `def train_bc(task: TaskSpec, out: Path, episodes: int = 3000, epochs: int | None = None, seed: int = 0, workers: int | None = None) -> dict`
  (today's `arm/train_bc.py` algorithm: DART noise, same defaults; returns eval stats; writes `out` .pt + .json),
  `armedit train so100/sort [--episodes N] [--out PATH]` (default out `<workspace>/models/<robot>_<task>_bc.pt`;
  never writes into the package), `armedit new-task <name> [--robot so100]` writes `<workspace>/tasks/<name>.py`
  from the template (refuses to overwrite), which `registry.tasks(ws)` then lists as `<robot>/<name>`.

- [ ] **Step 1: Write failing tests:** `test_train_small_run` (`train_bc(SORT, tmp/"m.pt", episodes=20, epochs=2)`
  writes `m.pt` loadable by `load_torch` with layer sizes 23-256-256-6), `test_train_matches_old_on_small_run`
  (same 20-episode run with seed 0 through the old `arm/train_bc.py` functions and the new ones gives identical
  dataset arrays), `test_new_task_registers` (`armedit new-task demo` → `so100/demo` in `registry.tasks(ws)`; a second
  call fails without overwriting), `test_train_refuses_package_dir` (out inside the installed package → error).
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `uv run pytest tests -q`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: armedit train and armedit new-task`.

### Task 11: Foundation check and README

**Files:**
- Create: `README.md` (rewrite: what armedit is, install with `uv add "armedit[all] @ git+<repo>"` placeholder, `armedit init`, `armedit tasks`, one worked command, where things are, status of plans 2–4)
- Modify: `docs/` (new user docs folder: `docs/tasks.md` "write your own task" first draft from the TaskSpec)

- [ ] **Step 1: Fresh-environment smoke:** from a temp dir outside the repo,
  `uv run --isolated --with "<repo path>" armedit init ws`, then the same prefix with `armedit tasks --workspace ws`
  and `armedit rulebook --task so100/sort --workspace ws --show`.
  Expected: three tasks listed; rulebook prints; no file written outside `ws`.
- [ ] **Step 2: Wheel contents:** `uv build`; list the wheel; Expected: contains `armedit/robots/so100/assets/scene.xml`,
  the three `.pt` models, `examples/`; total < 15 MB; no `SDP`, `runs`, `studies`, `__pycache__`.
- [ ] **Step 3: Full suites:** `uv run pytest tests -q` plus the old `dashboard/tests physical/tests`. Expected: all PASS.
- [ ] **Step 4: Commit** `docs: README and task guide for the foundation`.
