# armedit.hardware Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The real SO-100 (calibrate, check, run) inside the package, running the active version.

**Architecture:** `src/armedit/hardware/` ported from `SDP/legacy/physical/`: joint map, kinematics, guided calibration,
arms (LeRobot, simulated), the sorting input rebuilder, one runner, and a CLI group. Robot numbers move to the profile.

**Tech Stack:** Python, MuJoCo, SciPy, LeRobot (pinned, `hardware` extra only), pytest, uv.

**Spec:** `docs/superpowers/specs/2026-12-28-armedit-hardware-design.md`

## Global Constraints
- uv only; `uv run python -m pytest`. Branch `feat/hardware`; never push.
- Importing `armedit.hardware` and every `--fake` command work without LeRobot, pyserial or OpenCV.
- Simulation results and `tests/golden/` unchanged. The archive `SDP/` is read, never written.
- Constants keep the values proven on the arm: grip floor 0.010 m, jaw squeeze 0.10 rad, 15 deg / 15 % per command,
  15 settle steps, shoulder axis y -0.0452, base front y -0.071.

## Review Focus
1. LeRobot recalibrated after the map was made -> powered commands refuse; `--fake` still works. (Task 1, 4)
2. Policy outputs NaN, or has other inputs/outputs than the task -> refused, nothing sent. (Task 3, 4)
3. Arm resting on the table at the start -> the move home works; a path into the table is refused. (Task 3)
4. USB drops or an error mid-run -> error reported, log written, torque not cut. (Task 3)
5. A calibration session missing steps, or with contradictory readings -> names what is missing / flags it, saves
   nothing. (Task 2)

### Task 1: joint map, kinematics, profile
**Files:** `robots/base.py`, `robots/so100/profile.py`, `hardware/{__init__,joint_map,kinematics}.py`;
test `tests/test_hardware_calibrate.py`.
**Produces:** `HardwareError`; `JointMap(sign, offset, jaw_k, jaw_b, jaw_on_block, notes, robot, lerobot_calibration)`
with `to_sim(reading)`, `to_robot(q)`, `save(path)`, `load(path)`; `fingerprint(path) -> str`;
`check_current(jmap, path)`; `Kin(profile)` with `fk(q)`, `tip(q)`, `mat_to_sim`, `sim_to_mat`, `sheet`.
- [ ] Tests: round trip; mat coordinates match the sort bins; old map files load; changed calibration refused.
- [ ] Implement, run, commit.

### Task 2: calibration
**Files:** `hardware/{calibrate,dots}.py`; same test file; fixture `tests/fixtures/so100_guided_calibration.json`.
**Produces:** `Session(path)` with `add(kinds, reading)`, `undo()`, `missing()`; `fit(session, kin) -> (JointMap, report)`
where report has `ok`, `problems`, `table_mm`; `dots.build_map(...)`.
- [ ] Tests: the recorded session gives the recorded joint map (offsets within 0.1 deg); missing kinds listed;
  a table reading 3 cm off is flagged; dots fit recovers a known map; misplaced dot flagged.
- [ ] Implement, run, commit.

### Task 3: arms, sorting environment, runner
**Files:** `hardware/{arm,lerobot_arm,env,runner,camera}.py`, `tasks/so100/sort.py`; test `tests/test_hardware.py`.
**Produces:** `FakeArm`, `RealArm`; `SortHardwareEnv`; `Runner(arm, env, on_step=None)` with `stop()`, `home()`,
`open_gripper()`, `episode(policy, ...)`, `replay(policy)`, each returning a dict with `outcome`.
- [ ] Tests: original sorts both colours, swap_bins swaps them, inputs equal the simulation's until the grasp;
  no grasp on nothing; table limit; NaN; path refusal; stop holds; an arm that fails mid-run.
- [ ] Implement, run, commit.

### Task 4: CLI, policy choice, workspace
**Files:** `hardware/cli.py`, `cli/main.py`, `workspace.py` template; test `tests/test_hardware_cli.py`.
**Produces:** `armedit hardware {run,home,open,relax,snap,check,grip-test,calibrate}`;
`choose_policy(ws, task, name) -> (policy, info)` with `active | original | <group>/<edit> | <file.pt>`.
- [ ] Tests: `run --fake` uses the active version and follows disable; saved edit by name; wrong-shape policy, stack
  task, `--slow 0.5`, missing port, missing or stale map refused; log content; calibrate record/fit/save round trip.
- [ ] Implement, run, commit.

### Task 5: docs, skill, the user's workspace
**Files:** `docs/hardware.md`, `README.md`, `skill/arm-edit-agent/references/hardware.md`, `SKILL.md`, `docs/tasks.md`.
- [ ] Docs name only commands that exist (test). Copy the user's joint map into the git-ignored `workspace/`.
- [ ] Full suite, final review, fixes, commit.
