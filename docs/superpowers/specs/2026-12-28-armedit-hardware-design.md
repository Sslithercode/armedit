# armedit.hardware (the real SO-100) design

Approved by the user 2026-12-28, with one correction: the arm was calibrated by Claude looking through a camera and
guiding the poses, not by touching dots. Extends "Real arm" in `2026-12-10-armedit-library-design.md`; comes before
the MCP server.

**Why.** An edit only matters if the real arm does it. The code that ran it (`SDP/legacy/physical/`) works but lives
outside the package, reads fixed files, and does not know about versions.

## Goals
- `armedit hardware ...` calibrates an SO-100, checks the calibration, and runs a sorting network on it.
- `run` uses the run's active version by default, so enable / disable / revert decide what the arm does.
- Camera-guided calibration, driven by an agent, is the main path; each step is one non-interactive command with JSON
  output. The dots-on-paper routine stays as the way to calibrate without a camera or an agent.
- One run loop with a stop flag and a per-step callback, for the CLI now and the dashboard and MCP server later.

## Non-goals
Stack and transport on the real arm, a second robot, camera-based block detection, the dashboard, MCP tools.

## Anti-goals
- A powered run without a joint map, or with one made under another LeRobot calibration.
- Any command to the servos that skips the safety gate. Any change to simulation results.
- Core commands needing LeRobot, or tests needing hardware.

## Approaches
A. Copy `physical/` in unchanged: quick, keeps two run loops and hard-coded files. B. **Port it onto the package**
(robot profile, task record, workspace, versions) with one runner: chosen. C. Rebuild on LeRobot's own record/replay:
loses the input rebuilder and the grip limit that made the real runs work.

## Design
- `RobotProfile.hardware` (a `HardwareProfile`) holds the arm's measured geometry; `TaskSpec.hardware["env"]` names the
  class that rebuilds the task's inputs. A task without it is refused.
- **Joint map** `calibration/<robot_id>.json`: today's fields plus `robot` and `lerobot_calibration` (sha256 of the
  LeRobot calibration's values). Missing or different: powered commands refuse and say what to do.
- **Guided calibration.** `calibrate record KIND...` reads the servos (never touches torque) and appends the reading to
  `calibration/<robot_id>.session.json`; `calibrate fit` turns the session into a draft map and reports errors;
  `calibrate fit --save` installs it; `snap` puts the camera picture next to the model drawn at the same reading.
  Kinds: `l_pose`, `straight_out`, `turned_left`, `wrist_down` (directions and first offsets), `ahead` (base facing
  straight ahead), `roll_top`, `roll_left` / `roll_right`, `jaw_closed`, `jaw_open`, `jaw_block`, `table` (tip on the
  table). One reading may have several kinds. Acceptance: the 2026-12-07 readings give the joint map the arm used.
- **Safety gate** for every joint target, including the move home and replay: finite, inside the joint limits, grip not
  commanded below 1 cm (or below where it already is), jaw at most 2.9 % (0.10 rad on this arm) past where it is. LeRobot's per-command
  cap stays. A joint-space move whose path dips below the limit is refused before it starts. `--slow` below 1 refused.
- **Stopping.** Ctrl+C or the stop flag: the arm holds, torque stays on; `relax` turns it off. An error does the same.
  A log is written for every run, whatever ended it.
- Logs: `logs/hardware/<time>.npz` with the policy, version and outcome. Settings come from `[hardware]` in
  `armedit.toml`; command options override them.

## Left to the builder
Module split, output wording, test layout. The powered check on the real arm waits until the user has the arm.
