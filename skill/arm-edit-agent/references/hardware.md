# The real arm

`armedit hardware <command>` calibrates a real SO-100 and runs sorting networks on it. Results are JSON on stdout.
Settings (`port`, `robot_id`, `camera_index`, block spot) come from `[hardware]` in the workspace's `armedit.toml`.
User guide with every option: `docs/hardware.md`.

## Rules

- **The user must be at the arm.** Before any command that moves it (`home`, `open`, `run`, `grip-test`) say what it
  will do and get a yes in this conversation; only then pass `--yes`. One yes covers one motion.
  Have them support an arm that is holding itself up: connecting cuts the torque for a moment.
- Before `armedit hardware relax`, have the user support the arm: it drops.
- `calibrate record`, `check`, `snap` and `cameras` never move the arm.
- An edit goes to the arm only after its `edit-check` passed. `--fake` tests the code, not the edit.
- If a run is refused, fix the reason. Don't work around the joint map or the limits.

## Calibrate with a camera

You see through the camera; the user moves the arm. Go one step at a time and adapt to what you see. Use plain words:
"left" is the robot's left (theirs, standing behind it). If they are confused, describe the shape again or show it.

1. Is it needed? `armedit hardware check` says why a map is refused. An older map file made under the same LeRobot
   calibration: `armedit hardware calibrate import <file>`. To start over: `armedit hardware calibrate reset`.
2. `armedit hardware cameras`, look at each picture, set `camera_index`. The whole arm should be in view from the
   side, 50-80 cm away, its base flat on the table.
3. `armedit hardware relax`, with the user supporting the arm.
4. For each step: ask for the pose, wait for "now", run `armedit hardware snap --pose <step>` and **look at the
   image** (camera next to the pose to make; for `table` and `jaw_block` the camera alone). Wrong pose: say what to change and look again. Right: while they still
   hold it, `armedit hardware calibrate record <step> ...`. "The arm moved" means hold still and repeat. A bad one:
   `armedit hardware calibrate undo`.

| Ask for | Record |
| --- | --- |
| L pose: upper arm straight up, forearm and gripper level in one line, facing straight ahead, moving jaw exactly on top, gripper squeezed shut | `l_pose ahead roll_top jaw_closed` |
| Whole arm stretched forward, about level | `straight_out` |
| Base turned about 45 degrees to the robot's left, wrist bent about 45 degrees down (precision doesn't matter) | `turned_left wrist_down` |
| The L pose again, wrist twisted a quarter turn the way it goes, gripper wide open. Ask which side the moving jaw is on, seen from behind the arm | `l_pose roll_left jaw_open` or `l_pose roll_right jaw_open` |
| Gripper closed on the 2.5 cm block | `jaw_block` |
| Fixed jaw's tip on the table, gripper shut, four shapes: close in with fingers straight down; far out and slanting; middle distance with the wrist bent sharply; middle distance with the wrist straight | `table`, each time |
| Arm pointing straight ahead, checked with a ruler square to the base's front face | `ahead` |

   Only add `ahead` to an L pose that really faces straight ahead: base rotation has no other source, and 3 degrees
   is 1 cm at the block.
5. Once every step has a reading, `record` also reports the fit. `armedit hardware calibrate fit` lists `problems`
   and `table_mm`, the tip's height error at each touch (6 mm was good enough to sort). Redo what it names.
6. `armedit hardware calibrate fit --save`, then `armedit hardware check` with the tip on a measured spot.

By hand and eye an L pose is good to about 5 degrees (12 at the wrist); the table touches correct that. Don't ask for
more L poses to chase it.

## Run

`armedit hardware home`, then `armedit hardware run --replay`, `--air`, and with a block `--block L F --color orange`,
each with its own yes. It runs the active version; `--policy original` is the comparison. Tell the user where to put
the block. The reported outcome is an estimate: take a picture afterwards or ask where the block is.

`--pause-before-release` holds the block at the release point. `armedit hardware open` lets it go.
A grasp that slips: `armedit hardware grip-test`.
