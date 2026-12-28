# The real SO-100

`armedit hardware` runs the sorting networks, original or edited, on a real SO-100 follower arm. Stacking and
transport are simulation only. No camera is needed to run: you tell it where the block is.

Install the extra (Python 3.12): `uv add "armedit[hardware] @ git+https://github.com/Sslithercode/armedit"`. Calibrate the arm with LeRobot first
(`lerobot-find-port`, `lerobot-calibrate`), then fill in `[hardware]` in the workspace's `armedit.toml`:

```toml
[hardware]
port = "COM4"
robot_id = "my_follower"        # the id you gave lerobot-calibrate
camera_index = 1                # only for calibrating; `armedit hardware cameras` shows what each one sees

[hardware.zones.so100_sort]
block_center_cm = [0.0, 20.0]   # where you put the block
```

Results are JSON on stdout. Prompts and progress go to stderr.

## 1. The joint map

LeRobot and the simulation count joint angles from different zeros. The joint map converts between them, and lives in
`calibration/<robot_id>.json`. It holds for one LeRobot calibration: calibrate with LeRobot again and armedit refuses
to move the arm until the map is redone.

**Guided, with a camera (recommended).** Ask Claude, with the arm-edit-agent skill, to calibrate the arm. It asks for
one pose at a time, looks at the camera to see that the pose is right, and records it. You need no measuring tools
except a ruler. By hand it is the same commands: `armedit hardware calibrate --help` lists the steps.

```
armedit hardware relax                             # the arm goes limp: support it
armedit hardware snap --pose l_pose                # the camera next to the pose to make
armedit hardware calibrate record l_pose ahead     # hold still; reads the servos, never moves them
armedit hardware calibrate status                  # what is missing
armedit hardware calibrate fit                     # try it: errors per table touch, and what to redo
armedit hardware calibrate fit --save
```

**Dots on paper**, without a camera or an agent: `armedit hardware calibrate dots` asks for twelve touches.

**A map from before:** `armedit hardware calibrate import joint_map.json`.

Then `armedit hardware check` prints where the map puts the fixed jaw's tip. Rest the tip on the table at a spot you
measured: height should be 0 and the position within about 1 cm.

## 2. Run

Work up to it, slowly, with the area clear and a hand near the power plug:

```
armedit hardware home
armedit hardware run --replay                      # the arm copies a simulated run; prints how well it followed
armedit hardware run --air                         # the network drives, with no block
armedit hardware run --block 0 20 --color orange   # the real thing
```

`--block L F` is in cm: L to the robot's left (negative for right), F forward of the shoulder axis, which is 2.58 cm
behind the base's front face. The networks were trained on L -8 to 8, F 14.5 to 25.5. Put the block square to the arm.
Orange counts as red: the original network puts it in the left bin.

| Option | |
| --- | --- |
| `--policy` | `active` (default: the run's active version), `original`, a saved edit as `<group>/<edit>`, or a `.pt` file |
| `--slow` | times slower than the simulation, default 3; below 1 is refused |
| `--pause-before-release` | stop with the block held, just before it lets go: measure the release height |
| `--stay` | hold the last pose instead of going home |
| `--yes` | do not ask before moving |
| `--fake` | a simulated stand-in arm, no hardware |

The outcome is estimated from the arm's own readings: look at where the block is. Every run is logged to
`logs/hardware/` with the network's version, inputs, actions and joint angles.

`--fake` checks the real-arm code, not the edit. Its jaw closes more slowly than the real one, and some edits
(`placement/top_left` on orange) never finish their grasp on it although they do in simulation and on the arm. Judge
an edit with `edit-check`.

**Support the arm when a command starts** if it is holding itself up: connecting cuts the torque for a moment.

**Stopping.** Ctrl+C: the arm holds where it is and stays powered. It also stays powered after every run. To turn the
torque off, support the arm and run `armedit hardware relax`. `armedit hardware open` opens the gripper.

## What keeps it safe

- Every joint target passes one gate: finite, inside the joint limits, and never lowering the grip below 1 cm. A move
  home that would sweep through the table is refused.
- The jaw is never sent more than 2.9 % past where it is. Beyond about 4 % the servo's overload protection trips and
  drops the block; `armedit hardware grip-test` measures this on your arm, and is the one command that goes past it.
- LeRobot caps each command at 15 degrees from the present position (15 % for the gripper).
- On connecting, the servos keep the goals they are holding, or take their present position, so the arm does not jump.
  If connecting fails half-way the torque is put back.
- These limits do not know about anything else in the way: other objects, the second arm, or you.
