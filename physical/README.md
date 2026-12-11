# Running the sorting network on the physical SO-100

The network and its edits are unchanged from the simulation. This folder gives the network the same 23 inputs on
the real arm: joint angles from the servos (through LeRobot), the grip position from the MuJoCo model's
kinematics, and the block's position and colour from where you put it on the mat.

All commands run from the project root with `.venv\Scripts\python.exe -m ...` (Python 3.12).

| File | What it does |
|---|---|
| `map_joints.py` | Touch dots on a sheet to find how LeRobot's joint readings map to the model's angles; `--check` to verify live |
| `run.py` | Run the original or edited network: real block, air run, or the arm copying a sim run |
| `env.py` | The real-arm version of the sorting environment (inputs, grasp estimate, table-height limit) |
| `joint_map.py` | The per-joint conversion |
| `touch_fit.py` | Fits the conversion from the touches, through the arm's model |
| `arm_io.py` | `RealArm` (LeRobot SO-100) and `FakeArm` (the sim standing in, for tests) |
| `tests/` | `python -m pytest physical/tests -q`: everything above, on the stand-in arm |

Every command also takes `--fake` to try it on the simulated stand-in arm without hardware.

## Steps

1. **Port.** The follower arm is on `COM4` (its servo calibration matches `my_follower`; COM3 is the other arm).
2. **Joint map by touching dots** (about 10 minutes): `python -m physical.map_joints --port COM4`
   - Sheet: fold a letter/A4 sheet in half lengthwise, open it, put one short edge flush against the flat front
     face of the base with the crease in the middle, and fix it in place. Dots measured from that edge:
     A on the crease 12 cm out, B on the crease 22 cm out, C 8 cm to the robot's LEFT and 16 cm out.
   - Torque is off. 12 touches: put the tip of the FIXED jaw exactly on the dot, with the arm bent a different way
     each time as the prompt says, and press Enter.
   - Wrist roll: fingers straight down over A with the jaws along the crease (moving jaw on the far side), then
     only the wrist a quarter turn so the moving jaw is on the robot's left.
   - Gripper: fully closed, fully open, closed on a block.
   The fit uses the arm's model to find each joint's direction and offset from where the fingertip must have been,
   and prints the error per touch in mm (under 6 good, under 10 acceptable).
3. **Check:** `python -m physical.map_joints --port COM4 --check`. Move the arm by hand and touch the fixed jaw's
   tip to the dots: the printed sheet position should match within about 1 cm (A = 0 / 12 / 0).
4. **Copy a sim run, no block:** `python -m physical.run --port COM4 --replay --slow 3`
   The arm follows a simulated sort and prints how closely each joint tracked.
5. **Air run, no block:** `python -m physical.run --port COM4 --air --slow 2`
   The network drives the real arm; the grasp is pretended. The gripper should go down at the block zone's middle,
   then to the orange bin.
6. **Grip test:** `python -m physical.grip_test --port COM4`. Put the block between the open jaws when asked; it
   squeezes 2, 4, 7, 12 % past contact and prints the load. LeRobot's gripper protection trips at ~22-25 % load
   (about 4 % past contact) and then weakens the grip to ~10 %, so the block slides out. The run therefore never
   sends the jaw more than 0.10 rad (~3 %) past where it is (`GRIP_SQUEEZE` in env.py).
7. **The real thing:**
   `python -m physical.run --port COM4 --policy original --block 0 20 --color orange`
   `python -m physical.run --port COM4 --policy edited --block 0 20 --color orange`
   Put the block square to the arm at the given spot (L cm to the robot's left, F cm forward; the block zone is
   L -8..8, F 14.5..25.5). Original: orange to the left bin. Edited: orange to the right bin.

Start slow (`--slow 2` or `3`) and keep a hand near the power plug. Ctrl+C stops: the arm holds its position, you
support it, then torque goes off. Every run is logged to `physical/logs/`.

## How the inputs are made

- **Joint angles:** LeRobot degrees (from the middle of each calibrated range) converted with the joint map.
- **Joint targets:** kept by the program. They start at the measured pose, and each step adds the network's
  output × 0.04 rad (0.12 for the jaw), clipped to the model's joint limits, exactly as in the sim.
- **Grip position:** MuJoCo forward kinematics of the measured angles.
- **Block:** the mat position you gave, 1.25 cm up. While held, it moves with the jaw. When the jaw opens, it drops
  straight down onto the mat.
- **Holding:** the sim's rule (jaw commanded closed, jaw nearly closed, block within 2 cm of the grip), plus a real
  check that the jaw stopped on the block instead of closing on nothing.
- **Safety:** a commanded pose with the grip below 1 cm is not sent for the positioning joints, and LeRobot caps
  each command at 6° per joint (15 % for the gripper).

The outcome printed is an estimate from the arm's own readings: look at where the block actually landed.
