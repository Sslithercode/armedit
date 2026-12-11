# SDP: editing robot-arm policies with an LLM

Plan: `PLAN.md`.

| Folder | What it is |
| --- | --- |
| `.claude/skills/arm-edit-agent/` | The Claude Code skill, focused on robot arms: tools plus a structured loop for finding the neurons behind a behavior of a trained robot policy (SO-100 in MuJoCo first, any small MLP policy from Stable-Baselines3 or PyTorch), checking them against random interventions, and editing weights through them with side-effect checks and exact undo. Start with its `SKILL.md`. |
| `tasks/` | Task adapters (one file per policy + environment): `so100_sort.py`, the SO-100 arm sorting blocks by color |
| `arm/` | The SO-100 sorting environment (`so100_sort.py`), the behavior-cloning trainer and a viewer |
| `models/` | Trained policies (e.g. `so100_sort_bc.pt`) |
| `runs/` | Skill outputs per task: groups, cards, rulebooks, edits, notes, logs (`runs/so100_sort/`) |
| `studies/lunar_skill_dev/` | Where the skill's behavior-group workflow was developed and debugged on LunarLander before moving to the arm: lander adapters, runs, the original evals and pitfall stories |
| `studies/lunar_discrete_v0/` | The first study (discrete LunarLander), its pipeline scripts and `METHODOLOGY.md` |
| `dashboard/` | **armedit**, the local dashboard (FastAPI + browser page): start the agent on a request and follow it; original vs edited robot side by side, the neuron table, sliders with safe bands, save and verify. See `dashboard/README.md`. |
| `sim.py`, `mujoco_menagerie/` | MuJoCo SO-100 arm driver and model |

Setup: `uv sync` (Python 3.12, pinned in `.python-version` and `pyproject.toml` because the LeRobot hardware
commands need 3.12; exact versions in `uv.lock`). Add packages with `uv add`, not pip. box2d builds with
`swig` through `[tool.uv.extra-build-dependencies]`; it is only needed for the LunarLander studies.
Use the skill from Claude Code in this folder, e.g. "which neurons decide which bin a block goes to?" or
"place blocks 3 cm toward the corner of their bin".
