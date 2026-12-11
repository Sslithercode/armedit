# Dashboard (armedit)

**armedit** is a local page for looking at an edited robot-arm policy. It shows the original robot and the edited robot
side by side, running the same episode, and lets you move the edit's sliders by hand to see what changes.
It can also launch the skill's agent on a new request and show it working (see "New request").

Everything shown is computed by the project's own code (the task's environment, its policy, and the
skill's edit library). The browser only draws it.

## Layout

The top bar has **armedit** and two tabs, **New request** (left; the page opens here) and **Saved networks** (right) (the active one is
underlined, and is the only place that names the screen: there is no breadcrumb).

- **Saved networks** (address `#saved`): one block per saved network, the
  three built-in ones and every network the agent made (marked "made by the agent"). Each block shows the
  network's label and file name (`so100_sort_bc.pt`), then one row per edit: the edit's name, a short
  description cut from the edit's own request text (its first sentence, at most about 60 characters; the
  full text is the row's tooltip), and the skill's edit-check verdict from `edit_card.yaml`: "passed",
  "failed" or "not checked". A network without an edit shows "no edit yet" and an "open original" link.
  Clicking an edit opens the 3D viewer on it. Nothing runs on this screen; the arms load only when an
  edit is opened.
- **The viewer** (`#view/<task>/<group>/<edit>`, or `#view/<task>` for the original network only):
  everything described under "What you see". Its header row has "← Saved networks" and the network and
  edit pickers; switching with the pickers updates the address, so reload and the browser's back button
  keep your place. Going back home pauses playback.
- **New request** (`#new-request`, a run at `#run-<id>`): see below.

## What you see in the viewer

- **Two 3D views**, original on the left and edited on the right, with one shared camera. Under each is a
  readout for that episode (for example "block lands +1.0 cm from centre", or "timeout: block not placed"
  when the block never lands). A transport bar plays, pauses, scrubs and changes speed; the episode picker
  lists the edit's validation episodes.
- **Neuron / direction table**, one row per card of the edit's group. Columns, in order:
  - *Name*: the unit or direction (monospace).
  - *What it does*: a plain-language description.
  - *Fires when*: the situation in which it is active.
  - *Active during the episode*: a small trace over the episode, colored by phase, with the playhead.
  - *Test set*: "passed", "failed" or "not verified", from the card's held-out test.
  - *Adjust*: a slider with its value and a green safe band (the range measured to be safe). Dragging
    outside the band turns the value amber; the run still happens.
- **Edit panel**: the request, how the edit works in three steps, what changed in the network (exactly
  reversible), and the measured line. It starts as the skill's measured change, from `edit_card.yaml`
  (edit-check, change vs the original). After a slider is released it is replaced by a fresh mean over the
  validation episodes (30 stacking, 60 sorting), computed in the background by the dashboard.
- **Combination banner**: when more than one slider differs from the saved edit, it says "This combination
  hasn't been measured: each safe band was measured with one change alone."
- **Buttons**:
  - *Set to the edit*: every slider to the edit's value (the dark tick on each slider). The page opens with
    every slider at the original network's value, so both arms move the same until you apply the edit.
  - *Undo edit*: removes the edit completely (the edited robot becomes the original network) and shows
    that the weights are identical to the original.
  - *Save as new model*: writes the adjusted edit under a name you choose, marked **unverified**.
  - *Verify*: runs the skill's full edit-check on the saved model in the background (takes minutes,
    progress is shown) and marks it verified or failed, listing the failed checks.

## The Real tab (sorting networks)

The viewer's header has a **Sim / Real** switch. **Real** appears only for sorting networks (the task the physical
SO-100 is set up for, see `physical/README.md`). It runs the same network the sliders make in Sim on the real arm:

- **Home**: the arm moves (3 s) to the network's home pose, gripper open.
- **Run network**: home, then the network picks the block from the taped pick-up zone (centre line, 17.4 cm out
  from the base's front face) and sorts it. Block colour, speed (1/3, 1/2 or full) and *Pause before release*
  (freeze over the drop spot, block still held) are set next to it.
- **Stop**: freezes the arm where it is (it holds; torque stays on). **Open gripper**: opens it in place.
- **Live / Last run**: grip position and height, holding, joint angles; then the outcome (estimated from the arm),
  where and how high it let go. **Desk camera**: a still from camera 1 after each run.
- "Runs:" says which network goes to the arm (the original, the saved edit, or the edit with the sliders as set),
  with the same amber warnings as Sim for values outside a safe band or an unmeasured combination.

One action at a time; each connects to the arm (COM4), works, and disconnects with torque on, so `physical.run`
can use the port between actions. Code: `dashboard/real.py`; endpoints `/api/real/{status,home,run,stop,open,camera.jpg}`.
Run logs go to `physical/logs/` (`*-dashboard.npz`). Tests use the MuJoCo stand-in arm (`dashboard/tests/test_real.py`).

## Two ways in

- **New request** tab: start the agent on a network and a request, and watch it work.
- **Saved networks** tab: look at an edit that already exists, as described above. An edit made by the
  agent shows up there once its `policy_edited.pt` exists; **Open this edit** in a finished run opens it
  in the viewer.

## New request

Claude Code runs the `arm-edit-agent` skill in the background, with the same instructions and limits as
the fresh-agent runs (no scripted expert, no hand-written weight edits, only the skill's tools, never
`edit-accept`). One run at a time.

The page is headed **Start an edit**, with the form on the left and the **Runs** list on the right (newest
first: state, request, start time; click one to open it). The form:

- **Network** and **Environment** side by side. Network is a file from `models/`; **Upload…** next to it
  adds your own `.pt` (a saved MLPPolicy) or `.zip` (Stable-Baselines3), up to 50 MB, to the list.
  Environment is sorting, stacking or transport; choosing one fills in **What it does** (the network's
  behavior, from that environment's adapter; you can edit it).
- **What to change**: the edit request, what to understand and how to change it, in plain words.
- **Ask me at the approval points** (bottom left): on by default (see below). **Start run** (bottom right).

After **Start run**, the page is headed **Run <id>** (with a **New request** button back to the form) and shows the run: the skill's steps as a checklist (setup, group, localize,
subsets, mechanism, coupling, sensitivity, rulebook and final eval, request, plan, verify), each with a
one-line summary taken from the tool's own record; the agent's raw actions in a fold-out; elapsed time;
and the state (running, waiting for you, done, stopped, failed, interrupted).

### Approvals

The skill has two approval points: the behavior group (step 1) and the plan with its prediction (step 7).
With the switch on, the agent stops at each one and the page shows a card with the file and the agent's
reasons. Three buttons:

- **Approve**: the agent records your approval and goes on.
- **Change**: you write what should change; the agent revises and asks again.
- **Approve and don't ask again**: approves this one; later approvals in the run are recorded as
  `assumed` (the "How this edit was made" panel shows which approvals were given and which assumed).

With the switch off, both approvals are recorded as `assumed` from the start.

### Where things are written

- The agent writes one new adapter, `tasks/<environment>_<id>.py`, and its run folder
  `runs/<environment>_<id>/`. Nothing existing is edited.
- The dashboard itself writes only `dashboard/agent_runs/<id>/` (the run's record, the agent's stream,
  uploaded networks) and `dashboard/saved/`.
- **Protection check**: at the start the server records every file under `runs/`, `tasks/`, `models/`,
  `arm/` and `.claude/` (except the new adapter and run folder). When the agent stops, any other change
  there is shown as a red warning listing the files. No warning means nothing else was touched.

### What it needs

- Claude Code installed, **logged in**, and the computer **online**. It uses Claude tokens (a full run is
  about an hour).
- **Stop** is always available while a run is running or waiting.
- **Continue** resumes the same agent session after a Stop, or after the server restarted or the agent's
  process died (the run comes back as "interrupted"). Runs are kept in `dashboard/agent_runs/`, so a
  restart loses nothing.

## Install and launch

From the project root (Windows):

```
uv sync
.venv\Scripts\python.exe dashboard\server.py
```

(`fastapi`, `uvicorn` and `httpx` are in `pyproject.toml`.) Then open http://127.0.0.1:8765/ in a
browser. It works offline: three.js is bundled in `dashboard/static/vendor/`.

## Scope (v1)

- **Sorting** (edit `top_left`) and **stacking** (edit `left_1cm`): full table and edit panel. Both are
  about moving the placement of blocks, and the sliders stack: you can change several at once.
- **Swap bins** (sorting, edit `swap_bins`): the color swap made by a fresh agent with the skill on
  2026-12-01 (`runs/so100_sort/groups/bin_swap/edits/swap_bins`). Red blocks go to the right bin (100%) and
  blue to the left (97.4%) over 60 episodes. Its edit-check passed, with two weak checks, and its approvals
  were assumed. The environment's own success numbers drop because it still calls these placements
  `wrong_bin`, which is expected.
- **Transport** is listed with the original network only ("no edit yet"), with no neuron table.
- Sorting unit rows marked "Not described yet" are candidates the skill located but has not described.

## Where saved models go

Saved edits: `dashboard/saved/<name>/` (the policy, a `record.yaml`, and later the verification results). A model is
`unverified` until Verify passes. Saving never overwrites an existing name and refuses names that would
leave that folder.

The dashboard's own code never writes into `runs/`, `models/`, `arm/`, `tasks/` or the skill (only the
launched agent writes its new adapter and run folder, see "New request"). Verify reads the skill's
state under `runs/` read-only. Episodes are cached in memory while the server runs; nothing is written outside `dashboard/saved/` and `dashboard/agent_runs/`.

## Tests

```
.venv\Scripts\python.exe -m pytest dashboard/tests -q -m "not slow"   # fast, seconds
.venv\Scripts\python.exe -m pytest dashboard/tests -q                 # all, including slow
```

The slow tests run real episodes and the full verification, and take minutes.
