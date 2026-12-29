---
name: arm-edit-agent
description: >
  Use when someone wants to understand, audit, debug or change a specific behavior of a trained robot
  control policy without retraining: robot arms and manipulators first (SO-100 in MuJoCo, reaching,
  grasping, pick-and-place, sorting, placement), or any small MLP control policy from Stable-Baselines3
  or PyTorch. Triggers: "which neurons decide which bin it uses", "why does it miss the grasp", "place
  blocks 3 cm toward the corner", "close the gripper earlier", "put red blocks in the right bin", "lift
  higher over the table", "can I safely change how it carries the block". Use for finding the neurons
  behind a behavior, how far they can safely be moved, and editing weights through them with
  side-effect checks and exact undo, even if they don't say "neurons", "interpretability" or "rulebook".
---

# arm-edit-agent

You study a trained policy **one behavior group at a time**: a named set of 1-4 related behaviors
("placement" = where the arm releases a red block and a blue block in their bins: `red_release_x`,
`red_release_y`, `blue_release_x`, `blue_release_y`). For that group you find the neurons that drive it,
explain them, map what else they touch, measure how far each can be moved, and write it all into a
**group rulebook** that later edits read from. You do not try to explain the whole network.

The work goes through fixed **steps**. Each step ends at a **checkpoint**: a tool computes the checks,
writes pass/fail to `groups/<g>/status.yaml`, and says what to do next. Inside a step you work freely
(any tool, any order, your own hypotheses). Between steps the order is enforced: a step's command
refuses to run until the checkpoint before it has passed, unless you pass `--force-reason "<why>"`,
which is logged to `decisions.md` and must be reported.

## Setup

Install the package into the project with uv (`armedit[all]` adds the optional extras; the core install is
enough for this skill), create a workspace, and list the tasks:
```
uv add "armedit[all] @ git+https://github.com/Sslithercode/armedit"
armedit init W                  # armedit.toml, runs/, models/, tasks/ and example runs
armedit tasks --workspace W     # so100/sort, so100/stack, so100/transport, plus W/tasks/*.py
```
All commands: `armedit <command> --task so100/sort --workspace W --group <g> ...` (`--task` takes a name
from `armedit tasks`; `--workspace` may be left out when `$ARMEDIT_WORKSPACE` is set or the current folder is
inside W). A task's run directory, written `runs/<task>/` below, is `W/runs/<robot>/<task>/`.
`armedit <command> --help` lists a command's options. Example:
`armedit status --task so100/sort --workspace W --group bin_swap`.
Formats (group.yaml, request.yaml, plan.yaml, cards) and every threshold: `references/behavior-groups.md`.
Command options and outputs: `references/tools.md`.

## Step 0: task and setup (once per policy)

For a policy that isn't a built-in task, `armedit new-task <name> --workspace W` writes `W/tasks/<name>.py`
(task `so100/<name>`); edit it (`references/task-adapter.md`), and train its policy with
`armedit train so100/<name> --workspace W` if it has none. Variables are
the vocabulary of every scope and rule; metrics are what behaviors are measured with. Run `setup`.
**Checkpoint:** the policy does what its description says (returns, outcomes, action use); null
baselines saved. **If it fails:** stop and tell the user; nothing proceeds on a mismatched description.

## Part A: understand a behavior group

| Step | Job | Command | Checkpoint (defaults) | If it fails |
| --- | --- | --- | --- | --- |
| 1 | Define the group | write `groups/<g>/group.yaml`; `group-check` | each member metric stable (SE ≤ ¼ of goal size), scope holds ≥ 80% of the metric (not for `first:`/`last:`/`final:` or `change: absolute` metrics), members related, ≤ 4 members, **user confirms**; info: share of states the scopes cover | noisy → smoother metric / more seeds; scope misses → widen or add a variable; unrelated → split; too many members → split by phase × output |
| 2 | Localize, all members at once | `localize` | each member has ≥ 1 candidate beating 2× its null p90 (random units; random sets of the same size for sets); sets ≥ 1.5× their singles; **movable**: all of a member's unit candidates in a layer off together (in scope) move it more than the p90 of random sets of the same size; ≤ 20 candidates; info: explained share (vs the whole layer off; not a gate) | not movable or no unit candidates → a **direction** card: `probe --save` (see Kinds of edit), larger sets, more `--top`; candidates that move the member only by breaking the task → `verdict --kind failure_mode` (below); still nothing → `gap` the member and continue; too many → back to 1, split |
| 2b | Split into subsets | `subsets` | every candidate assigned; crossing candidates listed; ≤ 8 candidates per subset | split the group or tighten localize |
| 3 | Mechanism, per candidate | `profile`, `check-rule --group --member --save`, `split-jobs`, `trace`; sets: `set-type --save` | `fires_when` MCC ≥ 0.6 (tonic: replacement recovers ≥ 75%; a unit firing on < 100 val states gets a **weak** MCC); off only where `matters_when` holds gives ≥ 70% of its effect on the member metric, off elsewhere ≤ 30%; set type backed by numbers | richer condition / variable / tonic; `split-jobs`; regroup the set; weak MCC → `setup --extra-val-episodes N` once for more val states; after ~3 checks save it unverified (the failed check is the evidence) or `gap` it |
| 4 | Coupling, per candidate | `coupling` | tagged clean / shared / entangled / compensated, with numbers | can't fail; many candidates touching one neighbor → suggest merging groups |
| 5 | Sensitivity, per candidate | `sensitivity` (`--op scale\|bias\|shift\|add_unit\|flip_input`) | a dose curve and safe range per candidate, for the kind of edit you mean to make; each member has ≥ 1 usable candidate | back to 2 wider (earlier layer, sets); else the member is "understood but not editable" (`gap`) |
| A | Group rulebook | `group-rulebook`, then `final-eval --group` once | **reach**: some card's dose curve has a safe point that moves the member by ≥ its goal size (absolute value; member `goal_size`, else the group's), or a recorded gap; ≥ 1 usable candidate per member or a gap; every candidate has all three sections or a gap; info: verified cards' explained share (not a gate); then held-out test once | no card reaches the goal safely → wider dose curves, another kind of edit, a direction card, one more localize round; then `gap` the member (understood, can't be moved that far safely) |

Steps 3-5 run **per subset**. A crossing candidate is studied in each subset it touches. A behavior the
policy has never shown has nothing to localize: after step 1, its step 3 is `design-unit` (see Kinds of edit).
A group made only of new-unit, direction and/or input cards (no `localize`, no candidates.json) needs no
`--force-reason`: once step 1 has passed, steps 2 and 2b are recorded in status.yaml as `not_applicable`.

**Direction-first path.** When localize's unit candidates move a member only by breaking the task (with
them off in scope, success / return falls and the member's change is a symptom of failed episodes, not a
new aim), they are failure modes, not edit handles. Record each with
`verdict --group G --cand <id> --kind failure_mode --reason "<the numbers>"` (it counts as done in steps 3-5
and in group-rulebook's card checks; the rulebook lists it under `failure_modes`) and go to direction cards
(Kinds of edit). Don't fill mechanism / coupling / sensitivity for them.
Stop Part A when checkpoint A passes, or the last 3 checks found nothing new (no new verified card, no
larger safe reach for any member), or the user's budget runs out. Explain-only requests ("which neurons decide X") end here.

## Part B: edit through the rulebook

| Step | Job | Command | Checkpoint | If it fails |
| --- | --- | --- | --- | --- |
| 6 | Map the request | write `edits/<name>/request.yaml`; `request-check` | every change is a member metric with a direction and size; every kept behavior exists; `redefines` (optional) names known outcomes or `return`, none also in `keep`; `reach:<member>`: the rulebook reaches ≥ 85% of the size **in the requested direction** (a recorded gap doesn't excuse it; reach is per member, plan-check checks the members together); the output lists every check's value | the group lacks the behavior → add a member (back to 1; cached results are reused) or a new group; `reach:` fails → tell the user the largest safe change in that direction, or shrink the request |
| 7 | Plan the edit | write `edits/<name>/plan.yaml`; `plan-check` | ops inside their cards' safe ranges; ≤ 5 units unless one set needs more; **prediction written first**; multi-unit edits don't fall short of the sum of their singles by > 30% (overshoot passes; when the combined value is off the sum it is saved as the corrected prediction in `plan_check.yaml`, which edit-check then uses); shift, add_unit and flip_input ops aren't held to the 5-unit rule (size reports the units they touch); `goal:<member>`: the prediction (corrected one if saved) points the requested way and reaches ≥ 85% of the size; **user approves** | re-plan from the dose curves; tell the user the largest safe change |
| 8 | Apply and verify | `edit-check --group --name --save` | goal met (≥ 85% of the requested size, in its direction); within 50% of the prediction (the corrected one when plan-check saved one); kept behaviors within tolerance (`change: absolute` ones without a `tolerance`: their own min_effect); return ≥ 90%, bad outcomes ≤ +5 points; beats every safe random edit of the same shape (one member: `beats_random`; several members: `beats_random:joint`, failed only by a random edit as good on **every** requested member, the per-member ones are information; **weak** if < 5 random edits were safe; still fails if one of them did better); verified cards still hold (**weak** if there were none to check); exact undo | goal/prediction → back to 7 (max 2 retries); a card or kept behavior broke → back to 7 avoiding it; random edits as good → say the rulebook didn't help; after 2 retries stop and report |

## Kinds of edit

Match the edit to what the request changes. Each kind has its own dose curve (`sensitivity --op`), the
same checks, and exact undo.

| The request changes... | Edit | How |
| --- | --- | --- |
| **how strongly** it reacts ("move the wrist less aggressively") | `scale_out` / `scale_unit` | a unit's push, ×0.25–1.5 |
| **when / in which situations** it reacts ("close the gripper earlier") | `bias` | a unit's firing threshold |
| **where / which value it aims for** ("place blocks 3 cm toward the bin's corner", "lift higher over the table") | `shift` along a direction | move a quantity the network computes, so its own feedback loop holds the new value |
| **adds a behavior it has never shown** ("lift the block higher while carrying it over the middle of the table") | `add_unit` | a new neuron: its detector says **when** (a condition you choose), its action says **what** (a push on the outputs, or a shift of a direction in its own layer) |
| **swaps or inverts what a 0/1 input means** ("send red blocks to the right bin") | `flip_input` | the first layer reads the input as 1 − x; `amount` 0…1 (an input card `I.<input>`: `sensitivity --cand I.<input> --op flip_input` makes it, no localize) |

**Reuse before adding (rule).** Before adding anything new (a unit, a direction, a group member, a task),
check whether the network or the run already has it: a detector unit, a saved direction card, an existing
member or task. Add new only when nothing existing does the job, and write in `notes.md` what you checked.
`design-unit` enforces this for units: it refuses when an existing unit of that layer already fires ON for
its `--intended` condition (single-unit AUC ≥ 0.95 over the whole bank, within each member scope of the group,
or within `--reuse-scope C`) and names the unit to gate on instead (`--gate nK`).

**Edit what it perceives, not what it does: the first approach for "where / how far / which" requests.**
A closed-loop policy corrects a pushed output but follows a changed perception or target. So first find the
units or direction that carry the network's *perception* of the quantity (where it thinks the gripper or the
block is, which bin it heads for, whether it holds a block), or better its *aim* when one is encoded, and
shift that; push outputs directly only when no perceived quantity explains the behavior. On hidden layers the
default `--min-r2 0.9` often keeps few units and the shift moves nothing (probe then gives a `hint`): use
`--min-r2 0`. For "how strongly /
when" requests, scale and bias fit better. Look for an existing group, card or direction first (rule above).

**Gate on units the network already has.** When the shift should apply only in one situation (per color,
per phase), probe the situation first: `probe --variable carry_red --layer L1 [--scope holding == 1]` (a 0/1
variable reports each unit's AUC). A unit that fires ON with AUC ≥ 0.95 there is an existing detector: gate
the shift on it (`sensitivity --op shift --gate nK`, plan op `"gate": "nK"`). Check within the states that
matter (e.g. `--scope holding == 1`): a detector can be clean while holding and look weak over the whole bank.
A unit that detects the situation by being OFF can't gate it (a gate multiplies by activity). Design a new
gate unit only when no existing one fires ON. `probe --variable` also takes a condition
(`"carry_red == 1 and grip_to_left_bin < 0.08"`, read as 0/1).

**Gates on existing units can leak.** A shift gated on n198 that has a component on n35 moves the n35 gate too,
so two gated shifts interact and the order matters. plan-check's gate crosstalk check (`gate_crosstalk:<card>`)
catches it. Fix it with `probe --zero-units n35` (the other gates' entries set to 0), or gate on dedicated
detector units (`add_unit` at amount 0).

**Tied encodings.** When two inputs encode the same quantity and must move together (a joint command and its
joint angle: `c_rot` and `q_rot`), hold their difference fixed so the probe moves both:
`--keep-fixed c_rot-q_rot,c_pitch-q_pitch,...` (entries may be variables, inputs, or arithmetic of them with
`+ - * /`). A shift that moves one encoding and not the other gives the network contradictory signals: it
ignores the shift or the arm breaks down.

The policy is a closed-loop controller: it moves the joints until the gripper it observes reaches where it
aims. Weakening its push toward the bin is usually undone by the loop (the arm keeps moving a few steps
longer and arrives anyway), while shifting where the network thinks the gripper is, or where it aims, is
kept: the loop itself carries the block to the new place. To shift a quantity:
1. Find the direction that encodes it: `probe --variable V --layer input|L1|L2 [--scope C] [--keep-fixed A,B]`.
   At the input layer, pass in `--keep-fixed` every input that isn't algebraically tied to V (tied inputs are
   other encodings of the same quantity, e.g. a relative position and the absolute positions it is computed
   from: leave those free, they must move with V). Inputs left free that are only correlated with V through the
   policy's own behavior (where the arm tends to be when V is large) leak into the direction, even at R² ≥ 0.9,
   and the shift then moves things V doesn't determine.
   A quantity is often encoded several ways at once (the gripper's position in the joint angles, the joint
   commands and the gripper xyz inputs, or in several units); the probe keeps every unit that V (with the
   `--keep-fixed` variables) determines almost completely, and leaves out units that only correlate with V
   through the policy's behavior. Read `shift_vector_top`: which units
   move with V, by how much, and their R². A shift that misses one of the encodings sends the network
   contradictory signals.
2. Save it as a direction card (`--group G --member M --cand D.<name> --save`), then `coupling` and
   `sensitivity --op shift --grid <amounts in V's units> [--gate U]`. In plans and `run` specs a shift may also be
   gated by `U.<name>`, a unit added by an add_unit op earlier in the same op list. `--gate` makes the shift apply only
   in proportion to one unit or 0/1 input of that layer (for a 0/1 input such as `holding`: only when it is 1); the amounts
   are then in V's units *while the gate is on* (ops carry `gate_norm` = the gate's typical on-activity).
3. Test freely first with `run --spec '[{"layer": "...", "op": "shift", "vector": [...], "when": "..."}]'`
   (interventions on activity, any layer including `input`, any condition); only weight edits ship.

Scale, bias and shift only move what the network already computes. When the request needs a condition
no unit tracks, **add a unit** (a gated shift whose gate you build yourself):
1. Write the op (`references/tools.md`): `detector` = terms over the layer below (inputs for L1, units or
   `U.<name>` for L2), a bias, `shape` step (a clean 0→1 switch, `sharpness` k) or ramp, an optional 0/1
   `gate`; `action` = `push` onto the outputs (last hidden layer only) or `shift` along a direction of the
   unit's own layer (e.g. `probe --layer L1 --save`'s direction file); `amount` = the default dose.
2. `design-unit --name N --spec <json> --intended "<condition>" --save` checks the detector on the state
   banks with **zero episodes**: on (s > 0.5) where intended (MCC), silent elsewhere (off-target rate). A
   unit that is silent outside its condition provably changes nothing there.
3. Then as usual: `coupling --cand U.N`, `sensitivity --cand U.N --op add_unit --grid <amounts>`, and
   plan with the card's op (`"card": "U.N"`) inside its safe range.

A **flip** (`flip_input`) changes what the policy is told about a 0/1 input (color, holding), so everything
that follows from it moves together: it is the edit when the request swaps the input's meaning, and it only
takes inputs whose every state-bank value is 0 or 1 (others are refused with the list). Outcomes the
environment defines from the original meaning (e.g. `wrong_bin`, and the return / success computed from it)
change with such an edit by design: the request must say so (`redefines`, below), and those outcomes are
left out of `keep`. Its random baseline in edit-check is the other 0/1 inputs flipped by the same amount; with
fewer than 5 of them `beats_random` is **weak**. Partial flips are unsafe (an input read as 0.5 is neither
value): plan amount 1, or an amount inside the card's `safe_range_flipped`; use the default grid so the dose curve
has interior points.

**Redefined outcomes.** When the request itself says some environment outcomes (and/or the return) change
meaning, list them in request.yaml `redefines: [wrong_bin, return]` and pass the same names to
`sensitivity --redefines wrong_bin,return`. The safety gate (return ≥ 90%, bad outcomes ≤ +5 points) then skips
exactly those names. Every other bad outcome (dropped, timeout, …) stays gated. plan-check and edit-check still
show each one as `redefined:<name>` with its change (information, ok). request-check refuses a name that is also
in `keep`, or that is not a known outcome. plan-check fails a card whose dose curve skipped a name the request
doesn't list. Use it **only when the request text says those outcomes change meaning** (e.g. "send red blocks
to the right bin": the environment still calls that `wrong_bin`), never to get an edit past a safety check.
Say in the report which names were redefined and what they did.

Two cautions. The policy has **no memory**: the condition must be visible in the current observation at
every moment the behavior should happen ("where the block started" is gone once it is lifted; color,
holding, current position and height are fine). Also check where else the condition holds (carrying over
the middle may include lowering onto a target there). To **AND** several conditions, add one unit per
condition in L1 and AND them with an L2 unit that reads the `U.<name>` units (terms 1 each, bias −(n − ½),
sharpness ≥ 2; the L1 units can have amount 0: pure detectors, which change nothing downstream and need no
coupling or dose curve of their own).

Plan from the cards: prefer **clean** candidates with a wide safe range and high efficiency. A
**compensated** candidate needs its compensating partner edited too, or a different candidate. An
**entangled** candidate needs the neighbor it touches in the request's `keep` list. Coupled sets are
edited together (`ops` for every member).

Accepted edits are **layers** over a base that is never written to. After the user accepts an edit,
`edit-accept` adds it as a layer on top of the stack; later commands run the new active version, and
`status` lists stale cards to re-measure before relying on them. `history` shows the layers and versions;
`disable --edit <id>` turns one off (`revert --edit <id>`: it and every later one). Layers after a
disabled or re-enabled one become **unverified**: they were checked on other weights. Run `verify --edit <id>`
on each before `merge --out <file>`, which writes the active version as one weights file plus its manifest;
that merged file is for deployment (other tools), or as the policy of a new run.

## Where you're asked, and when nobody answers

The user is asked at two checkpoints: step 1 (confirm `group.yaml`: `--confirmed-by user`) and step 7
(approve the plan and prediction: `--approved-by user`). Show them the file, the baseline numbers, and
your reasons. If nobody can answer (unattended run, eval), use `--confirmed-by assumed` /
`--approved-by assumed`; it's logged, and the report must say so.

## Working inside a step

These are yours to use at any time, in any order: `profile`, `trace`, `split-jobs`, `probe`, `run`
(any intervention, including conditional ones with `when`/`unless`), `groups`, `regimes`. Write one
line per check in `groups/<g>/notes.md`: hypothesis, result, verdict. Run `status --group <g>` whenever
you're unsure where you are; it shows failed checks and the next step.

**Forcing a gate** is for when you understand why a checkpoint failed and the failure doesn't affect
what comes next (e.g. a calibration threshold that doesn't fit this task). Never force past a failure
you haven't explained. A threshold you think is wrong is the user's decision: explain, ask, and record
it in `decisions.md` (or force with that reason in an unattended run, and report it).

## Rules of evidence

Learned the hard way while developing the skill; `references/pitfalls.md` has the lessons.
1. **Every number is compared with a random intervention of the same kind and size.** The tools do
   this (nulls in localize, coupling, edit-check); don't quote an effect without its null.
2. **"Off" means 0 for ReLU units**, never the average.
3. **Damage alone proves little.** The condition test (off only where the rule says it matters vs
   only elsewhere) is what makes a rule causal.
4. **Fires ≠ matters.** Record both (`--matters-when`).
5. **Importance is not editability.** The strongest candidate is often unsafe to move at all; the dose
   curve decides, not the effect size.
6. **Seeds stay apart.** Localize on screen episodes, check on val, choose edits on select, confirm on
   val; test is read only by `final-eval`, once per card per group version (cards added later get their
   own held-out test at the next `final-eval`). Never revise a card after its test result.
7. **Write a prediction before every edit.** An edit that wasn't predicted teaches nothing when it
   works and can't be diagnosed when it doesn't.
8. **Gaps are results.** A rulebook that lists what it couldn't explain beats one that forces rules.

## Reporting

For the group: members, subsets, the main cards in plain language (what fires when, what it pushes,
what it touches, how far it can move), explained share per member, held-out results, gaps, and every
forced gate or assumed answer. For an edit: request, plan and prediction, measured result vs
prediction, kept behaviors, random-edit comparison, card checks, undo. Say what is **not** shown
(e.g. no random-network control).

**Weak checks** (`weak_checks` in a command's output and in status.yaml; `"weak": true` on the check) are
reported as weak, never as passes: say what each rested on (e.g. "beats random: weak, only 2 of 10 random
edits were safe to compare with"; "cards hold: weak, nothing to check"). A step whose only doubts are weak
checks may go on, but the report names them. `info` blocks (explained share, scope union) are context, not
checks.

## Robot arm notes

- **Phases make scopes.** Manipulation tasks run in phases (reach, grasp, carry, release, home). Members
  and conditions are clearest scoped to one phase, with variables such as `holding` or gripper open/closed.
- **Position is encoded several ways at once** (joint angles, joint commands, gripper xyz, distances to
  targets). A shift must move every encoding together, or the network gets contradictory signals: probe
  with `--keep-fixed` for the variables that should stay put and read `shift_vector_top` before shifting.
- **Gates come from the task's categories.** A color or object-type input, or a unit that tracks a
  combination such as "carrying a red block", can gate a shift so it applies only there. A combination of
  conditions is usually already encoded by some unit: probe or profile for it before building one
  (`add_unit`, see Kinds of edit).
- **Stay inside the hardware.** Keep doses well inside the safe range and the joint limits, and test every
  edit in simulation before it runs on a real arm.

## The real arm

To calibrate a real SO-100 (you guide the user through poses while watching a camera) or run a network on it, read
`references/hardware.md` first. `armedit hardware run` drives the active version, so no merged file is needed. Never
move the arm without the user's yes for that motion.

## Whole-network mode

The older whole-network loop (survey everything, 80% coverage) is still available for audits that
really need the whole network: `references/whole-network.md`.
