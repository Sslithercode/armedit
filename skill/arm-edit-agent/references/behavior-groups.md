# Behavior groups: files, formats, checks

## Contents
- Folder layout
- group.yaml (step 1) and metric forms
- candidates.json, subsets.yaml (steps 2, 2b)
- Cards (steps 3-5)
- rulebook.yaml (checkpoint A)
- request.yaml, plan.yaml, edit_card.yaml (steps 6-8)
- status.yaml, gates, decisions.md
- Thresholds
- Stacked edits

## Folder layout
```
runs/<task>/
  setup.json, thresholds.yaml, log.jsonl, results/, bank/, heldout/
  versions/        stack.yaml (base, layers, active version), layers/<id>.json, cache/ (disposable), index.json
  base/            older runs only: current.pt, versions.json (imported once as the stack's base)
  groups/<g>/
    group.yaml  candidates.json  subsets.yaml  cards/<cand>.yaml  rulebook.yaml
    status.yaml  decisions.md  gaps.yaml  notes.md
    edits/<name>/  request.yaml  plan.yaml  edit_card.yaml  layer.json  edit_log.json
```
Candidate ids: `L2.n30` (one unit) or `L1.n3+n7+n9` (a coupled set); `D.<name>` direction cards, `U.<name>` new units, `I.<input>` 0/1 inputs (flip_input). Card files use the same id.

## group.yaml (you write it; `group-check` validates it)
```yaml
name: placement
goal_size: 0.03                # the size of change you expect to ask for; sets the stability check
members:                       # 1-4 related behaviors
  - name: red_release_x
    metric: release_dx         # see metric forms below (here a task `metrics` function)
    scope: "carry_red == 1"    # where the behavior happens (task variables)
    change: absolute           # measured in metres, not relative to the baseline
    goal_size: 0.03
    targets: [Rotation, Pitch, Elbow, Wrist_Pitch]   # outputs it acts through (ACTIONS names); default all
  - name: red_release_y
    metric: release_dy
    scope: "carry_red == 1"
    change: absolute
    targets: [Rotation, Pitch, Elbow, Wrist_Pitch]
  - name: blue_release_x
    metric: release_dx
    scope: "carry_blue == 1"
    change: absolute
    targets: [Rotation, Pitch, Elbow, Wrist_Pitch]
  - name: blue_release_y
    metric: release_dy
    scope: "carry_blue == 1"
    change: absolute
    targets: [Rotation, Pitch, Elbow, Wrist_Pitch]
neighbors:                     # outside the group, must stay protected
  - name: success
    metric: return
    tolerance: 0.1             # optional; default thresholds.neighbor_tol (change: absolute: its own min_effect)
  - name: wrong_bin
    metric: "outcome: wrong_bin"
    change: absolute
    tolerance: 0.05
  - name: dropped
    metric: "outcome: dropped"
    change: absolute
```
Optional per behavior: `change: absolute` (changes are measured in the metric's own units, e.g. metres,
not relative to the baseline: use it for positions and other readings that can be near 0; such a member
also takes its own `goal_size` in those units, and step 1 skips the scope-coverage check for it, since the
quantity exists at every step), `min_effect` (smallest change that counts in localize/sensitivity, in
the same units as the change; default thresholds.localize_min_effect for relative behaviors, and
`absolute_min_effect_frac` × the behavior's goal size (its `goal_size`, else the group's) for `change: absolute`
ones, since 0.02 read as metres would be 2 cm whatever the goal), `tolerance` (how far a kept behavior may move in
steps 4, 5 and 8; default thresholds.neighbor_tol, except `change: absolute` behaviors, whose default is their own
min_effect, explicit or default; outcome rates (`"outcome: ..."`) keep neighbor_tol. edit-check's `keep:` checks
name the tolerance used and where it came from).

**Metric forms** (all computed per episode, inside the rollouts, on in-scope steps only):
| Form | Meaning |
| --- | --- |
| `release_dx` | a task `metrics` function on the in-scope steps: `fn(actions)` or `fn(actions, states)` |
| `"step: <formula>"` | mean over in-scope steps of a formula over variables and `a_<action>` columns (e.g. `"step: grip_z"`, `"step: abs(a_Wrist_Pitch)"`; discrete: 0/1 per action) |
| `"first: <formula>"` | the formula (variables, `a_<action>`) on the first in-scope step; NaN if the scope never holds (e.g. `"first: grip_block_dist"` with scope `holding == 1`: how far off the grasp was) |
| `"last: <formula>"` | the formula on the last in-scope step; NaN if the scope never holds (e.g. `"last: grip_dx_bin"` with scope `holding == 1`: where the block was let go) |
| `"final: <formula>"` | the formula over variables (no actions) on the final observation, the state **after** the last step: where things ended up, even after the scope (e.g. `"final: block_dx_bin"`: where the block came to rest); scope ignored |
| `return`, `length` | episode return / length (scope ignored) |
| `"outcome: wrong_bin"` | 1 if the episode ended that way |

Choose metrics that move when the behavior moves and stay quiet otherwise. A behavior with no clear
metric isn't ready for this workflow: add a variable or metric to the task first.

**Step 1 checks** (val episodes, train states): `stable:<m>` relative SE ≤ `metric_stability` ×
`goal_size`; `covers:<m>` share of the metric from in-scope steps ≥ `scope_coverage` (skipped for
`change: absolute` members and the point forms `first:` / `last:` / `final:`, which read one moment);
`related:<m>` state overlap ≥ `member_overlap` or a shared target; `size:members` ≤ `group_max_members`;
`user_confirmed`. `info.scope_union_share_of_states`: the share of states inside any member's scope
(information only; size is judged by members here and by candidates in step 2).

## candidates.json (`localize`)
For each member, in parallel: a state-level pre-screen ranks every live unit of every layer by how
much switching it off moves the member's target outputs on in-scope states; the top `--top` per layer
go to rollouts, switched off **only in the member's scope** (screen episodes). Each rollout measures
every member and neighbor at once. Also run: `--null` random units (the null), correlated clusters
(coupled sets, ≥ `--min-corr`) and their members, random sets of each set size (the set null), and the
whole layer (for the explained share). A candidate **beats its null** when |effect| > `null_margin` ×
the null's p90 and ≥ `min_effect`.
```json
{"nulls": {"red_release_x|L2|1": 0.0014, "red_release_x|L2|2": 0.002},
 "members": {"red_release_x": {"candidates": ["L2.n121+n219", "L1.n219"], "explained_share": {"L2": 0.44},
                               "layer_effect": {"L2": -0.167},
                               "movable": {"L2": {"joint_effect": -0.074, "units_off": 2, "random_p90": 0.002,
                                                  "n_random": 6, "beats_random": true}}}},
 "candidates": {"L2.n121+n219": {"layer": "L2", "units": [121, 219], "kind": "set",
                "by_member": {"red_release_x": {"effect": -0.0736, "null_p90": 0.002, "beats_null": true,
                                                "all_effects_when_off_in_scope": {"...": 0}}}}}}
```
Effects are relative changes of the member metric (−0.06 = 6% less), or absolute for `change: absolute`
members (−0.0736 = the red block is let go 7.4 cm further toward the robot's right).
**Step 2 checks**: `has_candidate:<m>`; `movable:<m>`: all of the member's kept unit candidates in a layer
switched off together, in scope, move the metric by more than the p90 of random sets of the same total
size switched off the same way (random sets of that size already rolled out are reused; at most
`--null-sets` new ones per member and layer); passes if any layer does; a member with no unit candidates
fails it (make a direction card); `size:candidates` ≤ `max_candidates`.
**Explained share** (information only, under `info`): the same joint change ÷ the change when the whole
layer is off, both in scope. The whole layer off usually destroys the behavior (≈ −100%), so the share is
small, negative, or > 1 for reasons that say little about the candidates; it never gates.

## subsets.yaml (`subsets`)
Members are linked when they share ≥ `subset_link_min` candidates; linked members form a subset.
A candidate kept for members in different subsets is **crossing**: study it in each. When the split is
used (passed or forced), `subsets` writes card skeletons (`layer`, `units`, `kind`, `subsets`, `localize`
effects). Cards of candidates no longer in candidates.json (an earlier localize round) are moved to
`cards/_retired/` and stop counting in steps 3-5.

## Cards (steps 3-5)
```yaml
id: L1.n198
layer: L1
units: [198]
kind: single                  # or set
subsets: [S1]
localize: {red_release_x: {effect: -0.012, beats_null: true}}
mechanism:                    # check-rule --group G --member M --save  /  set-type --save
  red_release_x:
    kind: neuron              # neuron | multi_job | tonic | set
    fires_when: "carry_red == 1"
    matters_when: null
    meaning: "carrying a red block: steers the carry toward the left bin"
    verified: true
    checks: {behavioral: {...}, activation: {mcc: 0.95}, condition: {true_share: 0.9, false_share: 0.05}, push: {...}}
    attempts: [{fires_when: "holding == 1", verified: false, failed: [activation_mcc]}]   # earlier tries; a worse re-save never replaces a better rule (--replace forces it)
coupling:                     # coupling
  tags: [shared, entangled]   # clean | shared | entangled | compensated
  drives: [red_release_x, red_release_y]
  touches_neighbors: [success]
  compensated_by: []
  effects: {...}              # the change of every behavior under `how` (what was done)
  how: "units switched off everywhere vs random units"
  effects_off_everywhere: {...}   # unit and direction cards only (same numbers; new units are added, not switched off)
  null_p90_everywhere: {...}
  null_kind: random_units     # random_units | random_dense_directions | single_input_dims | random_action_vectors
  firing_overlap_with_scopes: {...}
sensitivity:                  # sensitivity
  outputs: [Rotation, Pitch, Elbow, Wrist_Pitch]
  curve: [{scale: 0.8, safe: true, member_change: {...}, return_frac: 0.99, efficiency: {...}, ops: [...]}]
  safe_range: [0.6, 1.0]
  usable_for: [red_release_x] # safe scales that move the member beyond its null
held_out: {red_release_x: {passed: true, failed: [], test: {mcc: 0.94, true_share: 0.84, ...}, val: {...}}}   # final-eval --group
observed_edits: [...]                       # appended by edit-check --save
weights: {mechanism: <hash>, coupling: <hash>, sensitivity: <hash>}
```
Mechanism tests use the **member's metric** (not return): behavioral (off everywhere moves the metric
beyond the scoped null, paired p < max_p), activation MCC, condition true/false shares. The result reports
`firing_states_val`; below `min_firing_states` the MCC is marked weak (`activation.weak`, `weak_checks`;
pass/fail unchanged). `armedit setup --extra-val-episodes N` (once) records N more episodes' states (seeds
`val_extra`, default 60-79) into `bank/val_extra.npz`; the MCC then uses val + val_extra states. Sets: four
numbers per set (each member off alone, all off), type = redundant OR (joint ≥ 1.5× sum of singles),
AND-like (each single ≥ 70% of joint), else additive; essential members = singles ≥ 30% of joint.
Coupling tags: **shared** drives > 1 member beyond the null; **entangled** moves a neighbor beyond its
null and half its tolerance; **compensated** another subset candidate's activity rises ≥
`compensation_rise` when this one is weakened ×0.6 in closed loop. Sensitivity: readout weights onto
the target outputs (last hidden layer) or all outgoing weights (earlier layers), scaled over the grid
on select episodes; **safe** = return ≥ `edit_return_frac`, bad outcomes ≤ +`edit_max_outcome_rise`,
neighbors within tolerance; the safe range is the contiguous safe interval around 1.0.

### Direction cards
A quantity spread over many units (or several inputs) is a **direction** candidate, made by `probe --save`
(id `D.<name>`). The card holds `direction_layer`, `variable`, `scope`, `direction_file` (the shift vector:
change of each unit per +1 of the variable, with the `--keep-fixed` variables held fixed; units the
variables don't determine with R² ≥ `--min-r2` are zero), and `mechanism.<member>` with the probe numbers
(`used_beyond_random` = verified). `coupling` removes the direction (mean-ablation) instead of switching
units off, against random directions. `sensitivity --op shift --grid <amounts> [--gate U]` gives its dose
curve; the safe range is in the variable's units (with a gate: while the gate is on: every op carries
`gate_norm` = the gate's typical activity when on, and the effective shift is amount / gate_norm × gate
activity; the output reports it as `gate_typical_activity`). Direction cards are never retired by `subsets` (they don't
come from localize), and count in the step 3-5 checkpoints. Coupling's null for an **input-layer** direction is
single input dimensions removed the same way (every input, or a random sample when there are more than
max(`--null`, 64)), as `probe` does there: a dense mix of raw inputs is no fair null. The output says which
(`null_kind`: `single_input_dims`, `random_dense_directions`, `random_units`, `random_action_vectors`). `group-rulebook` reports their explained share (information only) as
`<layer>:directions` (all verified directions of the layer removed together, in scope, vs the whole layer
off). `final-eval --group` re-runs the same probe on the test states (still readable, still used beyond
random); it does not re-test the edit itself.

### New-unit cards
A behavior the policy has never shown gets a **new unit** (`add_unit` edit, id `U.<name>`), made by
`design-unit --save` after step 1 (nothing to localize):
```yaml
id: U.lift_mid
kind: new_unit
layer: L1
op: {op: add_unit, layer: L1, name: lift_mid, detector: {terms: {grip_y: 1.0}, bias: -0.02, shape: step,
     sharpness: 100, gate: holding}, action: {shift: {vector: {file: <direction file of L1>}}}, amount: 0.02}
intended: "holding == 1 and grip_y > 0.02"
mechanism:
  lift_height:
    kind: new_unit
    verified: true            # = the design check passed
    meaning: "..."
    intended: "holding == 1 and grip_y > 0.02"
    checks: {passed, failed, train: {...}, val: {mcc, off_target, on_target, share_on, ...}, checks: {...}, silent_check: {...}}
coupling: {...}              # the unit added at op.amount vs the same detector with random action vectors of the same norm
                             # (`effects` + `how`; no effects_off_everywhere: the unit is added, not switched off)
sensitivity: {op: add_unit, curve: [...], safe_range: [lo, hi]}   # value = amount; the safe range is around 0
held_out: {lift_height: {test: {mcc, off_target, ...}, val: {...}}}     # final-eval --group: the design check on test states
```
**Design check** (val states, zero rollouts): `mcc` of "on" (s > 0.5) vs `intended` ≥ `unit_min_mcc`;
`off_target` (share of the states where `intended` is false with s > 0.01) ≤ `unit_max_off_target`;
`reads_layer_below` (structural: the detector reads only the layer below, existing weights unchanged);
`gate_binary` when gated. A unit silent outside its condition provably changes nothing there (its outgoing
weights are multiplied by 0). New-unit cards count in steps 3-5 like direction cards and are never retired by
`subsets`; `coupling` and `sensitivity` on them need step 1 only. `plan-check` accepts an add_unit op whose
`card` is the new-unit card, with the card's detector and action unchanged and the amount inside the card's
add_unit safe range (amount 0, a pure detector read by other units, is always in). `edit-check`'s random edits
keep the detector and amount and randomize the action vector (same norm), and `cards_hold` re-checks each
planned new unit's MCC / off-target with the edited weights. `group-rulebook` lists new-unit cards per member
under `new_unit` (no explained share: they add a behavior, they don't explain one).

### Input cards
A request that swaps what a 0/1 input means ("send red blocks to the right bin") is edited with `flip_input`
on an **input card** (id `I.<input>`, e.g. `I.block_is_red`), made by `sensitivity --cand I.<input> --op flip_input`
(or `coupling --cand I.<input>`) after step 1, nothing to localize:
```yaml
id: I.block_is_red
kind: input
layer: input
input: block_is_red
input_index: 18
coupling: {...}        # flipped (amount 1) everywhere vs each other 0/1 input flipped the same way (`effects` + `how`;
                       # null_kind other_binary_inputs_flipped; weak_null when fewer than 5)
sensitivity: {op: flip_input, curve: [...], safe_range: [0, hi],    # value = amount in [0, 1]; 0 = the original network
              safe_range_flipped: [lo, 1], redefines: [...]}         # the safe interval ending at the full flip; names not gated
```
The input must be 0/1 in the state bank (else refused with the list of binary inputs). Input cards need no
step 3 (status.yaml shows "input: read directly by the first layer"), count in steps 4-5, make a group
unit-free like direction and new-unit cards, and are never retired by `subsets`. `group-rulebook` lists an
input card under a member when its dose curve is usable for it or its coupling `drives` it (`input` in the row).
Outcomes the environment defines from the original meaning (e.g. `wrong_bin`) change with a flip: the request
says so (`redefines`, see request.yaml) and leaves them out of `keep`; the dose curve is then made with
`sensitivity --redefines ...`.

## rulebook.yaml (`group-rulebook`)
Per member: explained share by verified cards (val episodes), and each candidate's id, verified flag,
fires/matters when, meaning, push, tags, safe range, usable, held-out. Plus subsets and gaps.
Checks: `reach:<m>`: the largest |change| of the member metric at a **safe** point of any card's dose
curve (every kind of edit measured on the card: scale / bias / shift) is ≥ the member's goal size
(member `goal_size`, else the group's; relative change, or absolute for `change: absolute` members), or a
gap named after the member; the value names the best card, op, dose and change. `editable:<m>` ≥ 1 usable
candidate or a gap; `card:<id>` all three sections or a gap. The verified cards' explained share is under
`info` (information only). `final-eval --group` re-runs every
verified mechanism on test states and test episodes, once per group version (weights + group.yaml),
and writes the test numbers next to the validation numbers into each card and into rulebook.yaml.

Gaps: `armedit gap --task ... --workspace W --unit <member or candidate> --reason "..."` writes to the run's
gaps; for group gaps write `groups/<g>/gaps.yaml` entries `{unit: <member or candidate id>, reason: ...}`.

**Failure modes**: `armedit verdict --group G --cand <id> --kind failure_mode --reason "..." [--member M]` closes a
unit candidate whose switch-off moves the member only by breaking the task (success falls). It writes a gaps.yaml
entry `{unit, kind: failure_mode, reason, localize_evidence}` (the candidate's localize effects and return_frac
when off in scope) and a `verdict` block on the card. It counts as done in the step 3-5 checkpoints and in
`card:<id>` here, without mechanism / coupling / sensitivity; rulebook.yaml lists these under `failure_modes`
(units whose switch-off moves the member only by breaking the task), separate from `gaps`, and marks the
candidate's row `verdict: failure_mode`.

## request.yaml (step 6)
```yaml
request: "place blocks ~3 cm toward the top-left corner of their bin"
change:
  - {member: red_release_x, direction: increase, size: 0.03}    # absolute members: size in metres
  - {member: red_release_y, direction: decrease, size: 0.03}
  - {member: blue_release_x, direction: increase, size: 0.03}
  - {member: blue_release_y, direction: decrease, size: 0.03}
keep: [success, wrong_bin, dropped]   # members/neighbors that must stay within tolerance
# redefines: [wrong_bin, return]      # optional: outcomes (and/or the return) the request itself says change meaning
```
`redefines` (optional) lists outcome names and/or `return` that the request says change meaning, e.g. a color
swap that the environment still scores as `wrong_bin`. The safety gate skips exactly those. Every other bad
outcome stays gated, and plan-check / edit-check show each as `redefined:<name>` (information). A name may not
also be in `keep`, and must be a known outcome. The dose curves the plan uses must have been made with the same
names (`sensitivity --redefines a,b`, recorded as `sensitivity.redefines` on the card). Use it only when the
request text says so, and say it in the report.

## plan.yaml (step 7)
```yaml
ops:
  - {op: shift, layer: L1, card: D.L1.red_x, vector: {file: <the card's direction_file>}, amount: -0.15, gate: n198}
  - {op: shift, layer: L1, card: D.L1.blue_x, vector: {file: <the card's direction_file>}, amount: -0.22, gate: n35}
  - {op: scale_out, layer: L2, unit: 121, output: Wrist_Pitch, scale: 0.8}
  - {op: scale_unit, layer: L1, unit: 12, scale: 0.8}
  - {op: bias, layer: L2, unit: 40, delta: -0.1}
cards: [D.L1.red_x, D.L1.blue_x, L2.n121, L1.n12, L2.n40]   # every op must come from one of these cards (shift ops name theirs)
prediction: {red_release_x: 0.012, blue_release_x: 0.026, success: 0.0, return_frac: 1.0}   # from the dose curves, before running
why: "each color's release point is a direction in L1, gated by a unit that is on only while carrying that color; the other ops only show the format"
```
`plan-check`: each op inside its card's safe range for the same kind of edit (scale / bias / shift, and
the same gate; a gated shift whose `gate_norm` differs from the dose curve's is converted to the curve's
units first, `op_amount_in_curve_units`); ≤ 5 units unless one set; a prediction for every
requested member; for multi-card plans, each card's ops alone and all together on select episodes:
`additive:<m>` fails only when the combined change falls short of the sum of singles (in the requested
direction) by more than `additivity_tol` of the sum, or has the opposite sign; overshooting passes. When
the combined value is off the sum by more than `additivity_tol` either way it is the corrected prediction:
plan-check writes `edits/<name>/plan_check.yaml` (`prediction` as written, `corrected` {member: combined change},
`additivity`, and the hash of plan.yaml it belongs to), and edit-check compares with the corrected value while
plan.yaml is unchanged (`predicted:<m>` shows both); `--approved-by`. `size` counts what the plan touches:
scaled / biased units (≤ 5, more only when they all come from coupled-set cards), units appended by add_unit
(2 per step unit, 1 per ramp), and each shift as "direction (n units touched in the next layer's bias/column)";
each flip_input op under `flips`; shift, add_unit and flip_input ops are not limited by the 5-unit rule (their size
is checked against the card's safe range). A shift op's `gate` may be `"U.<name>"`, a unit added by an add_unit op earlier in the same op list.

## edit_card.yaml (step 8, `edit-check --group --save`)
Request, plan, measured effects on val episodes, every check, `weak_checks`, per-card results. `goal:<m>`
passes at ≥ (1 − `goal_tolerance`) × the requested size in the requested direction (value: measured,
requested_size, direction, tolerance). Random edits: the same ops on random live non-candidate units of
the same layers; shift ops get a random direction of the same length, same amount, gate and gate_norm
(`--random`, default 10). Card checks on val states with the edited weights: each verified `fires_when`
still predicts its candidate (MCC), and ≤ `edit_max_unintended` of states where it applies change outputs
outside the request's targets.
**Weak checks**: `beats_random` with fewer than `min_safe_random` safe random edits, and `cards_hold` with
no card to check, don't fail but get `"weak": true` and a `weak_reason`, and are listed in the output's and
status.yaml's `weak_checks`. Report them as weak, not as passes.

## status.yaml, gates, decisions.md
Every group command writes its checkpoint: `checkpoints.<step>: {passed, checks: {name: {value, need,
ok}}, next}`, plus a history line; also `info` (numbers that don't gate: step 1 scope union, step 2 and
A explained share) and `weak_checks` (step 3 weak MCCs, step 8) where they apply. Steps 3-5 are recomputed from the cards after every card write.
Gates: localize needs 1; subsets needs 2; steps 3-5 and group-rulebook need 2b (design-unit, and coupling / sensitivity of new-unit cards, need 1); final-eval --group
needs A; request-check needs A; plan-check needs 6; edit-check --group needs 7. `--force-reason`
runs anyway and logs the reason in `decisions.md`, along with assumed confirmations and final-eval runs.
A group with no candidates.json whose cards are new units and/or directions has nothing to localize: once step 1
has passed, steps 2 and 2b are written as `{passed: true, not_applicable: true, reason}` (not a forced gate,
nothing in decisions.md); running `localize` later replaces them with real results.

## Thresholds (runs/<task>/thresholds.yaml; the user's decisions)
| Key | Default | Step |
| --- | --- | --- |
| metric_stability | 0.25 | 1 |
| scope_coverage | 0.8 | 1 |
| member_overlap | 0.1 | 1 |
| group_max_scope | 0.6 | 1 (information only now) |
| group_max_members | 4 | 1 |
| localize_min_effect | 0.02 | 2 (relative behaviors) |
| absolute_min_effect_frac | 0.25 | 2, 5 (and the keep tolerance, 4, 5, 8): `change: absolute` behaviors without `min_effect` use this × their goal size |
| localize_min_explained | 0.3 | 2 (information only now) |
| null_margin | 2.0 | 2: a candidate beats its null when \|effect\| > this × null p90 |
| max_candidates | 20 | 2 |
| group_superadditive | 1.5 | 2, 3 (sets) |
| subset_link_min | 2 | 2b |
| subset_max_candidates | 8 | 2b |
| activation_mcc, condition_true_share, condition_false_share, replacement_recovery, max_p | 0.6, 0.7, 0.3, 0.75, 0.01 | 3 |
| min_firing_states | 100 | 3: fewer val firing states → the MCC check is weak |
| unit_min_mcc | 0.9 | 3 (design-unit): the new unit is on (s > 0.5) where the intended condition holds (MCC, val) |
| unit_max_off_target | 0.01 | 3 (design-unit): share of the states where the intended condition is false with s > 0.01 |
| compensation_rise | 0.2 | 4 |
| neighbor_tol | 0.1 | 4, 5, 8: kept behaviors without `tolerance` (relative ones and outcome rates; other `change: absolute` ones use their min_effect) |
| edit_return_frac, edit_max_outcome_rise | 0.9, 0.05 | 5, 8 |
| group_min_explained | 0.6 | A (information only now; `reach` gates) |
| additivity_tol | 0.3 | 7 |
| prediction_tol | 0.5 | 8 |
| goal_tolerance | 0.15 | 8: goal met at ≥ (1 − this) × the requested size |
| min_safe_random | 5 | 8: fewer safe random edits → `beats_random` is weak |
| edit_max_unintended, continuous_change_tol | 0.05, 0.1 | 8 |

## Stacked edits
`edit-check --group G --name N --save` writes `edits/<name>/layer.json` (the edit as self-contained ops, with
the check's verdict); `edit-accept --group G --name N` appends it to `versions/stack.yaml` as a layer over the
base, which is never written to. Every later command runs the active version (the base plus the enabled
layers). Cards keep the version each section was measured on; `status` lists stale cards. Before a new edit
relies on a stale card, re-run its mechanism check, coupling and sensitivity.

`history` lists the layers and versions. To go back, `disable --edit <id>` (one layer), `revert --edit <id>`
(it and every later one) or `checkout --version <v>` (an earlier version; accept nothing new until you check
out the head again). Later layers then become unverified: `verify --edit <id>` re-runs their edit-check on the
new stack. A layer accepted with `--force-reason` over a failed check is unverified from the start.
`merge --out <file>` writes the active version as one weights file plus `<file>.manifest.json`, and refuses
unverified layers unless `--force-reason`.
