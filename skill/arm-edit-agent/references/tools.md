# Tools reference

All commands: `armedit <command> --task so100/sort --workspace W` (`armedit tasks --workspace W` lists the
task names; `armedit <command> --help` lists a command's options). `runs/<task>/`
below is the task's run directory: `W/runs/<robot>/<task>/`.
Each prints a compact JSON result, saves it in full to `runs/<task>/results/<command>-<target>.json`,
and appends one line to `runs/<task>/log.jsonl`. Episode results are cached in
`runs/<task>/cache.sqlite` by (weights, code, intervention, edit, seed, group behaviors): repeating anything
is free. "Code" is a hash of the task file, the project modules it imports (e.g. the environment) and the
skill modules that run episodes, so editing a metric or the environment never serves stale results.
Episodes run on a pool of worker processes (one pool map per batch of specs); if a worker dies (killed, out of
memory, a crash in the simulator), the command fails with `BrokenProcessPool` instead of waiting forever.

Units are written `L<layer>.n<index>`, e.g. `L2.n30`. L1 is the first hidden layer.

## Contents
- Behavior-group workflow commands (the default; SKILL.md)
- setup, survey, profile
- check-rule, split-jobs, groups / check-group, trace, probe, regimes
- run (intervention specs)
- gap, rulebook, final-eval
- edit-screen, edit-check, edit-undo (edit ops)
- Seeds
- Behavior-group workflow commands
- add_unit (a new neuron) and design-unit

## setup
Loads the task and model, runs baseline episodes, builds the state bank (train/val/test states),
and measures null baselines per hidden layer. Options: `--no-bank`, `--null-units N` (default 10),
`--extra-val-episodes N` (default 0: record N more episodes' states, seeds `val_extra`, into
`bank/val_extra.npz` for rare units' MCC checks; on an existing bank only this top-up runs; never the test split).
Read: `model` (sizes, activation, action type), `baseline_*_rollouts` (return, outcomes, action
usage, task metrics), `null_baselines.<layer>`:
- `random_unit_rollout_drop` {mean, p90, max}: return lost when a random live unit is switched off
- `random_unit_score`, `random_direction_score` [mean, p95]: state-level effect of random interventions
- `top2_gap` (discrete): how close the best two actions' scores are; small gaps make flip rates meaningless
- `live_units`, `dead_units`

## survey
Switches off every live unit of a layer (default the last hidden layer; `--layer L1|L2|all`) in the
screen episodes. Options `--top N`, `--max-units N` (if a layer has more live units, only the top N by
state-level score are rolled out). Writes `runs/<task>/survey.json` (used by `rulebook` coverage).
Read: per unit `drop`, `off_return`, `active_frac`, outcome rates, `damaging`; per layer `damaging`
count, `damage_share_top10` (how concentrated), `state_score_vs_damage_rank_corr` (how well the cheap
state-level score predicts real damage; low means you need rollouts, as the survey does).

## profile --unit L2.n30
State-level, seconds. Fields:
- `fire_threshold`, `fires_frac_train/val`, `tonic` (fires on > 80% of states)
- `state_shift_when_firing`: how the named variables differ when it fires (in std units)
- `suggested_fires_when` with `mcc_train`, `mcc_val` (greedy fit of up to 3 comparisons)
- `suggested_strength` (tonic only): formula over the 3 most predictive variables
- `readout_push` (last hidden layer only): its push on each output at its typical level. Discrete:
  relative to the mean over actions. Continuous: on the raw output before tanh.
- `switch_off_effect_when_firing` / `_when_silent`: action change when it's switched off. Discrete:
  regret (score lost by the original network's own judgment) and flip rate. Continuous: mean |change|
  per action dimension and the mean signed change
- `action_changes_when_firing` (discrete): which action replaces which
- `jobs_hint`: best cluster count of its firing states and silhouette (≥ 0.25 suggests several jobs)
- `survey`: its survey row, if any

## check-rule --unit U (--fires-when C [--matters-when M] | --tonic --strength F) [--meaning TEXT] [--save]
Verifies on val states and val episodes. Result fields:
- `behavioral`: baseline, off, drop, drop_frac, p, outcomes when off
- `activation.mcc` (neuron / multi-job): how well the condition predicts firing
- `condition`: true_share (off only where M or C holds), false_share (off only elsewhere),
  steps_condition_true
- `replacement.recovery` (tonic): share of the damage recovered when the unit is replaced by F
- `effect`, `push`: outputs it pushes (sign), from the readout
- `passed`, `failed`
`--save` writes the rule whether or not it passed (so failures stay visible); re-saving the same unit
replaces its rule and keeps its ID. Kind is set automatically: tonic, multi_job (if `--matters-when`
or an `or` condition), else neuron.

## split-jobs --unit U
Clusters the states where U fires, fits one condition per cluster ("job"), and measures each job's
share of the damage in episodes. Returns `jobs` [{fires_when, share_of_firing, damage_share, matters}],
`fires_when` (union of all jobs), `fires_mcc_val`, `matters_when` (union of jobs with damage_share ≥
0.1), and the check-rule command to run next. `k: 1` means the firing states don't form clusters.

## groups --layer L [--min-corr 0.8]  /  check-group --layer L --units a,b,c [--meaning T] [--save]
`groups` clusters units whose activations correlate, switches each cluster off together on screen
episodes, and marks `candidate` when the joint drop is large and ≥ 1.5x the sum of single drops.
`check-group` re-tests one on val episodes (p-value), reports what the group's mean activation
correlates with (`encodes`), and `--save` adds a group rule if it passes.

## trace --unit U
For a unit in layer ≥ 2: the earlier-layer units that raise it most when it fires (`gain` = weight x
activation difference), each driver's `role` (excites, or inhibits so the unit fires when it goes
quiet), how often zeroing the driver switches U off, how often setting the driver alone switches U on,
pair kinds (AND / OR / additive), and how much of U's input the top drivers carry. Inputs spread over
many drivers mean no compact circuit.

## probe --variable V [--layer input|L1|L2] [--scope C] [--keep-fixed A,B] [--min-r2 0.9] [--group G --member M --cand D.<name> --meaning T --save]
Probe (linear readout) score for V vs the best single neuron, whether it's `stored_as_direction`, the
effect of removing its encoding direction vs random directions (`used_beyond_random`; `null_kind`: random dense
directions on hidden layers, single input dimensions on `--layer input`, since a dense mix of raw inputs is no fair
null), and the action
change when V is pushed +1 std along it (`steer_plus_1sd`). Saves the direction as a `run` spec file.
`--layer input` probes the raw observation. `--scope` fits and tests only on states where a condition holds.
Also saves a **shift vector** (`shift_vector_file`): each unit's change per +1 of V with the `--keep-fixed`
variables held fixed (partial regression), kept only for units those variables determine with R² ≥ `--min-r2`;
`shift_vector_top` lists the biggest, with R² and whether they were kept. `--save` with `--group/--member/--cand`
writes a direction card (see references/behavior-groups.md).
At `--layer input`, pass in `--keep-fixed` every input that isn't algebraically tied to V. Tied inputs are other
encodings of the same quantity (e.g. a relative position and the absolute positions it is computed from) and must
stay free so they move with V; any other input left free that merely correlates with V through the policy's own
behavior leaks into the shift vector, even at R² ≥ 0.9, and the shift then moves quantities V doesn't determine.
Read `shift_vector_top`: every kept input should be one that V (with the fixed variables) determines by definition.
`--keep-fixed` entries may be task variables, input names, or arithmetic of them (`+ - * /`, unary minus,
numbers, parentheses; nothing else is accepted): `--keep-fixed c_rot-q_rot` holds a joint command and its joint
angle together, so both move with V. The result is saved as `results/shift-<layer>-<V>-<hash>.json` (the hash
covers scope, keep-fixed and min-r2, so different settings don't overwrite each other); `--save` reports
`saved: {card, direction_file}`. For a 0/1 variable or condition (e.g. `carry_red`), the best single unit's AUC is
how you find an existing detector to gate on (see design-unit below). `--variable` may be a condition over the
variables (`"carry_red == 1 and grip_to_left_bin < 0.08"`), probed as a 0/1 variable; an unknown name is refused
with the list of variables. `--zero-units nA,nB` sets those units' entries in the shift vector to 0 (other gates a
gated shift must not move; in the hash). When the kept units carry < `probe_kept_min_frac` (10%) of the shift
vector (`kept_norm_frac`), a `hint` says to lower `--min-r2` (`--min-r2 0` on hidden layers).

## regimes [--layer L] [--ks 2,3,4,6] [--save]
Clusters the layer's on/off patterns, fits one linear controller per cluster, and flies the controllers
instead of the network on val episodes. Returns the sweep, the best k, a readable condition per regime
with its MCC, and the return when regimes are picked by those conditions (`share_by_conditions`).
`--save` adds regime rules if the share ≥ `regime_recovery`.

## run --spec JSON|file [--edit OPS] [--seeds screen|select|val_rollouts] [--group G] [--name N]
Any experiment. Returns baseline vs intervened episode stats, the drop, a paired p-value, and the
state-level effect on val states. Spec = a list of ops:

```json
[{"layer": "L2", "op": "zero",    "units": [30, 41]},
 {"layer": "L2", "op": "set",     "units": [30], "value": 2.0},
 {"layer": "L2", "op": "scale",   "units": [30], "factor": 0.5},
 {"layer": "L2", "op": "formula", "units": [87], "formula": "max(0, 2.1 - 9.5*grip_z)"},
 {"layer": "L2", "op": "remove",  "vector": [...], "mean": [...]},
 {"layer": "L2", "op": "shift",   "vector": [...]}]
```
Any op can take `"when": "<condition>"` or `"unless": "<condition>"` to apply only on matching states.
`"layer": "input"` intervenes on the raw observation. `shift` takes the same forms as the `shift` edit op:
`"vector"` as a list, `{"name or nK": coef}` or `{"file": <direction file>}`, plus `"amount"`, `"gate"` (a
unit/input of that layer, by name or index, or `"U.<name>"`: a unit added by an add_unit op in the same run, in
`--spec` or `--edit`) and `"gate_norm"`: so a shift tested with `run` is exactly the edit that
`sensitivity`/`plan-check` will make. `--group G` also reports `group_effects`: the change of every member
and neighbor of that group.
Example, "is n30 needed only while the arm holds a block?":
`run --spec '[{"layer":"L2","op":"zero","units":[30],"when":"holding == 1"}]'`

## gap --unit U --reason TEXT
Records a unit you couldn't explain. Saving a passing rule for that unit later removes the gap.

## rulebook [--show]
Counts by kind, coverage (`unit_coverage`: share of damaging units in a verified rule;
`damage_coverage`: share of their damage), recorded gaps, and `untouched` damaging units (neither
explained nor recorded as gaps: your to-do list).

## final-eval
Re-checks every verified rule, frozen, on the test states and test episodes; writes a `held_out` block
into each rule. Run once, at the end. `final-eval --group G` tests each card once per group version: cards added
after it ran get their held-out test at the next run; a card changed after its test (its op, mechanism, or its
direction file's contents) is reported as `changed_after_held_out` and its earlier result stands.

## Edits
Edit ops:
```json
[{"op": "scale_out",  "layer": "L2", "unit": 195, "output": 2, "scale": 0.6},
 {"op": "scale_unit", "layer": "L2", "unit": 30, "scale": 0.9}]
```
`scale_out` changes one unit's weight into one output (action / action dimension): its push on that
output only, not when it fires. `scale_unit` scales all its outgoing weights. Scales are clamped to
[0.5, 1.5]; at most 5 units per edit.

- `edit-screen --target <output> [--direction decrease|increase] [--metric M] [--scales 0.8,0.6]`:
  candidate units are verified last-layer rule units that push the target against the request; each is
  tried alone at each scale on the select episodes. Returns target_change, return_frac, safe, outcomes,
  and the ops for each.
- `edit-check --ops JSON --target <output> [--direction] [--metric M] [--goal 0.2] [--random 10] [--name N] [--save]`:
  on val episodes: metric change vs goal, safety (return ≥ 90%, bad outcomes up ≤ 5 points), random
  edits of the same size on non-rule units, the two-level side-effect check, exact undo. `--save` writes
  `edits/<name>/policy_edited.pt` and `edit_log.json`.
  Unit ops only (scale_out, scale_unit, bias): add_unit, shift and flip_input ops are refused with a pointer to
  `edit-check --group G --name N` (its random edits move each op to another unit, and those ops have none).
- `edit-undo --name N [--group G]`: restores the original weights from the log and checks they match exactly.
  With `--group`, the group edit `groups/G/edits/N/` (its saved layer, undone against the version it was
  checked on). An accepted layer is refused: turn it off with `disable` / `revert` below.

## Versions (accepted edits as layers)
`edit-check --group G --name N --save` saves the edit as a layer candidate (`layer.json`: self-contained ops,
direction vectors inlined, plus the check's verdict); `edit-accept` appends it to the run's stack
(`versions/stack.yaml`) over the base, which is never written to. A version is the base plus the enabled layers;
every command runs the active version. Layer and version ids take a unique prefix.

| Command | Does |
| --- | --- |
| `history` | base, active version, head, each layer (group/name, request, verdict, enabled, verified_on, unverified), the versions |
| `show --edit E` | one layer: request, verdict, ops, `needs`/`adds` (units), weights it touches (shape before/after, max abs change), direction-file provenance (`matches: false` once the file changed; the layer still replays as accepted) |
| `diff --from V [--to V]` | layers added/removed, weight tensors that differ; `--to` defaults to the active version |
| `enable --edit E` / `disable --edit E` | turn a layer on/off; disable is refused while enabled later layers need a unit it adds |
| `revert --edit E` | disable it and every later layer |
| `checkout --version V` | make a prefix of the stack active; edit-accept, enable, disable and revert wait for `checkout --version <head>` |
| `verify --edit E [--random N]` | re-run the layer's edit-check on the enabled layers below it; on pass it is verified on the active version |
| `merge --out F [--force-reason R]` | write the active version as one weights file F and `F.manifest.json` (base, layers and requests, version, weights hash) |

Disabling or re-enabling a layer marks every later enabled layer **unverified** (its change was checked on
other weights); so is a layer accepted with `--force-reason` over a failed edit-check, and one whose `verify`
failed. `merge` refuses unverified layers until `verify` passes, or with `--force-reason` (recorded in the
manifest, which also marks forced layers and carries on the base's own manifest). A merged file is for deployment; it can't be split back into layers, but it can be a new run's policy.

Metrics: discrete `share_<action>` (share of steps choosing it), continuous `mean_<dim>` /
`absmean_<dim>`, or any name in the task's `metrics`.

## Seeds
| Name | Default | Used by |
| --- | --- | --- |
| train | states from episodes 0-39 | fitting conditions, formulas, clusters |
| val | states from 40-49 | checking rules |
| test | states from 50-59 | final-eval only |
| screen | episodes 0-9 | setup, survey, groups |
| select | episodes 0-19 | edit-screen |
| val_rollouts | episodes 100-129 | check-rule, split-jobs, check-group, regimes, run, edit-check |
| test_rollouts | episodes 1000-1029 | final-eval only |
A task can override any of these with `seeds={"val_rollouts": range(100, 160), ...}`.

## Behavior-group workflow commands
All take `--group <g>` (folder `runs/<task>/groups/<g>/`) and `--force-reason TEXT` (run although the
prerequisite checkpoint hasn't passed; logged). Each writes its checkpoint to `status.yaml` and returns
`passed`, `failed` (check names), `checks` ({value, need, ok}) and `next`; where they apply also `info`
(numbers that don't gate: scope union at step 1, explained share at step 2 and A) and `weak_checks` (checks
that passed only because the comparison was too thin, marked `"weak": true`: report them as weak). Formats:
`references/behavior-groups.md`.

| Command | Step | Options | Seeds |
| --- | --- | --- | --- |
| `group-check` | 1 | `--confirmed-by user\|assumed` | val_rollouts |
| `localize` | 2 | `--layers`, `--top 10`, `--null 12`, `--null-sets 6`, `--min-corr 0.8`, `--max-sets 4`, `--states 1500` | screen |
| `subsets` | 2b | | |
| `check-rule --group G --member M --unit U` | 3 | `--fires-when`, `--matters-when`, `--tonic --strength`, `--meaning`, `--threshold`, `--save`, `--replace` | val, val_rollouts |
| `set-type --member M --cand L1.n3+n7` | 3 | `--fires-when`, `--meaning`, `--save`, `--replace` | val_rollouts |
| `design-unit --name N --spec J --intended C` | 3 (new units; needs step 1 only) | `--member`, `--meaning`, `--save` | train, val states (no rollouts) |
| `coupling --cand C` | 4 | `--null 12`, `--comp-episodes 5`; output: `effects` + `how` (what was done), `effects_off_everywhere` (unit and direction cards), `null_kind`, `neighbor_tolerance` | screen |
| `sensitivity --cand C` | 5 | `--op scale\|bias\|shift\|add_unit\|flip_input`, `--grid` (scale default 1.2,0.9,0.8,0.6,0.4; flip_input default 0,0.25,0.5,0.75,1, values in [0, 1]; bias/shift/add_unit required; add_unit: the action amount, safe range around 0; flip_input: `--cand I.<input>`, the card is made when missing), `--gate U` (shift; reports `gate_typical_activity` and puts it into every op as `gate_norm`), `--outputs Elbow,Wrist_Pitch` (scale); output also `usable_threshold` per member (the null, or min_effect: absolute members default to `absolute_min_effect_frac` x goal size) and `neighbor_tolerance` (with `counts`: a `return` / `outcome: success` neighbor is unsafe only when it drops, a bad outcome only when it rises, others either way) | select |
| `group-rulebook` | A | | val_rollouts |
| `final-eval --group G` | A | once per group version | test, test_rollouts |
| `request-check --name N` | 6 | checks `reach:<member>`: rulebook reach in the requested direction ≥ 85% of the size (a gap doesn't excuse it); output `checks` (every value) and `reach_note`: reach is per member, plan-check checks the members together | val_rollouts |
| `plan-check --name N` | 7 | `--approved-by user\|assumed`; checks `goal:<member>`: prediction in the requested direction, ≥ 85% of the size; `gate_crosstalk:<card>`: a gated shift must not move the plan's other gates (they leak: `probe --zero-units`, or dedicated detector units) | select |
| `edit-check --group G --name N` | 8 | `--random 10`, `--save`; `beats_random` for the first requested member, `beats_random:<member>` for each other one (the same random edits); with several members those are information and `beats_random:joint` decides: it fails when a safe random edit is as good as the edit on every requested member | val_rollouts |
| `edit-accept --name N` | after 8 | | |
| `status` | any | | |
| `verdict --cand C --kind failure_mode --reason ...` | 3-5 | `--member M[,M2]`; closes a unit candidate whose switch-off moves the member only by breaking the task: counts as done in steps 3-5 and in group-rulebook's card checks, listed under `failure_modes` | |
| `gap --group G --unit <member or candidate> --reason ...` | any | | |

Rollouts inside a group measure every member and neighbor metric in every episode (cached by weights,
intervention, edit, seed and the group's behavior definitions). Edit ops may now scale down to ×0.25
and touch up to 8 units (coupled sets); plans are still held to their cards' safe ranges.

Edit ops anywhere (`run --edit`, `edit-check --ops`, plan.yaml) may name the output (`"output": "Jaw"`) or index it.
Edit op kinds (full spec in the armedit package's `armedit/edit.py`; `add_unit`, a new neuron, in its own section below): `scale_out`, `scale_unit` (how strongly a unit pushes),
`bias` (when a unit fires: `{"op":"bias","layer":"L2","unit":30,"delta":-0.2}`), `shift` (move a quantity:
`{"op":"shift","layer":"input|L1|...","vector":[...] | {"name or nK": coef} | {"file": path},"amount":1.0,"gate":null|"name or nK"|"U.<name>","gate_norm":null|g}`
(`"U.<name>"`: a unit added by an add_unit op earlier in the same op list; a step unit's two halves get +/- the shift):
the next layer reads the layer as if its activity were activity + amount·vector; with a gate, only in
proportion to that unit's/input's activity, and with `gate_norm` g (> 0) the amount is divided by g: the
effective shift is (amount / g) · gate activity · vector. `sensitivity --gate U` sets g to the gate's typical
activity when on (mean over train states above its fire threshold; 1.0 for a 0/1 input), so amounts and safe
ranges are in the variable's units while the gate is on, whatever the gate's scale. plan-check converts an op
with a different `gate_norm` to the dose curve's units before the range check; edit-check's random edits
keep the gate and gate_norm; undo is exact either way). On the input layer, units are the task's `inputs` names.
`run --spec` interventions also accept `"layer": "input"`.
Bad-outcome rates in edit and dose-curve results are shown as `{original, edited, change}`; the limit applies to `change`.

## flip_input (swap what a 0/1 input means)
```json
{"op": "flip_input", "input": "block_is_red", "amount": 1, "card": "I.block_is_red"}
```
- **input**: an `inputs` name or index; only a 0/1 input (every value in the state bank, train + val, is 0 or
  1). Any other input is refused with the list of binary inputs, and nothing is applied.
- **amount** a in [0, 1]: the first layer reads the input as x + a(1 − 2x): 0 = no change (weights identical),
  1 = it reads 1 − x (0 and 1 swapped). Weights: with w = W1[:, i] before the op, W1[:, i] ← (1 − 2a)·w,
  b1 ← b1 + a·w. The log stores w and b1 as they were; undo writes them back (`identical` is true).
- Resolved ops carry `"layer": "input"` and the input as an index. It is a weight edit: `run --edit` (not
  `--spec`), plan.yaml, `edit-check --group`. Whole-network `edit-check --ops` refuses it.
  Example: `run --task so100/sort --workspace W --spec '[]' --edit '[{"op":"flip_input","input":"<0/1 input>","amount":1}]'`.
- `sensitivity --cand I.<input> --op flip_input` (default grid 0,0.25,0.5,0.75,1) makes the input card when
  missing; `coupling --cand I.<input>` flips it (amount 1) everywhere vs each other 0/1 input flipped the same
  way (`null_kind: other_binary_inputs_flipped`; `weak_null` when there are fewer than 5). Both need step 1 only.
- Intermediate amounts make the first layer read the input as ~0.5, a value the network never saw, and they
  can be unsafe while the full flip is safe. Besides `safe_range` (walking up from 0), sensitivity records
  `safe_range_flipped`: the safe interval that ends at amount 1, walking down from it (only when 1 is safe and
  the interval differs).
- `plan-check`: the amount inside the card's flip_input `safe_range` or `safe_range_flipped`; `size` lists it
  under `flips` (no hidden unit touched). `edit-check`'s random edits flip the other 0/1 inputs (not in the plan) by the same amount;
  with fewer than 5 of them `beats_random` is weak, with that reason.
- Outcomes the environment defines from the input's original meaning (e.g. `wrong_bin`) change with a flip;
  the request says so and leaves them out of `keep`: request.yaml `redefines: [wrong_bin, return]` and
  `sensitivity --redefines wrong_bin,return` (below).

## redefines (outcomes the request changes on purpose)
- `sensitivity ... --redefines a,b`: comma list of outcome names and/or `return`. The dose curve's `safe` (and
  so `safe_range`, `usable_for` and group-rulebook's reach) skips exactly these. Return and every other bad
  outcome stay gated. The result and the card record `redefines`. An unknown name (not seen in the baseline or
  the curve, not in a classic adapter's optional `OUTCOMES`, not a group `outcome:` metric) is refused.
- request.yaml `redefines: [...]`: request-check refuses a name also in `keep`, or an unknown one.
- plan-check:
  - `op<i>:...:redefines` fails when the card's dose curve skipped a name the request doesn't list.
  - `redefined:<name>`: the value at the planned dose (from the curve; information, ok).
- edit-check:
  - `safe` skips the request's redefined names. Its value lists them, and `bad_outcomes` still shows every
    outcome's change.
  - `redefined:<name>` gives `{original, edited, change}` (`return_frac` for `return`) as information, ok.
  - Random edits are judged safe by the same rule.
- Only when the request text says those outcomes change meaning; the report says which names were redefined.

## add_unit (a new neuron) and design-unit
```json
{"op": "add_unit", "layer": "L1", "name": "lift_mid", "card": "U.lift_mid",
 "detector": {"terms": {"grip_y": 1.0}, "bias": -0.02, "shape": "step", "sharpness": 100, "gate": "holding"},
 "action": {"shift": {"vector": {"file": "groups/<g>/directions/D.L1.grip_z.json"}}},
 "amount": 0.02}
```
- **detector** reads only the layer below: raw inputs for L1 (`inputs` names or indices), L(n-1) units for
  Ln (`"n12"`, or `"U.<name>"` for a unit added earlier). z = terms · below + bias. `gate` (optional, a unit
  of the layer below that is exactly 0 or 1: a 0/1 input or a step `U.<name>`) adds M·(gate − 1), M =
  `gate_strength` (default 1e3 · (1 + Σ|w| + |b|)), so the unit is off whenever the gate is 0.
- **shape** `step` (default; needs `sharpness` k): two units relu(k z) and relu(k z − 1), read with +1 and −1,
  so the effective activity s = clip(k z, 0, 1) (fully on once z ≥ 1/k). `ramp`: one unit, s = relu(z).
- **action** `{"push": {"<action name or index>": coef}}` (new unit in the last hidden layer only): the raw
  outputs change by amount · s · push. `{"shift": {"vector": [...] | {"file": ...} | {"nK": coef}}}`: a
  direction of the unit's OWN layer (a probe direction made at that layer; another layer's vector is
  refused); the next layer reads the layer as if its activity were activity + amount · s · vector.
- The producing Linear gets new rows and the reading Linear new columns, appended at the end (existing
  indices unchanged, old weights copied exactly). Undo restores the original shapes and weights bit for
  bit; saved policies keep the added units' names (`U.<name>` stays resolvable after `edit-accept`).
- In `run`, an add_unit op may go in `--edit` or in `--spec` (it is moved to the edits).

`design-unit --group G --name N --spec <op json or file> --intended "<condition>" [--member M] [--meaning T] [--save]`
applies the op with amount 0 on the train and val states (zero rollouts). Units the detector reads (`U.x`)
are added first from their cards. Output:
- `train`, `val`: `states`, `intended_share`, `share_on` (s > 0.5), `mcc` (on vs intended), `off_target`
  (share of the states where the intended condition is false with s > 0.01), `on_target` (share of intended
  states with s > 0.5), `transition_share` (0.01 < s < 0.99), `mean_s_when_intended`
- `structure`: what the detector reads (`reads` with weights, `bias`, `gate_strength`), `existing_weights_unchanged`,
  `appended` (unit indices and signs), `gate_values_not_0_or_1`
- `silent_check`: on val states with the unit at its default amount, `max_output_change_where_silent` (0: a
  silent unit changes nothing) and `mean_output_change_where_on`
- `checks`: `mcc` ≥ `unit_min_mcc`, `off_target` ≤ `unit_max_off_target` (val), `reads_layer_below`, `gate_binary`
`--save` writes `cards/U.<name>.yaml` (kind `new_unit`; see references/behavior-groups.md).
**Reuse before adding:** design-unit first computes, for every unit of the new unit's layer, the AUC of
its activity for the `--intended` condition, over the whole train bank, within each member scope of the group,
within the detector's own `gate` (`gate: holding` → within `holding == 1`; a `U.<name>` gate → within its
intended condition), and within `--reuse-scope C` if given. If a unit that fires ON reaches `existing_detector_auc` (0.95) in any of
these, it refuses: `n35 already detects carry_blue == 1 within holding == 1 (AUC 0.969): gate on n35 (--gate n35)`.
`--force-reason` overrides it (logged to decisions.md; report it). Units that detect the condition by being OFF
are listed under `anti_detectors` for information only: a gate can't be inverted. The card records
`existing_detectors_checked`.
`sensitivity --op shift --gate U.<name>` adds the group's `U.<name>` card first (its own action at amount 0) and
gates the shift on it; an unknown name lists the available `U.` cards.
`coupling --cand U.N` adds the unit at its default amount (nulls: same detector, random action vectors of the
same norm; a pure detector, amount 0, changes nothing downstream: recorded `not_applicable`, it needs no coupling); `sensitivity --cand U.N --op add_unit --grid a,b,c` doses the amount; both need step 1 only.
