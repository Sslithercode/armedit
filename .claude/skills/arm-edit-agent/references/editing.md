# Editing a policy

Default: **Part B of SKILL.md** (steps 6-8: request.yaml, plan.yaml, `request-check`,
`plan-check`, `edit-check --group`), which edits through a group rulebook's cards and dose curves.
Formats: `references/behavior-groups.md`. The rest of this file is the older whole-network edit path
(`edit-screen` over a whole-network rulebook); the safety lessons below apply to both.


## 1. Turn the request into a target
"Move the wrist less aggressively" → output `Wrist_Pitch` (a continuous action dimension), direction
`decrease`, metric `absmean_Wrist_Pitch` (default metrics: `mean_<dim>` / `absmean_<dim>`, discrete
`share_<action>`) or an adapter METRICS name such as `arm_effort`.
"Put red blocks in the right bin" → an outcome-level target; find the rules that fire on `block_is_red`
during carry (`holding == 1`) and push the base joint (`Rotation`), then design the edit around them (scale or, if needed, a
`run` experiment with `set`/`formula` ops first to see what change produces the right outcome).
Agree the goal size with the user (default: 20% change).

## 2. Screen
`edit-screen --target <out> --direction decrease --metric <m>` tries each verified last-layer rule unit
that pushes the target against the request, alone, at scales 0.8 and 0.6 (select episodes 0-19).
Read `safe` first. Expect some of the most important units to be unsafe: a unit that carries the only
strong signal for an action can't be weakened without the action losing every close decision.

## 3. Combine and confirm
Combine the best safe single edits (≤ 5 units, smallest change that reaches the goal), then
`edit-check --ops '<json>' --target ... --goal 0.2 --save --name <name>`. It reports:
- target change vs goal, return fraction, outcome changes (val episodes 100-129)
- random edits of the same size on non-rule units: does the rule-guided edit beat every safe one?
  If not, the rules didn't help; say so.
- side effects, two levels on the val states:
  1. description preserved: each rule's condition still predicts its unit, its push signs unchanged
  2. behavior preserved where each rule applies: ≤ 5% unintended action changes on that rule's states
- `untouched_rules`: rules whose situations changed on < 1% of states (e.g. "grasp behavior
  unchanged"). This is often the clearest side-effect evidence to report.
- exact undo

Caveat to report honestly: weakening a weight that pushes the target up can only move actions away
from the target, so level 2 can't fail for that edit type. Then the evidence is where the changes land
and the episode outcomes (e.g. a slower carry, more timeouts).

## 4. Report
Before/after for the target and return, outcome changes, random-edit comparison, side effects, where
behavior changed, and the undo check. Note any importance shifts as information, not breakage.

## Safety margins
Record, per rule unit you tried, the smallest scale that was unsafe. On a real robot, test every edit in
simulation first and keep scales well inside the safe range.
