# Whole-network mode (the original loop)

Use only when the user wants the whole network audited, not a behavior. It is slow and unbounded;
the behavior-group workflow in SKILL.md is the default. Rules land in `runs/<task>/rulebook.yaml`.

## The loop

### Phase 1: set up and calibrate
Run `setup`. Read three things before going further:
1. **Does the policy do what the description says?** Look at returns, outcomes, action usage. If it
   doesn't, stop and tell the user: rules about a policy that doesn't match its description mislead.
2. **The null baselines.** How much damage does switching off a *random* unit do? How big an action
   change does removing a *random* direction cause? Every later number must be compared with these:
   a "large" effect that random interventions also produce means nothing.
3. **Dead units.** Many ReLU units never fire; ignore them.

Start `notes.md` with what you learned.

### Phase 2: survey
`survey` the last hidden layer first (it feeds the output directly, so effects are easiest to read),
then earlier layers if coverage needs it. The survey marks units "damaging" (return falls below
`SUCCESS_RETURN`, or drops ≥ 25%). Compare the top drops with the null baseline's p90/max: units
inside the random range are not worth explaining one by one.

### Phase 3: explain units, one at a time (the core)
For each damaging unit, in order of damage:
1. `profile` it. Read when it fires (`state_shift_when_firing`, `suggested_fires_when`), what it
   pushes (`readout_push`), and the difference between switching it off when firing vs when silent.
2. Form a hypothesis **in the description's vocabulary**. The suggested condition is a starting point;
   your own reading is often better ("closing in on the block" may be
   `holding == 0 and grip_block_dist < 0.03`).
3. `check-rule`. If it passes, re-run with `--save --meaning "<plain-language reading>"`.
4. If it fails, the failure tells you what to try next:

| Failure | What it means | Try next |
| --- | --- | --- |
| `activation_mcc` low | the condition doesn't describe when it fires | a different or richer condition; `profile`'s state shifts; add a variable |
| `condition`, true share low | the unit matters in places the condition misses | `split-jobs`: it may fire in several situations |
| `condition`, false share high | the condition is too narrow or misses a job | `split-jobs`; widen the condition |
| fires on > 80% of states | it's tonic: always on, strength varies | `check-rule --tonic --strength "<suggested formula>"` |
| `behavioral` (damage too small) | not important alone | stop on this unit, or check it with correlated units: `groups` |
| damage only when off everywhere; no condition captures it | errors compound over the episode | record a `gap` with the evidence |

5. Write one line in `notes.md` per unit: hypothesis, result, verdict. Spend at most ~4 checks on a
   unit; then save the best rule or record a `gap`. Unexplained-but-documented beats forced.

### Phase 4: structure (only when it helps)
- `groups` when single units look unimportant but you suspect shared work, or in an early layer.
- `probe` to see whether a description variable is stored as a direction and used.
- `trace` to explain *why* a rule's unit fires when it does (excitation vs released inhibition).
- `regimes` for a compact summary of the controller (often one regime per phase: reach, grasp, carry, release) (and as a readable fallback when single units
  are too distributed).

### Phase 5: stop
Stop when `rulebook` coverage reaches ≥ 80% of damaging units, or the last three units added
little, or the budget the user gave runs out. Then run `final-eval` once. Don't revise rules after
seeing test results; report them as they are.

### Phase 6: edits (when the user asks for a behavior change)
Read `references/editing.md` first. In short: `edit-screen --target <action> --direction decrease
--metric <metric>` ranks single-unit edits through rule units; combine the safe ones (≤ 5 units);
`edit-check --ops '<json>' --goal 0.2 --save --name <name>`; report target change, safety, comparison
with random edits, side effects and where the behavior changed; `edit-undo` proves reversibility.

