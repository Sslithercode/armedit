# What each check proves (and what it doesn't)

Thresholds live in `runs/<task>/thresholds.yaml` (defaults in the armedit package's `armedit/thresholds.yaml`).
They are the user's decisions; propose changes, don't make them silently.

## Neuron rule: "unit U fires when C, and pushes outputs E"
1. **Activation, MCC ≥ 0.6** (val states). C predicts when U is above its firing threshold.
   MCC, not F1: a unit on 95% of the time scores F1 0.97 for the useless condition "always"; MCC
   scores it 0.
2. **Condition test** (val episodes). Switch U off only on steps where C holds: must cause ≥ 70% of
   the damage of switching it off everywhere. Off only where C doesn't hold: ≤ 30%. This is the check
   that makes a rule causal: it shows the rule's "when" is when the unit actually matters. Shares can
   exceed 1 or go slightly negative from episode noise.
3. **Behavioral, drop ≥ 25%, p < 0.01** (paired over val episodes). U matters at all.

Effect E is read from the readout weights for last-layer units. Checking E by switching U off and
watching the outputs is true by construction there (same weights), so it is not counted as evidence.

## Multi-job rule: fires in several situations
Same checks, with C = union of jobs for activation and M (`matters_when`, the jobs that carry damage)
for the condition test. A unit that fires widely but matters narrowly is common; recording both is
more honest than forcing one condition.

## Tonic rule: always on (> 80% of states), strength varies
Activation checks are meaningless for always-on units. Instead: replace U in episodes by its strength
formula. Recovery = (replaced − off) / (baseline − off) ≥ 0.75. (A graded R² was tried first; it was
0.97-0.99 even for on/off units, so it couldn't discriminate.)

## Group rule: units that cover for each other
Joint drop ≥ 25% of baseline, ≥ 1.5x the sum of single drops, p < 0.01 on val episodes.
Sub-additive clusters (joint < sum) are not groups: once one member breaks the episode, removing more
can't break it further.

## Regimes
Readable condition per regime with MCC ≥ 0.6, and running one linear controller per regime (picked by
those conditions) keeps ≥ 85% of the network's return.

## Edits
Target metric changes by the goal; return ≥ 90% of original; bad outcomes up ≤ 5 points; beats random
edits of the same size on non-rule units; side effects (two levels, see editing.md); exact undo.

## What none of these prove
- That the method finds nothing in a network that knows nothing. Run the random-network control
  (same adapter, randomly initialized weights: no rule should pass) before claiming specificity.
- That rules cover everything: report `rulebook` coverage and the gaps.
- That val results generalize: only `final-eval` on untouched test data shows that.
