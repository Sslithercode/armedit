# Pitfalls

Each of these looked reasonable and was wrong at some point while the skill was being built. The
original stories, with their numbers, are in `studies/lunar_skill_dev/PITFALLS_LUNAR.md`. The general
lesson is the first one.

## General

**1. Uncalibrated metrics.** A metric can look fine and measure nothing. Before trusting a number, ask:
what does a random unit or a random direction score on it?
- *Flip rate* (how often the chosen action changes) on a discrete policy: when the top two action scores
  are nearly tied, any nudge flips meaningless near-ties, so single neurons and random directions both
  "change" a large share of actions. Use regret, episode returns and outcomes.
- *F1 for conditions* rewards "always" for units that are almost always on. Use MCC.
- *Graded R² for always-on units* is high even for on/off units. Use the replacement test.
- *Effect check at the last layer*: switching a unit off moves the outputs exactly by its readout
  weights, so "it pushes the Jaw output" is true by construction there. Not evidence.

**2. Circular baselines.** "Worse than 95% of random neurons" when the random pool contains the
candidates. Use absolute thresholds plus null distributions from units you are not testing.

**3. Mean ablation of ReLU units.** Setting a mostly-silent unit (one that fires only while the jaw
closes, say) to its average injects a signal everywhere it should be 0, and can make a harmless unit look
like the cause of dropped blocks. For ReLU, off = 0.

**4. Damage without a condition test.** Robot policies are often fragile: switching off a random live
unit can also cost grasps or send blocks to the wrong bin. Large damage alone doesn't show what a unit
does or when; the condition test (off only where the rule says it matters vs only elsewhere) does.

**5. Cheap rankings miss units.** A state-level score (action change on saved states) agrees with real
episode damage only partly; it misses units whose small errors snowball over an episode (a gripper that
arrives 5 mm off misses the grasp). That is why localize and the survey roll candidates out.

**6. Importance ≠ editability.** The best-understood unit is often the one that can't be moved: when it
carries the only strong signal for an output (the one that closes the jaw, say), weakening it a little
breaks every episode. A graded, less important unit or a direction is often the safe handle. The dose
curve decides, not the effect size.

**7. Side effects vs importance shifts.** After a successful edit, many cards may "fail" a full re-check
while every one is still true (same firing, same pushes): what changed is how much the other units
matter, because the arm now moves differently (e.g. carries the block on a new path). Check descriptions
and behavior where each card applies; report importance shifts as information.

**8. "Stored" is not "used".** A probe can read a variable (gripper height, block color) almost perfectly
from a layer while removing that direction hurts no more than a random direction. Decodability says
nothing about use; `used_beyond_random` does.

**9. Several jobs, one that matters.** A unit can fire in 2-4 situations (reaching, carrying, homing) and
matter in only one. Splitting into jobs and recording `matters_when` rescues such units.

**10. Seeds stay apart.** Choosing an edit and confirming it on the same episodes overfits to those
episodes. Localize on screen, check on val, choose on select, confirm on val; test once, at the end.

**11. Gaps are results.** A rulebook that lists what it couldn't explain (a member with no unit
candidates, a card that never reached its goal safely) beats one that forces rules.

## Specific to robot arms

**12. A quantity encoded in several inputs must be shifted in all of them.** An arm's position reaches
the network as joint angles (`q_rot`, ...), joint commands (`c_rot`, ...) and the gripper's xyz
(`grip_x`, ...), and often again as distances to the block or bin. Shifting only one encoding sends
contradictory signals: the network partly follows, partly corrects, and the measured effect is small or
erratic. Probe the quantity with `--keep-fixed` for what should stay put, read `shift_vector_top`, and
shift along the whole vector.

## Don't over-apply
- Discrete policies (DQN) can have near-tied action scores; continuous policies don't have argmax
  flips: measure how far actions move instead.
- Dead units are common in ReLU nets, but the share varies by network.
- Some nets keep a behavior in single units, others spread it over many units; that's why `trace`,
  `groups`, coupled sets and direction cards exist.
- With small effects (a robust policy where a random unit costs little), use more val episodes
  (the task's `seeds`) and lean on the condition test.
