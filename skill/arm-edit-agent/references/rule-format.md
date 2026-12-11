# Rule kinds and the rulebook format

`runs/<task>/rulebook.yaml` is a list of rules. IDs are stable: they're tied to the units a rule covers.
Failed checks are kept (`verified.passed: false`) so nothing disappears silently.

| Kind | Units | When | Effect |
| --- | --- | --- | --- |
| neuron | one unit | `fires_when` | `effect` signs + `push` sizes per output |
| multi_job | one unit | `fires_when` (all jobs), `matters_when` (jobs with damage) | same |
| tonic | one unit, on > 80% of states | `always`; `strength` formula | same |
| group | several units of a layer | what their mean activation tracks | what changes when all are off |
| regime | a cluster of on/off patterns | `fires_when` | its own linear controller |

```yaml
- id: R1
  kind: neuron
  units: {layer: L2, basis: [n121]}
  fires_when: holding == 1 and block_is_red == 1 and grip_dx_bin < -0.05
  meaning: carrying a red block and still right of the left bin -> swing the base left
  fire_threshold: 0.1976
  effect: {Rotation: '+'}
  push: {Rotation: 0.41, Elbow: -0.05}
  verified:
    passed: true
    failed: []
    behavioral: {baseline: 0.98, off: 0.62, drop: 0.36, drop_frac: 0.367, p: 0.0021}
    activation: {mcc: 0.81}
    condition: {true_share: 0.94, false_share: 0.06}
  held_out: {passed: true, ...}        # added by final-eval

- id: R7
  kind: tonic
  units: {layer: L2, basis: [n87]}
  fires_when: always
  strength: max(0, 2.104 -9.512*grip_z +0.830*holding)
  ...

- id: R13
  kind: multi_job
  fires_when: (holding == 0 and grip_block_dist < 0.03) or (holding == 1 and grip_z > 0.12)
  matters_when: holding == 0 and grip_block_dist < 0.03
  ...
```
(The numbers are illustrative.)

Write `meaning` in the description's language. It's what the user reads; the condition is what
the tools check.
