# armedit method fixes (before plan 2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix the checks that passed when they should have failed, and the tool gaps that stopped a fresh agent
from redoing the "top-left corner" sort edit, so the method reports honestly and the agent can find the edit.

**Architecture:** Small, targeted changes in `armedit.workflow` (edit-check, plan-check, request-check, group
rulebook), `armedit.analysis.probe` and `armedit.ops.inspect.cmd_probe`, plus skill guidance. These are
deliberate changes to check verdicts (approved by the user on 2026-12-11), not refactors: every other output
stays identical.

**Tech Stack:** Python, numpy, pytest, uv.

**Spec:** `docs/superpowers/specs/2026-12-10-armedit-library-design.md` (the method itself is unchanged except
where this plan says so).

**Evidence (fresh-agent run, 2026-12-11):** request "place blocks ~3 cm toward the top-left corner of their bin";
the agent reached blue +2.84/−3.85 cm, red −0.46/−1.90 cm. Its edit card shows `beats_random` ok although the edit
(−0.0046) is worse than the best safe random edit (0.0174); the rulebook's reach check passed `red_release_y` on a
move the wrong way; plan-check passed a predicted red_x change of −0.0027 for an "increase" request;
`undo_exact` reports value null; `sensitivity --gate U.<name>` fails with "unknown unit"; probe `--keep-fixed`
takes only task variables, so "joint commands move with joint angles" (hold `c_j − q_j` fixed) can't be
expressed; probe results with different scopes overwrite each other. The original successful edit gated its
shifts on existing L1 units that detect "carrying red" / "carrying blue" (found with a probe of the binary
variable); the agent never looked for such units and built new ones instead.

## Global Constraints

- uv only; tests with `uv run python -m pytest` (never bare `uv run pytest`); never two pytest processes at once.
- Branch `fix/method-checks` from `main`; commit per task; never push.
- `tests/golden/` is never edited. Golden comparisons may differ ONLY in the fields this plan names:
  `checks.undo_exact.value` (null → true). Any other golden difference: stop and report.
- Every command's name, params and defaults are unchanged; new params are optional with defaults that keep
  today's behaviour.
- Thresholds stay in `thresholds.yaml`; no new magic numbers in code (the plan-check goal check uses the existing
  edit-check `goal_tol`/tolerance it already reports, 0.15).

## Review Focus

1. A request in a direction no card can reach safely (but the opposite direction can) → request-check fails
   naming the member and the reachable direction, before any plan is written. (Task 1)
2. A plan whose prediction for a requested member is opposite to the request, or short of the goal → plan-check
   fails with a message telling the agent to re-plan or report the largest safe change. (Task 1)
3. Edit-check with few safe random edits where the edit loses to one of them → `beats_random` fails (not weak-ok);
   with no safe random edit at all → stays weak-ok (golden lower_release unchanged). (Task 1)
4. A `--keep-fixed` entry that is an expression of inputs (`c_rot-q_rot`) or a bad expression (`os.system(1)`,
   unknown name) → used, or refused with a clear error; no `eval` of arbitrary code. (Task 2)
5. Two probes of the same variable with different scopes → two result files, neither overwritten. (Task 2)

---

### Task 1: Checks that passed when they should fail

**Files:**
- Modify: `src/armedit/workflow.py` (edit-check `beats_random` ~2244-2253 and `undo_exact` ~2300; plan-check
  ~2055-2094; `group_rulebook` reach ~1670-1690 and `_reach` ~1747; `request_check` ~1900)
- Modify: `tests/test_equivalence.py` (the lower_release comparison: allow exactly `checks.undo_exact.value`)
- Test: `tests/test_method_fixes.py`

**Interfaces:**
- edit-check `beats_random`: `ok = best_safe is None or edit > best_safe`; still `weak` when fewer than
  `min_safe_random` were safe. So a weak check fails when a safe random edit beat the edit; with no safe random
  edit it stays weak-ok.
- edit-check `undo_exact`: `value` is the boolean result, `ok` the same boolean.
- `_reach(cs, mn)` returns `{"increase": best_or_None, "decrease": best_or_None, ...}` (largest safe positive and
  largest safe negative change, each with card/op/gate/dose/change), keeping today's overall best fields
  (`card`, `op`, `gate`, `dose`, `change`, `change_abs`) for compatibility. The group-rulebook checkpoint is
  unchanged (either direction ≥ goal, or a gap); the rulebook records both directions under `members.<m>.reach`.
- request-check: new check `reach:<member>` for every requested change: the rulebook's reach in the requested
  direction is ≥ `(1 − 0.15) × size` (the same tolerance edit-check uses for the goal), or the member is a recorded
  gap (then it passes with `passes_as_recorded_gap`). Failing message names the reachable size in that direction
  and the opposite one. Rulebooks without the per-direction field (older runs) fall back to the old
  `change` sign.
- plan-check: new check `goal:<member>` for every requested change: the prediction (the corrected one when a
  combined run was recorded) is in the requested direction and ≥ `(1 − 0.15) × size`. Fail text: "the plan
  can't reach the goal: re-plan from the dose curves, or tell the user the largest safe change (<value>)".

- [ ] **Step 1: Write failing tests** (unit-level, building small status/card/rulebook dicts or calling the check
  helpers; refactor the check computations into small pure helpers if needed — e.g. `beats_random_check(edit,
  best_safe, n_safe, min_safe)`, `goal_check(pred, direction, size, tol)` — and test those):
  `test_beats_random_weak_but_beaten_fails` (edit −0.0046, best 0.0174, 3 safe of 10 → ok False, weak True),
  `test_beats_random_no_safe_stays_ok` (best None, 0 safe → ok True, weak True),
  `test_undo_exact_value_is_bool`,
  `test_reach_per_direction` (curve rows +0.02 safe, −0.035 safe → increase 0.02, decrease −0.035),
  `test_request_check_wrong_direction_fails` (increase requested, only decrease reachable → fail, message names
  both), `test_request_check_gap_passes`,
  `test_plan_check_opposite_prediction_fails` (−0.0027 for increase 0.03 → fail),
  `test_plan_check_short_prediction_fails` (0.0213 for increase 0.03 → fail), `test_plan_check_goal_met_passes`.
- [ ] **Step 2: Run** `uv run python -m pytest tests/test_method_fixes.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.** Then update the lower_release golden comparison to ignore exactly
  `checks.undo_exact.value` (with a comment pointing at this plan).
- [ ] **Step 4: Run** the new tests and the full suite once. Expected: PASS; goldens exact except that one field.
  Existing tests that assumed the old verdicts: update them only where the old verdict was the bug named here,
  and list each in the report.
- [ ] **Step 5: Commit** `fix: checks fail on wrong-direction reach, short plans and beaten random edits`.

### Task 2: Probe and sensitivity gaps

**Files:**
- Modify: `src/armedit/analysis.py` (`probe`), `src/armedit/ops/inspect.py` (`cmd_probe`), `src/armedit/workflow.py`
  (`_unit_index` / sensitivity gate handling; held-out probe at ~1838), `src/armedit/conditions.py` or a new
  `src/armedit/expressions.py`
- Test: `tests/test_probe_tools.py`

**Interfaces:**
- `expressions.compile_expr(text: str, names: list[str]) -> Callable[[np.ndarray-obs], np.ndarray]`: arithmetic
  over task variables and INPUTS names (`+ - * /`, unary minus, numbers, parentheses) parsed with `ast`; anything
  else (calls, attributes, subscripts, unknown names) raises `ValueError` naming the offending part.
- probe `keep_fixed` entries may be a task variable name (as today), an INPUTS name, or such an expression
  (`c_rot-q_rot`). Recorded in the result and the saved direction card verbatim; the held-out re-probe
  (workflow ~1838) accepts the same.
- `cmd_probe` result file name: `results/shift-<layer>-<variable>-<8-hex sha1 of (scope, keep_fixed, min_r2)>.json`
  (no more silent overwrites); `--save` output gains `"saved": {"card": "<id>", "direction_file":
  "<workspace-relative path>"}`.
- **Reuse before adding (user's rule, 2026-12-11).** `design-unit` first probes its detector condition's
  binary situation at the unit's layer (the same single-unit AUC `probe` reports for a binary variable/condition)
  and lists existing units with AUC ≥ `existing_detector_auc` (new key in `thresholds.yaml`, 0.95). If any exists
  it refuses, naming the best (`"n198 already detects carry_red (AUC 0.998): gate on n198 (--gate n198)"`),
  unless `--force-reason` is given (logged to decisions.md, like the checkpoint gates). Otherwise it builds the
  unit as today and records `existing_detectors_checked` (best unit and AUC) in the card.
- sensitivity `--gate U.<name>`: when the group has a new-unit card `U.<name>` (from design-unit), the dose
  curve runs with that card's add_unit op applied first and the shift gated by it (the same resolution `run`
  uses via `resolve_unit_gates`); without such a card: an error naming the available `U.` cards.

- [ ] **Step 1: Write failing tests:** `test_expr_safe_and_rejects` (good expressions evaluate; `__import__('os')`,
  `a.b`, `x[0]`, unknown names refused), `test_probe_keep_fixed_expression` (probe at the input layer with
  `keep_fixed=["c_rot-q_rot"]` and variable `grip_x`, on a state bank built by `setup`: the shift vector's
  `c_rot` and `q_rot` entries are equal within 1e-6 relative, since their difference is held fixed; without the
  expression they differ), `test_probe_results_not_overwritten`,
  `test_probe_save_reports_files`, `test_design_unit_refuses_when_existing_detector` (condition `carry_red == 1`
  at L1 on a bank from `setup`: refused naming an existing unit with AUC ≥ 0.95; with `--force-reason` it builds
  and logs the decision), `test_design_unit_records_check_when_none_exists`, `test_sensitivity_gate_new_unit` (a group with a designed `U.x` card:
  `sensitivity --op shift --gate U.x` runs and records the gate), `test_sensitivity_gate_unknown_lists_cards`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the new tests and the full suite once. Expected: PASS, goldens as in Task 1.
- [ ] **Step 5: Commit** `feat: probe keep-fixed expressions, distinct probe results, U-gated dose curves`.

### Task 3: Skill guidance

**Files:**
- Modify: `skill/arm-edit-agent/SKILL.md`, `skill/arm-edit-agent/references/behavior-groups.md`,
  `skill/arm-edit-agent/references/tools.md`
- Test: `tests/test_skill_text.py`

**Interfaces:**
- SKILL.md "Kinds of edit" / direction-first path gains, in the skill's existing voice:
  0. **Rule: reuse before adding.** Before adding anything new (a unit, a direction, a group member, a task),
     check whether the network or the run already has it (a detector unit, a saved direction card, an existing
     member or task); add new only when nothing existing does the job, and say what you checked. `design-unit`
     enforces this for units.
  0b. **Edit what it perceives, not what it does (user's hint, 2026-12-11) — the default FIRST approach for
     "where / how far / which" requests** (closed-loop policies correct pushed outputs but follow a changed
     perception or target). Not the first choice for "how strongly / when" requests (scale or bias fit those).
     Prefer the aim/target encoding when one exists; move every redundant encoding together (tied inputs);
     gate the shift to the situation with an existing detector unit. First find the units or direction that carry the network's *perception* of the quantity involved
     (where it thinks the gripper or block is, which bin it is heading for, whether it is holding a block) and
     edit that perception, so the closed loop carries the change; only push outputs directly when no perceived
     quantity explains the behavior. Look for an existing group, card or direction that already encodes it
     (rule 0) before probing a new one.
  1. **Gate on units the network already has.** For an edit that should apply only in one situation (per colour,
     per phase), first probe the situation's binary variable at the layer you'll shift (`probe --variable
     carry_red --layer L1`); a best single unit with AUC ≥ 0.95 is an existing detector: gate the shift on it
     (`--gate nK`) before designing a new unit. Design a new unit only when no existing unit detects the
     situation.
  2. **Tied encodings.** When two inputs encode the same quantity and must move together (joint commands and
     joint angles), hold their difference fixed: `--keep-fixed c_rot-q_rot,...`.
  3. **Requested direction.** The rulebook records reach in each direction; request-check fails when the
     requested direction is out of reach, and plan-check fails when the prediction falls short of the goal:
     re-plan or report the largest safe change in the requested direction.
- tools.md documents the new probe and sensitivity behaviour (expression syntax, result file names, `--gate
  U.<name>`), request-check `reach:` and plan-check `goal:` checks.
- [ ] **Step 1: Write the test** `test_skill_mentions_new_checks` (SKILL.md and tools.md mention `--gate nK`,
  `--keep-fixed` with an expression, `reach:` and `goal:`) and run it. Expected: FAIL.
- [ ] **Step 2: Edit the skill text** (method and thresholds otherwise unchanged).
- [ ] **Step 3: Run** the test and the full suite once. Expected: PASS.
- [ ] **Step 4: Commit** `docs: skill guidance for existing-unit gates, tied encodings, direction-aware checks`.

### Task 4: Verify on the corner edit

- [ ] **Step 1: Replay the saved example edit** in a fresh scratch workspace (`armedit init`, `setup`,
  `plan-check --group placement --name top_left --approved-by user`, `edit-check ...`). Expected: plan-check now
  fails `goal:red_release_x` (predicted 2.13 cm < 2.55 cm) — the honest verdict for that saved edit; edit-check
  numbers identical to before (red +2.10/−3.49, blue +2.78/−2.43 cm) when run with `--force-reason`.
- [ ] **Step 2: Replay the fresh agent's run records** (scratch workspace
  `C:/Users/Pranay/AppData/Local/Temp/claude/s/084556009589/scratchpad/agent_corner/ws`, copied to a new scratch
  folder first): `request-check` and `plan-check` for `placement/top_left` now fail on red, `edit-check`'s
  `beats_random` fails.
- [ ] **Step 3: Report** the before/after verdicts in the task report. No commit (scratch only).
- [ ] **Step 4 (needs the user's OK, paid):** re-run the fresh agent on the same request with the updated skill,
  and compare.
