# armedit versioning (edits as layers) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Accepted edits become versioned layers over a frozen base (history, enable/disable, revert, checkout,
verify, merge), replacing the anonymous `base/current.pt` + process-global `ARMEDIT_BASE`.

**Architecture:** A new module `armedit.versions` owns ids, layer files, the stack file and the effective policy
(base + enabled layers replayed with the existing `edit.apply`, cached by version id). `Task` gets an explicit
`base` (path of the run's effective policy) that the ops context sets and rollout workers receive as an init
argument. New commands join `armedit.ops.COMMANDS`.

**Tech Stack:** Python, torch, PyYAML, pytest, uv.

**Spec:** `docs/superpowers/specs/2026-12-11-armedit-versioning-design.md` (approved by the user 2026-12-11).

## Global Constraints

- uv only; tests with `uv run python -m pytest` (never bare `uv run pytest`); never two pytest processes at once.
- Branch `feat/versioning` from `main`; commit per task; never push.
- `tests/golden/` is never edited; golden comparisons stay exact (the existing allowed field
  `checks.undo_exact.value` aside). Golden `edits.json` loads the shipped examples' `policy_edited.pt` files:
  those must keep loading unchanged.
- Existing command names, params and defaults unchanged; new params optional with defaults that keep today's
  behaviour; new commands are new `Command` entries (tests/test_ops.py's old-parser comparison: extend its
  allowlist for new commands/params, never loosen it for existing ones).
- Ids: `base:`/`e-`/`v-` + 12 hex of sha256 (spec). Canonical JSON = `json.dumps(obj, sort_keys=True,
  separators=(",", ":"))` with floats as Python floats (vectors inlined as lists of floats).
- The effective policy of a stack equals `edit.apply(base, ops_1 + ... + ops_n)` applied layer by layer, bit for
  bit (`edit.identical`).

## Review Focus

1. A stack whose cached effective policy file was edited or deleted by hand → rebuilt (hash mismatch detected),
   never silently loaded. (Task 1)
2. A direction file changed after an edit was accepted → the accepted layer replays exactly as accepted (vectors
   inlined), and `show` reports the provenance hash no longer matches the file. (Task 1)
3. Rollout workers (spawned processes) run the active version, not the original base, with no environment
   variable. (Task 2)
4. Disabling an earlier layer → later enabled layers marked unverified; `merge` refuses until `verify` passes or
   `--force-reason`. (Task 3)
5. An old run with `base/current.pt` and `versions.json` → imported once as a merged base; old edits'
   `policy_edited.pt` still loadable by path; nothing re-imported on the next command. (Task 2)

---

### Task 1: `armedit.versions` core

**Files:** Create `src/armedit/versions.py`; Test `tests/test_versions.py`.

**Interfaces (Produces):**
- `base_id(policy) -> str` (`"base:" + 12 hex` of sha256 over the state_dict tensors' bytes in key order, plus
  the added-unit names);
- `resolve_layer_ops(policy, ops, task, root) -> list[dict]`: self-contained ops — `vector: {"file": ...}` and
  card/direction references inlined as float lists with `vector_source: {"file": <rel path>, "sha256": ...}`;
  INPUTS names → indices; `U.<name>` add_unit ops kept in order. Uses the existing resolution code paths
  (`edit.dense_vector`, `workflow` op resolution); applying the resolved ops gives the same weights as applying
  the originals (test).
- `edit_id(parent_version: str, ops: list) -> str` (`"e-" + 12 hex` over parent + canonical ops);
  `version_id(base: str, layer_ids: list[str]) -> str` (`"v-" + 12 hex`; with no layers it is still a `v-` id).
- `class Stack`: `Stack.load(run_dir) -> Stack` (creates `versions/stack.yaml` with the base from
  `task.load_default_policy` on first use), fields `base`, `layers` (list of `{id, enabled, verified_on}`),
  `active`; methods `append(layer: dict)`, `set_enabled(id, bool)`, `checkout(version)`, `enabled_ids()`,
  `save()`. Layer files: `versions/layers/<id>.json` (spec fields).
- `effective_policy(run_dir, base_policy, stack=None) -> (policy, version_id, path)`: replays enabled layers with
  `edit.apply`; caches `versions/cache/<version>.pt` with a sidecar `<version>.json` `{weights_hash}`; a cache whose
  hash doesn't match is rebuilt.
- Tests: `test_ids_deterministic`, `test_resolved_ops_apply_identically` (shift with a direction file, gated by
  nK and by a U.x add_unit, flip_input by name), `test_effective_equals_apply_bit_for_bit` (two layers),
  `test_cache_tamper_rebuilt`, `test_layer_replays_after_direction_file_changes`.
- [ ] Tests first (RED), implement, focused tests GREEN, full suite once, commit
  `feat: versions core — ids, resolved layers, stack, effective policy`.

### Task 2: Wire it in (loading, edit-check, edit-accept, migration)

**Files:** Modify `src/armedit/task.py` (`Task.base`, `load_policy`), `src/armedit/ops/context.py`,
`src/armedit/ops/commands.py` (`run_op`: drop the ARMEDIT_BASE save/restore), `src/armedit/rollouts.py` (worker
`_init(task_ref, workspace, base)`), `src/armedit/workflow.py` (edit-check `--save`, `edit_accept`, `show_status`,
card/rulebook `weights` → version), `src/armedit/ops/edits.py` (old-style edits); Test `tests/test_versions.py`.

**Interfaces:**
- `Task.base: Path | None` (default None → today's default policy); `load_policy()` loads `self.base` when set.
  `ARMEDIT_BASE` is no longer read or written anywhere (grep proves it).
- `context()` calls `versions.effective_policy(run, ...)` once and sets `task.base` to the cached path and
  `ctx["version"]` to the version id; `runner()`/workers get the same `base` path.
- Measurements: where cards/rulebooks/edit cards record `weights` (a policy hash), also record `version`
  (`ctx["version"]`); `status` lists cards whose `version` differs from the active one as stale (cards with only
  `weights` keep today's comparison).
- edit-check `--save` writes `edits/<name>/layer.json` (`{parent: ctx["version"], ops: resolved, verdict summary,
  request, plan}`) and no longer writes `policy_edited.pt`; `edit_log.json` unchanged. Output field `saved_to`
  unchanged in name.
- `edit-accept`: refuses unless the saved edit-check passed (or `--force-reason`, logged to decisions.md);
  appends the layer (`id = edit_id(parent, ops)`; refuses when `parent` isn't the active version: "the stack moved
  since edit-check; re-run edit-check"), returns `{accepted: <edit-id>, version: <new version>}`.
- `edit-undo` keeps working for both new (layer.json) and old (policy_edited.pt) edits.
- Migration: a run with `base/current.pt` and no `versions/` → `versions/stack.yaml` with base =
  `base_id(load_torch(current.pt))`, `base_source: "merged: base/current.pt"` and `base_manifest` from
  `versions.json`; done once.
- Tests: `test_workers_use_active_version` (a stack with a bias layer: `runner.stats` differs from the base and
  equals running the edited policy directly), `test_no_armedit_base_env`, `test_edit_check_saves_layer_not_weights`,
  `test_accept_appends_and_refuses_stale_parent`, `test_migration_current_pt_once`,
  `test_old_policy_edited_still_loads`, plus the full golden suite exact.
- [ ] Tests first, implement, full suite once, commit `feat: runs load the active version; edits accepted as layers`.

### Task 3: Version commands

**Files:** Create `src/armedit/ops/versions.py` (command functions); Modify `src/armedit/ops/commands.py`
(Command entries), `src/armedit/versions.py`; Test `tests/test_version_commands.py`.

**Interfaces:** commands `history`, `show --edit`, `diff --from --to`, `enable --edit`, `disable --edit`,
`revert --edit`, `checkout --version`, `verify --edit`, `merge --out [--force-reason]` with the behaviour in the
spec's table. Specifics:
- Unverified rule: after any change to which layers are enabled, every enabled layer after the first changed one
  whose `verified_on` isn't a prefix-equal version of the new stack gets `unverified: true`; `verify --edit` re-runs
  edit-check for that layer's request/plan on the current stack (cached runs reused) and on pass sets
  `verified_on` to the active version.
- `diff`: layers added/removed; per weight tensor that differs: name, shape (before/after), max abs change.
- `show`: request, ops summary (kind, layer, card, gate, amount), verdict, touched tensors, and for each inlined
  vector whether its source file still has the recorded sha256.
- `merge --out F`: writes F (`save_torch`) and `F.manifest.json` `{base, base_source, layers: [{id, group, name,
  request}], version, weights_hash}`; refuses with unverified enabled layers unless `--force-reason`.
- Tests one per command, plus `test_disable_marks_later_unverified`, `test_merge_refuses_unverified`,
  `test_merged_file_equals_effective_policy`, `test_checkout_prefix_only` (a version not on the stack is refused,
  listing the stack's versions).
- [ ] Tests first, implement, full suite once, commit `feat: history, show, diff, enable/disable, revert, checkout, verify, merge`.

### Task 4: Skill, docs, end-to-end

**Files:** Modify `skill/arm-edit-agent/SKILL.md` (edit-accept paragraph → versions), `references/tools.md`
(new commands), `README.md` (one short section); Test `tests/test_skill_text.py`, `tests/test_versions_e2e.py`.

- Skill: edits are layers; `edit-accept` adds one; `history`/`disable`/`verify`/`merge`; merged files are for
  deployment; unverified layers must be verified before merge.
- E2E on a scratch workspace with the shipped example group (`armedit init`, `setup`): accept two stacked edits
  built from small bias/scale ops (no long rollouts: use the screen seeds), disable the first (second unverified),
  verify, checkout the first version, merge, load the merged file and compare with the effective policy
  (`edit.identical`).
- [ ] Tests first, implement, full suite once, commit `docs: skill and README for versioned edits; e2e test`.
