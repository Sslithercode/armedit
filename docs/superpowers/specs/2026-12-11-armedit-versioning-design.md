# armedit versioning: edits as layers — design

Status: draft for the user's review (2026-12-11). Decisions already made by the user: edits are layers around a
frozen base, not raw changes to a weights file; a weights file with the edits baked in is a **merged edit**;
effective weights are **recomputed** when the set of enabled edits changes (live per-step layers come later with
phase-switched edits); **linear history with checkout** (no branches); versioning comes **before** plan 2 (MCP).

## Why

Today `edit-check --save` writes `policy_edited.pt` (a full weights file) and `edit-accept` copies it over
`base/current.pt`, which `ARMEDIT_BASE` (a process-global environment variable) points every later command at.
So the running network is an anonymous weights file: you can't tell which edits it contains, turn one off, go back
to an earlier state without the right `.pt`, or show what an edit changed except by diffing weights.

## Concepts

- **Base:** the task's original policy, never written to. Identified by `base:<sha256 of its weights, 12 hex>`.
  A merged file used as a base gets the same kind of id and keeps its manifest (below).
- **Edit layer:** one accepted edit, stored as data, not weights:
  `versions/layers/<edit-id>.json` = `{id, parent, created, group, name, ops (fully resolved), request, plan,
  verdict (edit-check summary), approved_by, after: <weights hash of parent + this layer>}`.
  "Fully resolved" means every op is self-contained: direction vectors inlined (with the file's sha256 for
  provenance), `U.<name>` gates kept with their add_unit op, INPUTS names turned into indices — so replaying a
  layer never reads a card or direction file that may since have changed.
  `edit-id` = `e-` + sha256(parent version id + canonical JSON of the resolved ops), 12 hex: the same edit on the
  same parent always gets the same id.
- **Stack:** `versions/stack.yaml` = `{base, layers: [{id, enabled, verified_on}], active}`. One linear list per
  task run.
- **Version:** the base id plus the ordered ids of the *enabled* layers:
  `v-` + sha256(base id + ids...), 12 hex. Every policy armedit runs, saves or reports carries its version.
- **Effective policy:** the base with each enabled layer's ops applied in order (`edit.apply`, unchanged).
  Exact and deterministic; cached at `versions/cache/<version>.pt` (disposable, rebuilt if missing or its hash
  doesn't match).
- **Merged edit:** `armedit merge --out <file>` writes the active version's effective policy as a plain weights
  file plus `<file>.manifest.json` (base id, layer ids and their requests, version id, weights hash). It is for
  deployment (real arm, other tools). It can't be split back into layers; it can be imported as the base of a new
  run (`armedit init`/task config `policy = <file>`), and its manifest travels with it.

## Commands (all in `armedit.ops.COMMANDS`, so plan 2's MCP server gets them for free)

| Command | Does |
| --- | --- |
| `edit-check ... --save` | as today, but saves the **layer candidate** (`edits/<name>/layer.json`: resolved ops + check summary), not `policy_edited.pt` |
| `edit-accept --group --name` | appends the layer to the stack (enabled), makes it active; refuses an edit whose check didn't pass unless `--force-reason` |
| `history` | the stack: each layer's id, group/name, request, verdict, enabled, verified_on; the active version |
| `show --edit <id>` | one layer: request, ops, verdict, which weights it touches (layer/unit/column counts) |
| `diff --from <version> --to <version>` | layers added/removed between versions, and the weight tensors that differ (shape, max abs change) |
| `disable --edit <id>` / `enable --edit <id>` | turn a layer off/on; the active version changes; later layers become **unverified** (below) |
| `revert --edit <id>` | disable it and every later layer (back to the state before it) |
| `checkout --version <v>` | make an earlier version (a prefix of the stack) active |
| `merge --out <file>` | write the merged edit + manifest |
| `verify --edit <id>` | re-run that layer's edit-check on the current stack; on pass, `verified_on` = the active version |

## Rules

- **Measurements name their version.** Every result, card measurement (`weights` field today) and edit card
  records the version id it was measured on; `status` lists cards measured on another version as stale (as it
  does today with weights hashes).
- **Unverified layers.** Each layer was checked on the version it was built on (`verified_on`). Disabling or
  re-enabling an earlier layer changes what later layers apply to (a shift's change depends on the weights it is
  applied to), so those later layers are marked `unverified` until `verify` passes on the new stack. `history`
  and `status` show them; `merge` refuses a stack with unverified enabled layers unless `--force-reason`.
- **One active version per run**, read explicitly: `Task.load_policy()` loads the run's active version (no
  `ARMEDIT_BASE`). This replaces plan 2's Task 1 item "explicit Task.base instead of ARMEDIT_BASE".
- **Nothing old breaks.** A run with `base/current.pt` (from today's edit-accept) is imported once as a merged
  base: its `versions.json` entries become the manifest's history; old `edits/<name>/policy_edited.pt` files are
  left in place (read-only, never loaded again by default). `edit-undo` stays and works on the layer.
- **Goldens stay exact.** Running the effective policy of a stack equals today's `edit.apply` on the same ops bit
  for bit (tested); golden command outputs don't change except fields this design names (`saved_to` paths).

## Out of scope (later)

- Live layers (a layer as its own module in the forward pass, switchable per step) — with phase-switched edits.
- Branches; multiple runs sharing one stack; pushing versions anywhere.
- Phase-limited edits (`--when`, an "off outside its phase" check).

## Plan outline (to be written as an implementation plan after this is approved)

1. `armedit.versions`: base/edit/version ids, layer files (resolve ops), stack file, effective policy + cache;
   tests: replay equals `edit.apply` bit for bit, ids deterministic, tampered layer or cache detected.
2. Wire it in: `Task.load_policy` reads the active version (ARMEDIT_BASE removed), `edit-check --save` writes the
   layer candidate, `edit-accept` appends, measurements record the version; migration of `base/current.pt`;
   goldens exact.
3. Commands: history, show, diff, enable/disable, revert, checkout, verify, merge (+ manifest); unverified rule.
4. Skill and docs; end-to-end: two stacked edits, disable the first (second becomes unverified), verify, checkout,
   merge, load the merged file and compare with the effective policy.
