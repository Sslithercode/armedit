# armedit MCP server, skill and traces (plan 2 of 4) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A thin MCP server generated from `armedit.ops.COMMANDS`, the skill driving it, and a standard trace of
every agent session (MCP tool calls plus the Claude Code transcript) that can be exported as training data.

**Architecture:** First `run_op` becomes safe to call from a long-running server: calls are serialized by a lock
and stacked-edit weights are passed explicitly instead of through the `ARMEDIT_BASE` environment variable. The
agent's file writes (group, request, plan, note, task) become ops, so every record passes through the ops layer.
`armedit.trace` defines the session record and its writer; `armedit.mcp` builds one tool per command from the
`Param` table, runs it on a worker thread (wait-or-poll for long ops) and writes trace events for every call.
Claude Code hooks pass the session id to the server and import the transcript at session end.
`armedit skill install` copies the skill and registers the server and hooks; `armedit traces export` writes
message-list training records.

**Tech Stack:** Python 3.10+, the MCP Python SDK 2.x (`mcp.server.mcpserver.MCPServer`; 2.3.0 is locked), pyyaml,
pytest. Claude Code hooks (SessionStart, SessionEnd) and project `.mcp.json`.

**Spec:** `docs/superpowers/specs/2026-12-10-armedit-library-design.md` (sections "Operations layer, CLI and MCP"
and "Traces (for training and tuning)").

**Plan 1 (done) left for this plan:** `run_op` is not thread-safe (`ARMEDIT_BASE` env var, `behavior.ABSOLUTE`
module global, adapter modules in `sys.modules`); group/edit names used as path parts are not validated; the
registry re-runs every workspace task file on each lookup. Left for plan 3: importing dashboard-launched runs' `stream-json` files into traces (the dashboard moves into the package there).

## Global Constraints

- Package manager: uv (`uv add`, `uv sync`, `uv run`); never pip. Tests: `uv run python -m pytest` (bare
  `uv run pytest` fails on this machine). Never two pytest processes at once (MuJoCo memory errors).
- Equivalence stays a hard gate: every golden test in `tests/test_equivalence.py` passes unchanged, and
  `tests/golden/` is never edited.
- The core (`import armedit`, `armedit.ops`, `armedit.cli`, `armedit.trace`) must not import `mcp`; only
  `armedit.mcp` does, and `armedit mcp` without the extra exits with `install armedit[mcp]`. Bound: `mcp~=2.3`.
- No `sys.path` inserts and no source-tree-relative paths; package data through `importlib.resources`.
- User data is never written inside the installed package; traces live in `<workspace>/traces/`.
- Records written by the library carry `schema_version` and `armedit_version`; readers accept records without
  them. Trace files carry `schema_version: 1`.
- Only Claude sessions that called at least one armedit MCP tool are traced; other Claude Code work on the
  machine is never read. A session without an imported transcript is marked `partial`, never silently incomplete.
- Trace export redacts absolute paths and the user's home directory.
- The workflow's checkpoint refusal (`force_reason`) and every command's name, params, defaults and choices are
  unchanged.
- Commit at the end of each task on a branch `plan2/mcp-traces` from `main`; never push (no GitHub yet).
- No personal information in any file.

## Review Focus

1. An op that raises or is refused (checkpoint gate) inside an MCP call → the tool returns an error result with
   the message (`isError`), the trace records it, and the server keeps serving. (Task 4)
2. The agent fires two tool calls at once (Claude Code may call tools in parallel) → the second waits, both
   results equal the same calls made one after the other, both are traced in order. (Tasks 1, 4)
3. A group/edit/task name with `..`, a slash, a drive letter or spaces → refused before any file is touched, by
   the write ops and by every command taking `group`/`name`. (Task 2)
4. The Claude Code hooks are not installed or the session crashes → the MCP-side trace still exists, is marked
   `partial`, and exports. (Tasks 5, 6)
5. An op runs longer than the tool's wait → the call returns a job id, `job_status` later returns the exact
   result, an unknown job id gives a clear error. (Task 4)

---

### Task 1: `run_op` safe for a long-running server

**Files:**
- Modify: `src/armedit/ops/commands.py` (`run_op`), `src/armedit/ops/context.py` (`context`, `runner`),
  `src/armedit/task.py` (`Task`), `src/armedit/rollouts.py` (`_init`, `Runner`), `src/armedit/registry.py`
  (`_workspace_tasks`)
- Test: `tests/test_concurrency.py`

**Interfaces:**
- Produces: `Task(source, workspace=None, base: Path | None = None)`; `Task.base`; `Task.load_policy()` loads
  `base` when set, else (compatibility only) `ARMEDIT_BASE`, else the default policy. Rollout workers receive
  `base` through `initargs`. `context(...)` sets `Task.base` from `run/base/current.pt` and never writes
  `os.environ`. `run_op` holds a module-level `threading.RLock` (`OPS_LOCK`) for the whole call; its docstring
  says calls are serialized (safe from threads, one runs at a time). `behavior.ABSOLUTE` stays a global but is
  only set under the lock.
  Registry: workspace task files are loaded once per `(path, mtime_ns, size)` and cached.

- [ ] **Step 1: Write failing tests:**
  `test_run_op_never_touches_environ` (run a cheap op, `status`, on a workspace whose run has
  `base/current.pt`: `os.environ.get("ARMEDIT_BASE")` is unchanged during and after; the loaded policy hash equals
  `current.pt`'s),
  `test_workers_load_explicit_base` (a `Runner` with workers=2 for a Task with `base` set returns the same episode
  as in-process with that base, and differs from the default policy's episode),
  `test_parallel_calls_equal_sequential` (two threads call `run_op("status", ...)` on two different groups of the
  example workspace, one run with a stacked base; each result equals the sequential result),
  `test_workspace_task_loaded_once` (registry lookups 3× execute the task file once; touching the file reloads it).
- [ ] **Step 2: Run** `uv run python -m pytest tests/test_concurrency.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** the interfaces above. Cache key: the explicit base's weights hash is what the runner
  keys on (same as today's `ARMEDIT_BASE` path).
- [ ] **Step 4: Run** the new tests, then the full suite once. Expected: PASS, goldens exact.
- [ ] **Step 5: Commit** `fix: run_op serialized and stacked edits passed explicitly`.

### Task 2: Write ops for the agent's records, and safe names

**Files:**
- Create: `src/armedit/ops/records.py`, `src/armedit/names.py`
- Modify: `src/armedit/ops/commands.py` (table), `src/armedit/ops/context.py`
- Test: `tests/test_records.py`

**Interfaces:**
- Produces: `names.check(kind: str, value: str) -> str` (raises `ValueError` naming the kind; allowed
  `^[a-z0-9][a-z0-9_-]{0,63}$`, case-insensitive Windows device names refused). Called by `context`/ops for every
  `group`, `name` (edit), `cand`-free path part, and by the write ops.
  New commands in `COMMANDS` (so the CLI and MCP get them): `write-group --group G --content YAML`,
  `write-request --group G --name E --content YAML`, `write-plan --group G --name E --content YAML`,
  `write-note --group G --content TEXT [--append]`, `write-task --name N --content PY [--overwrite]`.
  Targets: `groups/<g>/group.yaml`, `groups/<g>/edits/<e>/request.yaml`, `groups/<g>/edits/<e>/plan.yaml`,
  `groups/<g>/notes.md`, `<workspace>/tasks/<n>.py`. YAML content must parse to a mapping; task content must
  compile and, written to a temp file, load through the registry's workspace loader as a TaskSpec or classic
  adapter; built-in names are refused; existing files are refused for `write-task` unless `overwrite`.
  Each write op returns `{"written": "<workspace-relative path>", "sha256": "<hex>", "bytes": n}` and logs like
  every op. Confirm the exact file locations against the example runs (`src/armedit/examples/runs/so100/sort/groups/`)
  and `skill/arm-edit-agent/references/behavior-groups.md`; if a location differs, follow the existing layout.

- [ ] **Step 1: Write failing tests:** one per write op (writes the file, returns the hash, `group-check` /
  `request-check` / `plan-check` then read it as before); `test_bad_names_refused` (parametrized `../x`, `a/b`,
  `C:x`, `with space`, `nul`, `CON` for `write-group`, `edit-check --group`, `write-task`: refused, nothing
  created); `test_write_task_refuses_builtin_and_overwrite`; `test_write_task_validates` (syntax error and a file
  defining no task are refused, nothing left behind).
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the new tests and the full suite once. Expected: PASS.
- [ ] **Step 5: Commit** `feat: write ops for agent records; validated names`.

### Task 3: Trace format and writer

**Files:**
- Create: `src/armedit/trace/__init__.py`, `src/armedit/trace/schema.py`, `src/armedit/trace/writer.py`,
  `docs/traces.md` (the documented format)
- Test: `tests/test_trace.py`

**Interfaces:**
- Produces: `TraceWriter(workspace: Workspace, session_id: str)` with
  `event(kind: str, data: dict, parent: str | None = None) -> str` (returns the event id),
  `record_written(path: Path) -> str` (copies the file to `records/<seq>-<workspace-relative path with / as __>`,
  event carries path, sha256, record copy name), `set(**fields)` (updates `session.json`), `close(outcome=None)`.
  Layout `traces/<session_id>/session.json`, `events.jsonl`, `records/`. Event line:
  `{"schema_version":1,"id":"e<seq>","parent":...,"ts":"<ISO-8601 UTC>","kind":...,"data":{...}}`.
  Kinds: `user_message`, `assistant_message`, `tool_call`, `tool_result`, `approval`, `record_written`,
  `request_start`, `note`. `session.json`: `schema_version`, `session_id`, `started`, `ended`, `request` (first
  user message text), `task`, `robot`, `armedit_version`, `skill_version`, `models` (list), `outcome`
  (`edit_saved` | `edit_failed` | `no_edit` | null), `partial` (true until a transcript is imported),
  `usage` (`input_tokens`, `output_tokens`, `cache_read_tokens`, `cost_usd` or null), `records` (list of paths).
  Writes are append-only and flushed per event; a second writer on the same session id appends (resumes add a
  `request_start` event). `session_id` passes `names.check`-like validation (`^[A-Za-z0-9_-]{1,80}$`).
- [ ] **Step 1: Write failing tests:** `test_writer_layout` (events have increasing ids, parents, UTC timestamps;
  `session.json` fields and `schema_version`), `test_record_written_copies` (later edits to the run file don't
  change the copy; sha256 matches), `test_resume_appends`, `test_bad_session_id_refused`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** and write `docs/traces.md` (every field above, one example event per kind).
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: trace format and writer`.

### Task 4: The MCP server

**Files:**
- Create: `src/armedit/mcp/__init__.py`, `src/armedit/mcp/server.py`, `src/armedit/mcp/jobs.py`
- Modify: `src/armedit/cli/main.py` (`armedit mcp [--workspace W]`), `pyproject.toml` (`mcp~=2.3`)
- Test: `tests/test_mcp.py` (skipped with a clear reason only if `mcp` is not installed; the dev environment has it)

**Interfaces:**
- Consumes: `COMMANDS`, `Param`, `run_op` (Task 1), the write ops (Task 2), `TraceWriter` (Task 3).
- Produces: `build_server(workspace: Workspace) -> MCPServer`. Tools: one per command, name = command name with
  `-` → `_` (`edit_check`, `write_group`, ...), input schema from the command's `Param`s (`task` required string
  first; ints/floats/bools typed; `choices` as enums; required params required; help as descriptions), plus
  `list_tasks()` and `job_status(job_id: str, wait_seconds: float = 45)`. Every op tool also takes
  `wait_seconds: float = 45`. Calls run on one worker thread (ops are serialized by `OPS_LOCK` anyway); a call
  returns the op's result as structured content when it finishes within `wait_seconds`, else
  `{"job_id", "status": "running", "elapsed_s"}`; `job_status` returns the result, `running`, or an error for an
  unknown id. Errors (`OpRefused`, `TypeError`/`ValueError` from args, any exception) come back as tool errors
  with the message; the server keeps running.
  Session id for traces: `ARMEDIT_SESSION_ID` from the server's environment if set, else the latest id written by
  the SessionStart hook to `<workspace>/traces/.current_session` (Task 5), read at each call, else a generated
  `mcp-<uuid4>` recorded with `"session_source": "generated"`. Each call writes `tool_call` (name, exact
  arguments) and `tool_result` (exact result or error, `is_error`, `duration_s`) events, plus `record_written`
  for every file under the run folder whose sha256 changed during the call (`*.yaml`, `*.json`, `*.md`, `*.pt`;
  not `cache.sqlite`, `bank/`), and for `write_task`'s file.
  `armedit mcp` runs the server over stdio.

- [ ] **Step 1: Write failing tests** (call the server in-process through its `call_tool` / `list_tools`):
  `test_tools_cover_commands` (every command has a tool; `edit_check`'s schema has its params, enums and
  required fields), `test_parity_with_run_op` (`rulebook`/`status` on the example workspace: tool result ==
  `run_op` result), `test_refusal_is_tool_error_and_server_survives`, `test_parallel_calls` (two concurrent
  `call_tool`s both succeed and match sequential results; events in order), `test_wait_or_poll` (a fake slow
  command registered for the test with `wait_seconds=0.1` returns a job id; `job_status` returns its result;
  unknown id → error), `test_trace_events_and_records` (a `write_group` call yields `tool_call`, `tool_result`,
  `record_written` with the copied file), `test_core_does_not_import_mcp` (subprocess: `import armedit.ops,
  armedit.cli.main, armedit.trace` leaves `mcp` out of `sys.modules`).
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the new tests and the full suite once; then smoke `uv run armedit mcp --workspace <scratch ws>`
  starts and answers a `tools/list` over stdio (a short Python stdio client script, or the SDK's client).
- [ ] **Step 5: Commit** `feat: armedit MCP server with traced, wait-or-poll tools`.

### Task 5: Claude Code hooks and transcript import

**Files:**
- Create: `src/armedit/trace/claude.py`
- Modify: `src/armedit/cli/main.py` (`armedit hook session-start`, `armedit hook session-end`,
  `armedit traces import --transcript PATH --session ID`)
- Test: `tests/test_trace_import.py`, fixture `tests/fixtures/claude_transcript.jsonl`

**Interfaces:**
- Consumes: `TraceWriter` (Task 3); the MCP-side events (Task 4).
- Produces: hooks read Claude Code's hook JSON on stdin (`session_id`, `transcript_path`, `cwd`, `hook_event_name`).
  `session-start` finds the workspace (from `cwd`, then `ARMEDIT_WORKSPACE`) and writes
  `traces/.current_session` (`{"session_id", "started"}`); it does nothing (exit 0) outside a workspace.
  `session-end` imports the transcript only if `traces/<session_id>/` exists (the session called an armedit tool);
  otherwise it does nothing. Hooks never fail the Claude session: any error is written to
  `traces/hook_errors.log` and the hook exits 0.
  `import_transcript(writer, transcript: Path)`: reads Claude Code's JSONL (lines with `type` `user`/`assistant`,
  `uuid`, `parentUuid`, `timestamp`, `message` with `role`, `content` blocks `text`/`tool_use`/`tool_result`,
  `model`, `usage`); writes `user_message`, `assistant_message` (full content), and links each `tool_use` block
  whose tool is an armedit MCP tool to the matching MCP `tool_call` event (same tool name and arguments, in
  order) with `data.mcp_event`; non-armedit tool uses are recorded as they are. Sets `request`, `models`,
  `usage`, `partial=false`. Importing the same transcript twice adds nothing (idempotent by transcript `uuid`).
  Unknown line types are skipped and counted in `session.json` `import_skipped`.
- [ ] **Step 1: Write the fixture** (a short session: user request, assistant text, an armedit `status` tool call
  and result, a non-armedit `Read` call, usage totals; anonymized, no local paths except a fake
  `C:/Users/someone/...` used to test redaction in Task 6) and failing tests: `test_session_start_writes_current`,
  `test_session_end_skips_untraced_session`, `test_import_links_mcp_calls`, `test_import_idempotent`,
  `test_hook_errors_never_raise` (bad stdin → exit 0, error logged).
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** Check the transcript field names against a real Claude Code transcript format in the
  Claude Code docs; where they differ from this plan, follow the real format and note it in `docs/traces.md`.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: Claude Code hooks and transcript import for traces`.

### Task 6: Trace export and listing

**Files:**
- Create: `src/armedit/trace/export.py`
- Modify: `src/armedit/cli/main.py` (`armedit traces list`, `armedit traces export --format messages --out FILE
  [--session ID] [--include-partial]`), `docs/traces.md`
- Test: `tests/test_trace_export.py`

**Interfaces:**
- Produces: `export_messages(workspace, sessions=None, include_partial=False) -> Iterator[dict]`, one record per
  session: `{"schema_version":1, "session_id", "messages": [{"role": "user"|"assistant", "content": [...]}],
  "labels": {"request", "task", "outcome", "partial", "checks": [{"tool", "passed", "result"}]}}` where messages
  use `text`, `tool_use` (`id`, `name`, `input`) and `tool_result` (`tool_use_id`, `content`, `is_error`) blocks;
  sessions without a transcript are built from MCP events alone (tool_use/tool_result only) and exported only
  with `--include-partial`. `checks` lists every `*-check`, `edit-check`, `final-eval` result's `passed`.
  `outcome`: `edit_saved` if an `edit-check` with `save` passed, `edit_failed` if an `edit-check` ran and none
  saved, else `no_edit` (written to `session.json` at export time if null).
  Redaction: every string value has the workspace root replaced by `<workspace>` and the home directory by `~`
  (both slash styles, case-insensitive on Windows); the run records copied under `records/` are not exported.
  `traces list` prints one line per session: id, started, task, outcome, partial, events count.
- [ ] **Step 1: Write failing tests:** `test_export_messages_shape`, `test_export_redacts_paths` (no output string
  contains the workspace path, the home dir, or `C:/Users/`), `test_partial_only_with_flag`, `test_outcome_labels`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: armedit traces export and list`.

### Task 7: Skill on MCP, and `armedit skill install`

**Files:**
- Modify: `skill/arm-edit-agent/SKILL.md`, `skill/arm-edit-agent/references/*.md`, `pyproject.toml` (wheel
  force-include `skill/arm-edit-agent` → `armedit/skill/arm-edit-agent`), `src/armedit/cli/main.py`
- Create: `src/armedit/skill_install.py`
- Test: `tests/test_skill_install.py`

**Interfaces:**
- Produces: `armedit skill install (--project DIR | --user) --workspace W [--force]`:
  copies the packaged skill (via `importlib.resources`; in a source checkout the top-level `skill/` is the same
  files) to `DIR/.claude/skills/arm-edit-agent/` or `~/.claude/skills/arm-edit-agent/` (refuses to overwrite a
  changed copy without `--force`); with `--project`, merges into `DIR/.mcp.json`
  `{"mcpServers": {"armedit": {"command": "armedit", "args": ["mcp", "--workspace", "<W absolute>"]}}}` and into
  `DIR/.claude/settings.json`: hooks `SessionStart` → `armedit hook session-start`, `SessionEnd` →
  `armedit hook session-end`, and `permissions.deny` for `Edit(<W>/runs/**)`, `Write(<W>/runs/**)`,
  `Edit(<W>/tasks/**)`, `Write(<W>/tasks/**)` (paths in the form Claude Code's permission rules use — check the
  docs). With `--user`, merges the hooks into `~/.claude/settings.json` and prints the
  `claude mcp add --scope user armedit -- armedit mcp --workspace <W>` command instead of editing `~/.claude.json`.
  Merging never drops existing keys; an unparseable JSON file is refused with its path.
  The skill text calls MCP tools by name (`mcp__armedit__edit_check`, `write_group`, ...): every place that says
  "write `groups/<g>/group.yaml`" uses `write_group`, and so on; long ops mention `job_status`; the CLI stays as
  the human fallback in one short section. Method, checks and thresholds unchanged.
- [ ] **Step 1: Write failing tests** (with `HOME`/`USERPROFILE` pointed at tmp): `test_project_install`
  (files copied; `.mcp.json` and settings merged, existing keys kept), `test_user_install_prints_mcp_add`,
  `test_refuses_bad_json`, `test_no_overwrite_without_force`, `test_skill_mentions_only_existing_tools` (every
  `write_*`/tool name in SKILL.md and references exists in the server's tool list), `test_wheel_contains_skill`
  (build to a tmp dir; the wheel has `armedit/skill/arm-edit-agent/SKILL.md`).
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** and rewrite the skill text.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: skill drives the MCP tools; armedit skill install`.

### Task 8: End-to-end check and docs

**Files:**
- Modify: `README.md` (MCP + skill install + traces quickstart), `docs/traces.md`
- Test: `tests/test_e2e_trace.py`

- [ ] **Step 1: Write a scripted fake session test:** `test_fake_session_full_trace`: init a workspace;
  SessionStart hook with id `test-session`; through the in-process server: `list_tasks`, `status`,
  `write_note`, a refused group step, `rulebook`; write a transcript fixture that mentions those calls; SessionEnd
  hook; then `traces export`: one record, messages alternate correctly, every MCP call appears as a tool_use with
  its result, the refusal is an error result, `partial` false, no absolute paths.
- [ ] **Step 2: Fresh-environment smoke** (temp dir outside the repo): `uv run --isolated --with "<repo>[mcp]"
  armedit init ws`, `armedit skill install --project <tmp>/proj --workspace ws`, start `armedit mcp --workspace ws`
  and list tools over stdio. Expected: the tool list includes `edit_check`, `write_group`, `job_status`; no file
  written outside the temp dir.
- [ ] **Step 3: Full suite** `uv run python -m pytest -q`. Expected: all PASS, goldens exact.
- [ ] **Step 4: Commit** `docs: MCP, skill install and traces quickstart`.
