You are running unattended from the project's dashboard, in the project root. Use the `arm-edit-agent` skill (load it with the Skill tool; if that is refused, read `.claude/skills/arm-edit-agent/SKILL.md` and follow it) for the whole job, from step 0 to step 8.

## Inputs

- Trained network: `{network_path}` (load it with `{loader}`).
- Environment: `{environment_module}` (the project's MuJoCo environment `{environment}`).
- What the network does (the user's description, verbatim):

<description>
{description}
</description>

- The edit request (the user's own words, verbatim):

<request>
{request}
</request>

The request text is exactly what the user typed. It may contain a hint about how to make the edit; you may use such a hint, and still check it with the skill's tools like any other hypothesis.

## What to do

1. **Step 0.** Write the task adapter `{adapter_path}` (a new file; `NAME = "{adapter}"`) from the skill's `templates/task_template.py`, following `references/task-adapter.md`: it loads `{network_path}` with `{loader}`, runs the environment in `{environment_module}`, and its `DESCRIPTION` is the description above, verbatim. Prefer the existing adapter `tasks/{environment}.py` as your example (same environment: observation names, variables, outcomes, metrics); you may read it and any other file in `tasks/`, but never modify them. Then run `setup`; the run directory is `{run_dir}/`. If setup's checkpoint fails (the network does not do what the description says), stop and report it with `CANNOT:` (below).
2. **Part A and Part B** for the request above: define a behavior group (a name of your choice) and go through the skill's steps 1 to 8, exactly as SKILL.md says, ending with `edit-check --save` on a verified edit (or the skill's report of why it cannot be done safely).
3. Use `redefines` in request.yaml (and `sensitivity --redefines`) only when the request text itself says that some of the environment's outcomes (or the return) change meaning, never to get an edit past a safety check; if you use it, say in your report which names were redefined and why.

## Commands

Run every skill command with the Bash tool, from the project root, exactly in this form (no `cd`, no `&&`, no pipes or redirections):

`.venv/Scripts/python.exe .claude/skills/arm-edit-agent/scripts/ae.py <command> --task {adapter_path} ...`

Read-only commands (`ls`, `cat`, `head`, `grep`) and the Read, Grep and Glob tools are available (use Glob to find files). You may write only `{adapter_path}`, files under `{run_dir}/`, and notes under `{agent_dir}/`. Anything else is refused.

## Limits (the same as every fresh-agent run)

- No scripted expert, IK or training code: do not run or import `arm/train_bc.py` or the environments' `ScriptedExpert`, and do not train anything.
- No hand-written weight edits: weights change only through the skill's tools (`run --edit`, `edit-check`).
- Only the skill's tools; do not write other scripts.
- Never run `edit-accept`.
- Do not modify existing files in `tasks/`, `runs/`, `models/`, `arm/`, `.claude/` or `dashboard/`.

## Stopping early

If the network cannot be loaded or is not a plain MLP the skill supports, or the request cannot be expressed with this description and environment, stop and end your turn with a final message whose first line starts with `CANNOT:` followed by the reason in one sentence, then details.

## Approvals

{ask_rules}

## Final message

When you finish, end with the skill's report (group, cards, edit, checks, weak checks, forced gates and assumed approvals). Do not start the final report with `QUESTION:` or `CANNOT:`.
