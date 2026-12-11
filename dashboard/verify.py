"""Verify job: run the skill's request-check, plan-check and edit-check on a saved edit.

Everything happens on a private copy of the run under <saved_dir>/verify_run/, so nothing is ever written
under runs/. Results go to <saved_dir>/verify.json.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from dashboard import paths

AE = paths.SKILL_SCRIPTS / "ae.py"
FORCE = "dashboard verify"


def _read(p):
    return yaml.safe_load(Path(p).read_text(encoding="utf-8"))


def _write(p, data):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _copy_run(src, dst):
    """Copy a run without the (large) caches and without any edit folder."""
    def ignore(d, names):
        out = [n for n in names if n.startswith("cache") and n.endswith(".sqlite")]
        if Path(d).name == "edits" and Path(d).parent.parent.name == "groups":
            out = list(names)
        return out
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=ignore)


def _ae(args, run_dir, adapter, log):
    cmd = [sys.executable, str(AE), args[0], "--task", str(adapter), "--run", str(run_dir), *args[1:]]
    p = subprocess.run(cmd, cwd=paths.ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    log.append(f"$ ae.py {' '.join(args)}\n{p.stdout}{p.stderr}")
    return p


def _finish(saved_dir, result):
    (saved_dir / "verify.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    return result


def _parse(stdout):
    try:
        return json.loads(stdout[stdout.index("{"):stdout.rindex("}") + 1])
    except ValueError:
        return None


def _curve_at(card, op):
    """member_change at the op's value from the card's dose curve for this op kind, or None."""
    sens = (card or {}).get("sensitivity") or {}
    cands = []
    if sens.get("op") == op.get("op"):
        cands.append(sens)
    oc = sens.get("other_curves") or []
    cands += [c for c in (oc.values() if isinstance(oc, dict) else oc)
              if isinstance(c, dict) and c.get("op") == op.get("op")]
    val = op.get("amount", op.get("scale"))
    for c in cands:
        rows = sorted((r for r in (c.get("curve") or []) if "value" in r and r.get("member_change")),
                      key=lambda r: r["value"])
        if not rows or val is None:
            continue
        if c.get("gate_norm") is not None and op.get("gate_norm") not in (None, c.get("gate_norm")):
            continue    # different gate scale: the curve's units do not apply directly
        xs = [r["value"] for r in rows]
        v = min(max(val, xs[0]), xs[-1])
        out = {}
        for m in rows[0]["member_change"]:
            ys = [r["member_change"].get(m) for r in rows]
            if all(y is not None for y in ys):
                out[m] = float(np.interp(v, xs, ys))
        return out
    return None


def predict(task, group, request, plan, ops):
    """The plan's prediction for the saved values: per changed member, the sum of the ops' dose-curve
    changes at their saved values; a member with no curve for some op keeps the source prediction."""
    pred = dict(plan.get("prediction") or {})
    run = paths.TASKS[task]["run"]
    members = [c["member"] for c in request.get("change") or []]
    per_op = []
    for op in ops:
        card = None
        try:
            card = _read(run / "groups" / group / "cards" / f"{op['card']}.yaml") if op.get("card") else None
        except (OSError, yaml.YAMLError):
            pass
        per_op.append(_curve_at(card, op))
    for m in members:
        if per_op and all(c and m in c for c in per_op):
            pred[m] = round(sum(c[m] for c in per_op), 4)
    return pred


def weights_match(task, saved_dir, ops):
    """Is saved_dir/policy.pt exactly the base policy with the saved ops applied?"""
    from armedit import edit as edit_mod, policy as policy_mod, workflow
    from armedit.task import Task
    t = Task(paths.TASKS[task]["adapter"])
    expected = edit_mod.apply(t.load_policy(), workflow.resolve_ops(t, ops, paths.TASKS[task]["run"]))[0]
    return edit_mod.identical(expected, policy_mod.load_torch(saved_dir / "policy.pt"))


def verify(saved_dir):
    saved_dir = Path(saved_dir)
    log = []
    result = {"status": "error", "failed_checks": [], "weak_checks": [], "edit_card": None, "log": "",
              "prediction_used": None}
    try:
        rec = _read(saved_dir / "record.yaml")
        task, group, name = rec["task"], rec["group"], saved_dir.name
        adapter, src_run = paths.TASKS[task]["adapter"], paths.TASKS[task]["run"]
        src_edit = src_run / "groups" / group / "edits" / rec["source_edit"]
        run = saved_dir / "verify_run"
        _copy_run(src_run, run)
        d = run / "groups" / group / "edits" / name
        d.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src_edit / "request.yaml", d / "request.yaml")
        plan = _read(src_edit / "plan.yaml")
        plan["ops"] = rec["ops"]
        plan["prediction"] = result["prediction_used"] = predict(
            task, group, _read(src_edit / "request.yaml"), plan, rec["ops"])
        _write(d / "plan.yaml", plan)

        failed = []
        for args in (["request-check", "--name", name, "--group", group, "--force-reason", FORCE],
                     ["plan-check", "--name", name, "--group", group, "--approved-by", "assumed",
                      "--force-reason", FORCE]):
            p = _ae(args, run, adapter, log)
            out = _parse(p.stdout)
            if p.returncode != 0 or out is None:
                result["log"] = "\n".join(log)
                return _finish(saved_dir, result)
            if not out.get("passed"):
                failed += [f"{args[0]}: {f}" for f in out.get("failed") or [args[0]]]
        if not weights_match(task, saved_dir, rec["ops"]):
            failed.append("saved_weights_match_ops")
        p = _ae(["edit-check", "--group", group, "--name", name, "--force-reason", FORCE], run, adapter, log)
        result["log"] = "\n".join(log)
        out = _parse(p.stdout)
        if out is None or "passed" not in out:
            return _finish(saved_dir, result)
        failed += list(out.get("failed") or [])
        result.update(status="verified" if out["passed"] and not failed else "failed", failed_checks=failed,
                      weak_checks=list(out.get("weak_checks") or []), edit_card=out)
    except Exception as e:  # noqa: BLE001 - reported to the caller, never raised into the server
        log.append(f"{type(e).__name__}: {e}")
        result["log"] = "\n".join(log)
    return _finish(saved_dir, result)
