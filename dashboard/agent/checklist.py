"""The arm-edit-agent skill's steps as a checklist, built only from the records the skill's tools write
(status.yaml, decisions.md, setup.json). Read-only; the dashboard adds no explanation text of its own."""
import json
import re
from pathlib import Path

import yaml

from dashboard.content import _POSITION

STEPS = [("setup", "0 Adapter and setup"), ("1_group", "1 Behavior group"), ("2_localize", "2 Localize"),
         ("2b_subsets", "2b Subsets"), ("3_mechanism", "3 Mechanism"), ("4_coupling", "4 Coupling"),
         ("5_sensitivity", "5 Sensitivity"), ("A_rulebook", "6 Rulebook and final eval"), ("6_request", "Request"),
         ("7_plan", "7 Plan"), ("8_edit", "8 Verify")]
_FORCED = re.compile(r"forced past unpassed checkpoint\(s\) \[([^\]]*)\]")
_APPROVAL_CHECK = {"1_group": "user_confirmed", "7_plan": "user_approved"}
_ASSUMED = {"1_group": "group.yaml not confirmed by the user (unattended run); assumed",
            "7_plan": "(unattended run); assumed"}


def _yaml(path):
    try:
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    return d if isinstance(d, dict) else {}


def _latest_group(run_dir):
    root = Path(run_dir) / "groups"
    if not root.is_dir():
        return None
    def stamp(d):
        s = d / "status.yaml"
        return (s if s.exists() else d).stat().st_mtime
    dirs = [d for d in root.iterdir() if d.is_dir()]
    return max(dirs, key=stamp).name if dirs else None


def _forced_keys(decisions):
    keys = set()
    for m in _FORCED.finditer(decisions):
        keys.update(k.strip().strip("'\"") for k in m.group(1).split(",") if k.strip())
    return keys


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _signed(member, v):
    if _POSITION.search(member):   # positions are metres in the records
        return f"{v * 100:+.2f} cm"
    return f"{float(f'{v:.3g}'):+g}"


def _summary(key, cp):
    checks = cp.get("checks") or {}
    if not checks:
        return ""
    ok = sum(1 for c in checks.values() if isinstance(c, dict) and c.get("ok"))
    parts = [f"{ok} of {len(checks)} checks passed"]
    if key == "2_localize":
        n = [c.get("value") for k, c in checks.items() if k.startswith("size:candidates") and _num(c.get("value")) is not None]
        if n:
            parts.append(f"{n[0]} candidate" + ("" if n[0] == 1 else "s"))
    elif key == "5_sensitivity":
        n = sum(1 for c in checks.values() if isinstance(c.get("value"), list))
        parts.append(f"{n} safe range" + ("" if n == 1 else "s"))
    elif key == "8_edit":
        goals = []
        for k, c in checks.items():
            if k.startswith("goal:"):
                v = c.get("value")
                v = v.get("measured") if isinstance(v, dict) else v
                if _num(v) is not None:
                    goals.append(f"{k[5:]} {_signed(k[5:], v)}")
        if goals:
            parts.append("measured " + ", ".join(goals))
    return ", ".join(parts)


def _approval(key, cp, decisions):
    name = _APPROVAL_CHECK.get(key)
    if not name:
        return None
    v = ((cp or {}).get("checks") or {}).get(name, {}).get("value")
    if v in ("user", "assumed"):
        return v
    if _ASSUMED[key] in decisions:
        return "assumed"
    return None


def build(run_dir, group=None):
    run_dir = Path(run_dir)
    group = group or _latest_group(run_dir)
    gdir = run_dir / "groups" / group if group else None
    status = _yaml(gdir / "status.yaml") if gdir else {}
    cps = status.get("checkpoints") or {}
    try:
        decisions = (gdir / "decisions.md").read_text(encoding="utf-8") if gdir else ""
    except OSError:
        decisions = ""
    forced = _forced_keys(decisions)
    steps = []
    for key, label in STEPS:
        step = {"key": key, "label": label, "state": "pending", "summary": "", "time": None, "approval": None}
        if key == "setup":
            setup = run_dir / "setup.json"
            if setup.is_file():
                step.update(state="passed", summary="state bank saved")
                try:
                    d = json.loads(setup.read_text(encoding="utf-8"))
                    n = next((d[k] for k in ("episodes", "n_episodes") if isinstance(d.get(k), int)), None)
                    if n is not None:
                        step["summary"] += f", {n} episodes"
                except (OSError, ValueError):
                    pass
        else:
            cp = cps.get(key)
            if isinstance(cp, dict):
                step["time"] = cp.get("time")
                step["summary"] = _summary(key, cp)
                if cp.get("not_applicable"):
                    step["state"] = "skipped"
                elif key in forced and not cp.get("passed"):
                    step["state"] = "forced"
                else:
                    step["state"] = "passed" if cp.get("passed") else "failed"
            elif cp == "not_applicable" or (key in cps and cp is None):
                step["state"] = "skipped"
            step["approval"] = _approval(key, cp if isinstance(cp, dict) else None, decisions) if cp is not None else None
        steps.append(step)
    return {"group": group, "steps": steps}
