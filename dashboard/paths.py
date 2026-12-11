"""Project paths shared by the dashboard modules."""
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILL_SCRIPTS = ROOT / ".claude" / "skills" / "arm-edit-agent" / "scripts"
if str(SKILL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SKILL_SCRIPTS))

ENV_LABELS = {"so100_sort": "Sorting", "so100_stack": "Stacking", "so100_transport": "Transport"}
TASKS = {
    name: {"label": label, "adapter": ROOT / "tasks" / f"{name}.py", "run": ROOT / "runs" / name,
           "env": name, "agent_run": None}
    for name, label in ENV_LABELS.items()
}
SAVED = ROOT / "dashboard" / "saved"
EXPLANATIONS = ROOT / "dashboard" / "explanations"
AGENT_RUNS = ROOT / "dashboard" / "agent_runs"


_LOCK = threading.Lock()


def refresh_tasks():
    """Update paths.TASKS in place: the built-in entries as they are, plus one entry per launched agent run
    (dashboard/agent_runs/<id>/meta.yaml) whose adapter file and run_dir/setup.json exist. An entry is dropped only
    when its meta.yaml or adapter file is gone; a meta that cannot be read right now (being rewritten) or a missing
    setup.json keeps the entry as it was. Returns paths.TASKS."""
    import yaml
    new = {}
    for meta in sorted(AGENT_RUNS.glob("*/meta.yaml")):
        try:
            m = yaml.safe_load(meta.read_text(encoding="utf-8"))
            name, env = str(m["adapter"]), str(m["environment"])
            adapter, run = ROOT / str(m["adapter_path"]), ROOT / str(m["run_dir"])
        except (OSError, UnicodeDecodeError, yaml.YAMLError, KeyError, TypeError):
            continue                                 # unreadable now: the previous entry stays
        if env not in ENV_LABELS or name in ENV_LABELS or not adapter.is_file():
            continue
        if not (run / "setup.json").is_file():
            continue
        request = " ".join(str(m.get("request") or "").split())[:40]
        new[name] = {"label": f"{ENV_LABELS[env]} · {request}" if request else ENV_LABELS[env],
                     "adapter": adapter, "run": run, "env": env, "agent_run": str(m.get("id") or meta.parent.name)}
    with _LOCK:
        for k, v in list(TASKS.items()):
            if v.get("agent_run") and k not in new and not (
                    (AGENT_RUNS / v["agent_run"] / "meta.yaml").is_file() and v["adapter"].is_file()):
                del TASKS[k]
        TASKS.update(new)
    return TASKS
