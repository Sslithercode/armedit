"""Launches Claude Code (headless) with the arm-edit-agent skill, follows its stream, pauses at the skill's two
approval points and resumes the same session with the presenter's answer.

One run = dashboard/agent_runs/<id>/ (meta.yaml, settings.json, baseline.json, inputs/, stream-<n>.jsonl per
segment). A segment is one `claude -p` process; its stdout goes straight to its stream file, so a server restart
loses nothing: recover() re-reads meta.yaml, watches a still-living process by pid, and marks a dead one
interrupted (or waiting / done / failed when its stream already ended with a result line).
The dashboard writes only under dashboard/agent_runs/.
"""
import ast
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import yaml

from dashboard import paths
from dashboard.agent import checklist, protect

ENVIRONMENTS = ("so100_sort", "so100_stack", "so100_transport")
NETWORK_SUFFIXES = (".pt", ".zip")
POLL = 2.0                      # seconds between pid checks for a process this server did not start
ID = re.compile(r"^[0-9a-f]{6}$")
UPLOAD_ID = re.compile(r"^[0-9a-f]{12}$")
PROMPT = Path(__file__).with_name("prompt.md")
PERMISSION_MODE = ["--permission-mode", "dontAsk"]   # never prompts: anything not allowed below is denied

ASK_ON = ("Ask setting: ask at approvals. At step 1 (confirming group.yaml) and step 7 (approving plan.yaml and "
          "its prediction) do not pass `--confirmed-by user` or `--approved-by user` yourself. Run group-check / "
          "plan-check without it first so the other checks are known, then end your turn with a final message whose "
          "first line is exactly `QUESTION: group` or `QUESTION: plan`, followed by the file (group.yaml, or plan.yaml "
          "with its prediction), the baseline numbers and your reasons, and stop there. The user's answer arrives as "
          "the next message: when it approves, re-run the check with `--confirmed-by user` / `--approved-by user` and "
          "go on; when it asks for a change, revise and ask again the same way.")
ASK_OFF = ("Ask setting: don't ask; use assumed. Nobody will answer during this run: at step 1 and step 7 pass "
           "`--confirmed-by assumed` / `--approved-by assumed` (the tools log it), and say in your report which "
           "approvals were assumed. Never end a turn with `QUESTION:`.")

_WIN = os.name == "nt"
_BELOW_NORMAL = 0x00004000
_NEW_GROUP = 0x00000200
_NO_WINDOW = 0x08000000
_FLAGS = (_BELOW_NORMAL | _NEW_GROUP | _NO_WINDOW) if _WIN else 0

_LOCK = threading.RLock()
_LIVE = {}           # run id -> pid of the segment this server is watching
_STREAM_CACHE = {}   # stream path -> ((size, mtime_ns), parsed)


class Busy(Exception):
    """The run (or another run) is not in a state that allows this action."""


# ---------------------------------------------------------------- small helpers

def _now():
    return datetime.now().isoformat(timespec="seconds")


def protect_roots():
    return protect.default_roots(paths.ROOT)


def _rel(p):
    p = Path(p)
    try:
        return p.resolve().relative_to(paths.ROOT.resolve()).as_posix()
    except ValueError:
        return p.resolve().as_posix()


def _folder(rid):
    if not isinstance(rid, str) or not ID.match(rid):
        raise KeyError(rid)
    return paths.AGENT_RUNS / rid


def _read_meta(d: Path):
    last = None
    for _ in range(20):   # a reader can meet the file mid-replace on Windows
        try:
            m = yaml.safe_load((d / "meta.yaml").read_text(encoding="utf-8"))
            if isinstance(m, dict):
                return m
        except FileNotFoundError:
            raise KeyError(d.name)
        except (OSError, yaml.YAMLError) as e:
            last = e
        time.sleep(0.02)
    raise OSError(f"cannot read {d / 'meta.yaml'}: {last}")


def load_meta(rid):
    return _read_meta(_folder(rid))


def _save_meta(d: Path, m):
    tmp = d / "meta.yaml.tmp"
    tmp.write_text(yaml.safe_dump(m, sort_keys=False, allow_unicode=True), encoding="utf-8")
    for i in range(50):
        try:
            os.replace(tmp, d / "meta.yaml")
            return
        except PermissionError:   # someone is reading it right now
            if i == 49:
                raise
            time.sleep(0.02)


def is_live(rid):
    return rid in _LIVE


def pid_alive(pid):
    if not pid:
        return False
    pid = int(pid)
    if _WIN:
        try:
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"], capture_output=True,
                                 text=True, timeout=15, creationflags=_NO_WINDOW).stdout
        except (OSError, subprocess.SubprocessError):
            return True     # unknown: keep watching rather than declare a live run dead
        return f'"{pid}"' in out
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _kill_tree(pid):
    if not pid:
        return
    if _WIN:
        subprocess.run(["taskkill", "/PID", str(int(pid)), "/T", "/F"], capture_output=True, timeout=30,
                       creationflags=_NO_WINDOW)
    else:
        import signal
        try:
            os.killpg(os.getpgid(int(pid)), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def _ask_rule(ask):
    return ASK_ON if ask else ASK_OFF


# ---------------------------------------------------------------- the command

def _claude_prefix():
    c = os.environ.get("DASHBOARD_CLAUDE", "claude")
    return [sys.executable, c] if c.lower().endswith(".py") else [c]


def claude_cmd(message, session=None, settings=None):
    """The claude command for one segment. CLAUDE = $DASHBOARD_CLAUDE or `claude` (a .py path runs with this
    Python: the tests' fake)."""
    cmd = [*_claude_prefix(), "-p", message, "--output-format", "stream-json", "--verbose"]
    if settings is not None:
        cmd += ["--settings", str(settings)]
    cmd += PERMISSION_MODE
    if session:
        cmd += ["--resume", session]
    return cmd


def _abs_rule(p):
    """A permission-rule path anchored at the filesystem root: C:/x/y -> //c/x/y (Claude Code's POSIX form)."""
    s = Path(p).resolve().as_posix()
    if re.match(r"^[A-Za-z]:/", s):
        s = "/" + s[0].lower() + s[2:]
    return "/" + s


def build_settings(rid, adapter_path, run_dir):
    root = paths.ROOT
    own = paths.AGENT_RUNS / rid
    allow = ["Bash(.venv/Scripts/python.exe .claude/skills/arm-edit-agent/scripts/ae.py *)",
             "Bash(ls *)", "Bash(cat *)", "Bash(head *)", "Bash(grep *)",   # no find: -delete / -exec
             f"Read({_abs_rule(root)}/**)",
             "Skill(arm-edit-agent)",
             f"Edit({_abs_rule(adapter_path)})", f"Edit({_abs_rule(run_dir)}/**)", f"Edit({_abs_rule(own)}/**)"]
    deny = []

    def entries(folder, skip=()):
        if not folder.is_dir():
            return
        for p in sorted(folder.iterdir()):
            if p.name in skip:
                continue
            deny.append(f"Edit({_abs_rule(p)}/**)" if p.is_dir() else f"Edit({_abs_rule(p)})")

    for name in ("models", "arm", ".claude"):
        deny.append(f"Edit({_abs_rule(root / name)}/**)")
    entries(root / "tasks")                       # every existing adapter (the new one is a new name)
    entries(root / "runs")                        # every existing run
    entries(root / "dashboard", skip=("agent_runs",))
    entries(paths.AGENT_RUNS, skip=(rid,))        # other launched runs, uploads
    for name in ("settings.json", "meta.yaml", "meta.yaml.tmp", "baseline.json", "stream-*", "message-*"):
        deny.append(f"Edit({_abs_rule(own)}/{name})")
    deny.append(f"Edit({_abs_rule(own)}/inputs/**)")
    deny += ["Bash(*train_bc*)", "Bash(*ScriptedExpert*)", "Bash(*edit-accept*)", "WebFetch", "WebSearch"]
    return {"permissions": {"defaultMode": "dontAsk", "allow": allow, "deny": deny}}


def env_description(environment):
    """The built-in adapter's DESCRIPTION, read without importing it (no MuJoCo load)."""
    src = (paths.ROOT / "tasks" / f"{environment}.py").read_text(encoding="utf-8")
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "DESCRIPTION" for t in node.targets):
            return ast.literal_eval(node.value)
    return ""


def build_prompt(meta):
    net = meta["network"]["path"]
    fields = {"adapter": meta["adapter"], "adapter_path": meta["adapter_path"], "run_dir": meta["run_dir"],
              "network_path": net, "loader": "load_sb3" if net.lower().endswith(".zip") else "load_torch",
              "environment": meta["environment"], "environment_module": f"arm/{meta['environment']}.py",
              "description": meta["description"], "request": meta["request"], "ask_rules": _ask_rule(meta["ask"]),
              "agent_dir": _rel(paths.AGENT_RUNS / meta["id"])}
    return PROMPT.read_text(encoding="utf-8").format(**fields)


# ---------------------------------------------------------------- stream parsing

def _tool_text(c):
    name, inp = c.get("name") or "tool", c.get("input") or {}
    if not isinstance(inp, dict):
        return str(name)
    if "command" in inp:
        return str(inp["command"])
    for k in ("file_path", "path", "skill", "pattern"):
        if k in inp:
            return f"{name} {inp[k]}"
    return f"{name} {json.dumps(inp, ensure_ascii=False)[:200]}"


def _result_text(content):
    if isinstance(content, list):
        content = "\n".join(str(x.get("text", "")) for x in content if isinstance(x, dict))
    s = str(content or "")
    return s if len(s) <= 600 else s[:600] + " ..."


def _parse_stream(path: Path):
    """{"actions", "session_id", "result"} from one stream file; bad or cut lines are skipped."""
    try:
        st = path.stat()
    except OSError:
        return {"actions": [], "session_id": None, "result": None}
    key = (st.st_size, st.st_mtime_ns)
    hit = _STREAM_CACHE.get(str(path))
    if hit and hit[0] == key:
        return hit[1]
    actions, sid, result = [], None, None
    with open(path, "rb") as f:
        raw = f.read()
    for line in raw.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if not isinstance(d, dict):
            continue
        sid = d.get("session_id") or sid
        t = d.get("timestamp") or d.get("written_at")
        typ = d.get("type")
        if typ == "result":
            result = d
            continue
        msg = d.get("message")
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        for c in content:
            if not isinstance(c, dict):
                continue
            if typ == "assistant" and c.get("type") == "text" and str(c.get("text", "")).strip():
                actions.append({"time": t, "kind": "text", "text": str(c["text"])})
            elif typ == "assistant" and c.get("type") == "tool_use":
                actions.append({"time": t, "kind": "command", "text": _tool_text(c)})
            elif typ == "user" and c.get("type") == "tool_result":
                actions.append({"time": t, "kind": "result", "text": _result_text(c.get("content"))})
    out = {"actions": actions, "session_id": sid, "result": result}
    _STREAM_CACHE[str(path)] = (key, out)
    return out


def _session_id(d, m):
    sid = m.get("session_id")
    for s in m.get("segments") or []:
        sid = _parse_stream(d / s["stream"])["session_id"] or sid
    return sid


# A marker line in the agent's final message, tolerating markdown around it: "**QUESTION: group**", "## CANNOT: ...".
_MD = r"[*_`]*"
QUESTION_LINE = re.compile(rf"^[ \t*#>_`]*QUESTION:{_MD}[ \t]*{_MD}(?:(group|plan)\b)?{_MD}[ \t:.\-]*", re.M | re.I)
CANNOT_LINE = re.compile(rf"^[ \t*#>_`]*CANNOT:{_MD}[ \t]*{_MD}", re.M | re.I)


def _around(text, m):
    """The agent's text before the marker line (its reasons) and the rest after the marker, joined."""
    before, after = text[:m.start()].strip(), text[m.end():].strip()
    return "\n\n".join(x for x in (before, after) if x)


def _outcome(result, rc):
    """(state, reason, question) for a segment that ended with this result line and exit code."""
    if result is None:
        return ("interrupted", None, None) if rc is None else ("failed", f"exited with code {rc} without a result", None)
    text = str(result.get("result") or "").strip()
    m = QUESTION_LINE.search(text)
    if m:
        kind = m.group(1).lower() if m.group(1) else None
        return "waiting", None, {"kind": kind, "text": _around(text, m)}
    m = CANNOT_LINE.search(text)
    if m:
        return "failed", _around(text, m), None
    if rc in (0, None) and not result.get("is_error"):
        return "done", None, None
    return "failed", (text[:500] if text else f"exited with code {rc}"), None


# ---------------------------------------------------------------- segments

def child_env():
    """The claude process's environment: not marked as nested in a Claude Code session, and with long Bash
    timeouts (ae.py steps such as dose curves run for many minutes in -p mode). A value already set is kept."""
    env = {k: v for k, v in os.environ.items() if k not in ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT")}
    env.setdefault("BASH_DEFAULT_TIMEOUT_MS", "600000")
    env.setdefault("BASH_MAX_TIMEOUT_MS", "3600000")
    return env


def _launch(d: Path, m, kind, message, session):
    """Start one segment (caller holds _LOCK). Saves meta as running, or failed when the CLI cannot start."""
    n = len(m["segments"]) + 1
    stream = f"stream-{n}.jsonl"
    (d / f"message-{n}.txt").write_text(message, encoding="utf-8")
    seg = {"kind": kind, "started": _now(), "ended": None, "exit_code": None, "stream": stream}
    m["segments"].append(seg)
    env = child_env()
    try:
        with open(d / stream, "wb") as out, open(d / f"stream-{n}.err", "wb") as err:
            p = subprocess.Popen(claude_cmd(message, session, d / "settings.json"), cwd=str(paths.ROOT),
                                 stdin=subprocess.DEVNULL, stdout=out, stderr=err, env=env, creationflags=_FLAGS,
                                 start_new_session=not _WIN)
    except OSError as e:
        seg["ended"] = _now()
        m.update(state="failed", pid=None, question=None, reason=f"could not start claude: {e}")
        _save_meta(d, m)
        return
    m.update(state="running", pid=p.pid, question=None, reason=None)
    _save_meta(d, m)
    _LIVE[m["id"]] = p.pid
    threading.Thread(target=lambda: _finish(d, n - 1, p.wait(), p.pid), daemon=True).start()


def _watch_pid(d, idx, pid):
    while pid_alive(pid):
        time.sleep(POLL)
    _finish(d, idx, None, pid)


def _finish(d: Path, idx, rc, pid):
    """A segment's process ended (rc None: exit code unknown, watched by pid). Record it and set the state."""
    rid = d.name
    with _LOCK:
        try:
            m = _read_meta(d)
            try:
                seg = m["segments"][idx]
                seg["ended"] = seg.get("ended") or _now()
                seg["exit_code"] = rc
                result = _parse_stream(d / seg["stream"])["result"]
                seg["result_text"] = str(result.get("result") or "") if result else None
                m["session_id"] = _session_id(d, m)
                if idx == len(m["segments"]) - 1:
                    if m["state"] == "running":
                        state, reason, question = _outcome(result, rc)
                        m.update(state=state, reason=reason, question=question)
                    m["pid"] = None
                try:
                    m["group"] = checklist._latest_group(paths.ROOT / m["run_dir"])
                    base = json.loads((d / "baseline.json").read_text(encoding="utf-8"))
                    excl = [paths.ROOT / m["adapter_path"], paths.ROOT / m["run_dir"]]
                    m["protection"] = {"changed": [_rel(p) for p in protect.changed(base, protect_roots(), excl)],
                                       "checked": _now()}
                except (OSError, ValueError) as e:
                    m["protection"] = {"changed": [], "checked": _now(), "error": str(e)}
                _save_meta(d, m)
            except Exception as e:   # never leave the run "running" with nobody watching it
                m.update(state="failed", reason=f"recording the segment end failed: {e}", pid=None, question=None)
                _save_meta(d, m)
        finally:
            if _LIVE.get(rid) == pid:
                _LIVE.pop(rid, None)


def _check_none_live():
    if _LIVE:
        raise Busy(f"run {next(iter(_LIVE))} is running")
    for r in runs():
        if r["state"] == "running":
            raise Busy(f"run {r['id']} is running")


# ---------------------------------------------------------------- public API

def _resolve_network(network):
    """(absolute source path, kind) for {"kind": "models", "name"} | {"kind": "upload", "id"}; ValueError if bad."""
    if not isinstance(network, dict):
        raise ValueError("network must be {kind, name|id}")
    kind = network.get("kind")
    if kind == "models":
        name = str(network.get("name") or "")
        if name not in list_networks():
            raise ValueError(f"unknown network {name!r}")
        return paths.ROOT / "models" / name, kind
    if kind == "upload":
        uid = str(network.get("id") or "")
        if UPLOAD_ID.match(uid):
            for suf in NETWORK_SUFFIXES:
                p = paths.AGENT_RUNS / "uploads" / f"{uid}{suf}"
                if p.is_file():
                    return p, kind
        raise ValueError(f"unknown upload {uid!r}")
    raise ValueError("network kind must be models or upload")


def list_networks():
    d = paths.ROOT / "models"
    return sorted(p.name for p in d.iterdir() if p.is_file() and p.suffix.lower() in NETWORK_SUFFIXES) if d.is_dir() else []


def start(network, description, environment, request, ask) -> str:
    description, request = str(description or "").strip(), str(request or "").strip()
    if not description:
        raise ValueError("the description is empty")
    if not request:
        raise ValueError("the edit request is empty")
    if environment not in ENVIRONMENTS:
        raise ValueError(f"unknown environment {environment!r}")
    src, kind = _resolve_network(network)
    with _LOCK:
        _check_none_live()
        while True:
            rid = secrets.token_hex(3)
            adapter = f"{environment}_{rid}"
            if not ((paths.AGENT_RUNS / rid).exists() or (paths.ROOT / "tasks" / f"{adapter}.py").exists()
                    or (paths.ROOT / "runs" / adapter).exists()):
                break
        d = paths.AGENT_RUNS / rid
        d.mkdir(parents=True)
        try:
            if kind == "upload":
                (d / "inputs").mkdir()
                net = d / "inputs" / src.name
                shutil.copy2(src, net)
            else:
                net = src
            adapter_path, run_dir = paths.ROOT / "tasks" / f"{adapter}.py", paths.ROOT / "runs" / adapter
            m = {"id": rid, "created": _now(), "network": {"kind": kind, "path": _rel(net)},
                 "description": description, "environment": environment, "request": request, "ask": bool(ask),
                 "adapter": adapter, "adapter_path": f"tasks/{adapter}.py", "run_dir": f"runs/{adapter}",
                 "group": None, "session_id": None, "pid": None, "state": "starting", "reason": None,
                 "question": None, "segments": []}
            base = protect.snapshot(protect_roots(), [adapter_path, run_dir])
            (d / "baseline.json").write_text(json.dumps(base), encoding="utf-8")
            (d / "settings.json").write_text(json.dumps(build_settings(rid, adapter_path, run_dir), indent=2),
                                             encoding="utf-8")
            prompt = build_prompt(m)
            _save_meta(d, m)
        except BaseException:
            shutil.rmtree(d, ignore_errors=True)
            raise
        _launch(d, m, "start", prompt, None)
    return rid


def answer(rid, action, text="") -> None:
    if action not in ("approve", "change", "approve_all"):
        raise ValueError(f"unknown action {action!r}")
    text = str(text or "").strip()
    if action == "change" and not text:
        raise ValueError("a change needs its text")
    d = _folder(rid)
    with _LOCK:
        m = _read_meta(d)
        if m["state"] != "waiting" or rid in _LIVE:
            raise Busy(f"run {rid} is {m['state']}, not waiting for an answer")
        _check_none_live()
        if not m.get("session_id"):
            raise ValueError("no session to resume")
        if action == "approve_all":
            m["ask"] = False
        kind = (m.get("question") or {}).get("kind")
        what = {"group": "group.yaml", "plan": "plan and its prediction"}.get(kind, "approval")
        flag = {"group": "`--confirmed-by user` (group-check)", "plan": "`--approved-by user` (plan-check)"}.get(
            kind, "`--confirmed-by user` / `--approved-by user` (whichever this approval is)")
        if action == "approve":
            body = f"The user approves this {what}. Record it with {flag} and go on."
        elif action == "approve_all":
            body = (f"The user approves this {what}: record it with {flag}. The user will not be asked again in this "
                    "run: record later approvals as assumed, as the ask setting says.")
            if text:
                body += f"\n\nThe user adds:\n\n{text}"
        else:
            body = (f"The user does not approve this {what} yet and asks for a change:\n\n{text}\n\nRevise it, then "
                    f"ask again at this approval the same way (end your turn with `QUESTION: {kind or 'group'}`).")
        _launch(d, m, "answer", f"{_ask_rule(m['ask'])}\n\n{body}", m["session_id"])


def stop(rid) -> None:
    d = _folder(rid)
    with _LOCK:
        m = _read_meta(d)
        if m["state"] not in ("running", "waiting"):
            raise Busy(f"run {rid} is {m['state']}")
        pid = m.get("pid") if m["state"] == "running" else None
        m.update(state="stopped", question=None)
        _save_meta(d, m)
        if pid:
            _kill_tree(pid)


def continue_run(rid) -> None:
    d = _folder(rid)
    with _LOCK:
        m = _read_meta(d)
        if m["state"] not in ("stopped", "interrupted", "done", "failed"):
            raise Busy(f"run {rid} is {m['state']}; only a stopped, interrupted, done or failed run can continue")
        _check_none_live()
        sid = _session_id(d, m)
        m["session_id"] = sid
        if sid:
            msg = (f"{_ask_rule(m['ask'])}\n\nContinue where you stopped: run `status --group <g>` (or check "
                   "setup) to see where you are, then go on with the same instructions.")
        else:   # the first segment died before a session existed: start the job again from its prompt
            msg = build_prompt(m)
        _launch(d, m, "continue", msg, sid)


def recover() -> None:
    """Server start: a running run whose process is gone gets its ending from its stream (interrupted when it has
    none); one whose process lives is watched again."""
    if not paths.AGENT_RUNS.is_dir():
        return
    for meta in sorted(paths.AGENT_RUNS.glob("*/meta.yaml")):
        d = meta.parent
        if not ID.match(d.name) or d.name in _LIVE:
            continue
        try:
            m = _read_meta(d)
        except (KeyError, OSError):
            continue
        if m.get("state") == "starting":   # the server stopped between saving the run and launching it
            m.update(state="interrupted", pid=None)
            _save_meta(d, m)
            continue
        if m.get("state") != "running" or not m.get("segments"):
            continue
        idx, pid = len(m["segments"]) - 1, m.get("pid")
        if pid and pid_alive(pid):
            _LIVE[d.name] = pid
            threading.Thread(target=_watch_pid, args=(d, idx, pid), daemon=True).start()
        else:
            _finish(d, idx, None, pid)


def _edit_of(m):
    run = paths.ROOT / m["run_dir"]
    eds = list(run.glob("groups/*/edits/*/policy_edited.pt")) if run.is_dir() else []
    if not eds:
        return None
    p = max(eds, key=lambda x: x.stat().st_mtime)
    try:
        card = yaml.safe_load((p.parent / "edit_card.yaml").read_text(encoding="utf-8")) or {}
        passed = bool(card.get("passed")) if isinstance(card, dict) and "passed" in card else None
    except (OSError, yaml.YAMLError):
        passed = None   # no edit card yet: edit-check has not run
    return {"task": m["adapter"], "group": p.parents[2].name, "edit": p.parent.name, "passed": passed}


def view(rid) -> dict:
    d = _folder(rid)
    m = _read_meta(d)
    cl = checklist.build(paths.ROOT / m["run_dir"], None)
    actions = []
    for s in m.get("segments") or []:
        actions += _parse_stream(d / s["stream"])["actions"]
    segs = m.get("segments") or []
    final = segs[-1].get("result_text") if segs and m.get("state") in ("done", "failed") else None
    return {**m, "session_id": _session_id(d, m), "group": cl["group"] or m.get("group"), "checklist": cl,
            "final_text": final,
            "actions": actions, "protection": m.get("protection") or {"changed": []}, "edit": _edit_of(m),
            "live": rid in _LIVE}


def runs() -> list:
    out = []
    if not paths.AGENT_RUNS.is_dir():
        return out
    for meta in paths.AGENT_RUNS.glob("*/meta.yaml"):
        if not ID.match(meta.parent.name):
            continue
        try:
            m = _read_meta(meta.parent)
        except (KeyError, OSError):
            continue
        out.append({k: m.get(k) for k in ("id", "state", "request", "environment", "created")})
    return sorted(out, key=lambda r: str(r["created"] or ""), reverse=True)
