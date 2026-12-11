"""Agent runner and its endpoints, driven by tests/fake_claude.py (never the real CLI). Nothing is written under
runs/, tasks/ or models/: paths.AGENT_RUNS points at a tmp dir and the protection roots at a tmp tree."""
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from dashboard import paths
from dashboard.agent import protect, runner

FAKE = Path(__file__).with_name("fake_claude.py")
NET = {"kind": "models", "name": "so100_sort_bc.pt"}
DESC = "An SO-100 robot arm sorts blocks by color."
REQ = "send red blocks to the right bin and blue to the left; it's just a swap of the color input"


@pytest.fixture
def fake(tmp_path, monkeypatch):
    runs = tmp_path / "agent_runs"
    runs.mkdir()
    fdir = tmp_path / "fake"
    fdir.mkdir()
    prot = tmp_path / "prot"
    (prot / "runs").mkdir(parents=True)
    monkeypatch.setattr(paths, "AGENT_RUNS", runs)
    monkeypatch.setattr(runner, "protect_roots", lambda: [prot / "runs"])
    monkeypatch.setattr(runner, "POLL", 0.2)
    monkeypatch.setenv("DASHBOARD_CLAUDE", str(FAKE))
    monkeypatch.setenv("FAKE_CLAUDE_DIR", str(fdir))

    def script(*endings):
        (fdir / "script.json").write_text(json.dumps(list(endings)), encoding="utf-8")

    def argv():
        p = fdir / "argv.jsonl"
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []

    yield {"script": script, "argv": argv, "runs": runs, "dir": fdir}
    for m in runs.glob("*/meta.yaml"):   # never leave a fake process behind
        meta = yaml.safe_load(m.read_text(encoding="utf-8"))
        if meta.get("state") in ("running",) and meta.get("pid"):
            runner._kill_tree(meta["pid"])
    t0 = time.time()
    while runner._LIVE and time.time() - t0 < 10:
        time.sleep(0.1)
    runner._LIVE.clear()


def wait_state(rid, *states, timeout=20):
    t0 = time.time()
    while time.time() - t0 < timeout:
        m = runner.load_meta(rid)
        if m["state"] in states and not runner.is_live(rid):
            return m
        time.sleep(0.1)
    raise AssertionError(f"state {runner.load_meta(rid)['state']!r}, wanted {states}")


def start(ask=True):
    return runner.start(NET, DESC, "so100_sort", REQ, ask)


def message(av):
    return av[av.index("-p") + 1]


def test_start_question_answer_done(fake):
    fake["script"]({"result": "QUESTION: group\ngroup.yaml: color_choice ...\nReasons: ..."}, {"result": "Edit verified."})
    rid = start()
    m = runner.load_meta(rid)
    assert m["state"] == "running" and len(rid) == 6
    assert m["adapter"] == f"so100_sort_{rid}" and m["adapter_path"] == f"tasks/so100_sort_{rid}.py"
    assert m["run_dir"] == f"runs/so100_sort_{rid}" and m["network"] == {"kind": "models", "path": "models/so100_sort_bc.pt"}
    m = wait_state(rid, "waiting")
    assert m["question"]["kind"] == "group" and "color_choice" in m["question"]["text"]
    assert m["session_id"]
    first = fake["argv"]()[0]
    assert "--resume" not in first and "--output-format" in first and "--settings" in first
    assert "--permission-mode" in first
    assert REQ in message(first) and DESC in message(first)
    runner.answer(rid, "approve", "")
    m = wait_state(rid, "done")
    second = fake["argv"]()[1]
    assert second[second.index("--resume") + 1] == m["session_id"]
    assert message(second).startswith("Ask setting: ask at approvals")
    assert [s["kind"] for s in m["segments"]] == ["start", "answer"]
    assert all(s["exit_code"] == 0 and s["ended"] for s in m["segments"])
    v = runner.view(rid)
    kinds = {a["kind"] for a in v["actions"]}
    assert kinds == {"text", "command", "result"}
    assert any(a["text"] == "ls tasks" for a in v["actions"] if a["kind"] == "command")
    assert [s["key"] for s in v["checklist"]["steps"]][0] == "setup"
    assert v["protection"]["changed"] == [] and v["edit"] is None


def test_approve_all_turns_ask_off(fake):
    fake["script"]({"result": "QUESTION: plan\nplan.yaml ..."}, {"result": "done"})
    rid = start()
    wait_state(rid, "waiting")
    runner.answer(rid, "approve_all", "")
    assert runner.load_meta(rid)["ask"] is False
    wait_state(rid, "done")
    assert message(fake["argv"]()[1]).startswith("Ask setting: don't ask; use assumed")


def test_change_sends_text(fake):
    fake["script"]({"result": "QUESTION: group\n..."}, {"result": "done"})
    rid = start()
    wait_state(rid, "waiting")
    with pytest.raises(ValueError):
        runner.answer(rid, "change", "  ")
    runner.answer(rid, "change", "use only red blocks")
    wait_state(rid, "done")
    assert "use only red blocks" in message(fake["argv"]()[1])


def test_second_answer_refused(fake):
    fake["script"]({"result": "QUESTION: group\n..."}, {"result": "done", "sleep": 2})
    rid = start()
    wait_state(rid, "waiting")
    runner.answer(rid, "approve", "")
    with pytest.raises(runner.Busy):
        runner.answer(rid, "approve", "")
    wait_state(rid, "done")
    assert len(fake["argv"]()) == 2


def test_second_answer_refused_api(fake):
    from fastapi.testclient import TestClient
    from dashboard import server
    c = TestClient(server.app)
    fake["script"]({"result": "QUESTION: plan\n..."}, {"result": "done", "sleep": 2})
    rid = start()
    wait_state(rid, "waiting")
    assert c.post(f"/api/agent/{rid}/answer", json={"action": "approve", "text": ""}).status_code == 200
    assert c.post(f"/api/agent/{rid}/answer", json={"action": "approve", "text": ""}).status_code == 409
    wait_state(rid, "done")
    assert len(fake["argv"]()) == 2


def test_cannot_fails_with_reason(fake):
    fake["script"]({"result": "CANNOT: network is not an MLP"})
    rid = start()
    m = wait_state(rid, "failed")
    assert m["reason"] == "network is not an MLP"


def test_error_exit_fails(fake):
    fake["script"]({"result": "boom", "exit": 1, "is_error": True})
    rid = start()
    assert wait_state(rid, "failed")["segments"][0]["exit_code"] == 1


def test_stop_and_continue(fake):
    fake["script"]({"hang": True}, {"result": "done"})
    rid = start()
    t0 = time.time()
    while not runner.view(rid)["session_id"] and time.time() - t0 < 10:
        time.sleep(0.1)
    pid = runner.load_meta(rid)["pid"]
    runner.stop(rid)
    m = wait_state(rid, "stopped")
    assert not runner.pid_alive(pid)
    assert m["session_id"]
    runner.continue_run(rid)
    assert runner.load_meta(rid)["state"] == "running"
    m = wait_state(rid, "done")
    second = fake["argv"]()[1]
    assert second[second.index("--resume") + 1] == m["session_id"]
    assert m["segments"][-1]["kind"] == "continue"


def _dead_pid():
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def _write_run(runs, rid, state, pid, stream_lines):
    d = runs / rid
    d.mkdir()
    (d / "stream-1.jsonl").write_text("".join(json.dumps(x) + "\n" for x in stream_lines), encoding="utf-8")
    meta = {"id": rid, "created": "2026-12-01T10:00:00", "network": {"kind": "models", "path": "models/so100_sort_bc.pt"},
            "description": DESC, "environment": "so100_sort", "request": REQ, "ask": True,
            "adapter": f"so100_sort_{rid}", "adapter_path": f"tasks/so100_sort_{rid}.py", "run_dir": f"runs/so100_sort_{rid}",
            "group": None, "session_id": None, "pid": pid, "state": state, "reason": None, "question": None,
            "segments": [{"kind": "start", "started": "2026-12-01T10:00:00", "ended": None, "exit_code": None,
                          "stream": "stream-1.jsonl"}]}
    (d / "meta.yaml").write_text(yaml.safe_dump(meta), encoding="utf-8")
    (d / "baseline.json").write_text("{}", encoding="utf-8")


def test_recover_after_restart(fake):
    init = {"type": "system", "subtype": "init", "session_id": "s-1"}
    q = {"type": "result", "is_error": False, "result": "QUESTION: plan\nplan.yaml", "session_id": "s-1"}
    _write_run(fake["runs"], "aaaaaa", "running", _dead_pid(), [init])
    _write_run(fake["runs"], "bbbbbb", "running", _dead_pid(), [init, q])
    _write_run(fake["runs"], "cccccc", "waiting", None, [init, q])
    live = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3)"])
    _write_run(fake["runs"], "dddddd", "running", live.pid, [init])
    runner.recover()
    assert runner.load_meta("aaaaaa")["state"] == "interrupted"
    assert runner.load_meta("aaaaaa")["session_id"] == "s-1"
    b = runner.load_meta("bbbbbb")
    assert b["state"] == "waiting" and b["question"]["kind"] == "plan"
    assert runner.load_meta("cccccc")["state"] == "waiting"
    assert runner.load_meta("dddddd")["state"] == "running" and runner.is_live("dddddd")
    live.wait()
    m = wait_state("dddddd", "interrupted", timeout=10)
    assert m["segments"][0]["ended"]


def test_bad_stream_line_skipped(fake):
    init = {"type": "system", "subtype": "init", "session_id": "s-1"}
    txt = {"type": "assistant", "message": {"content": [{"type": "text", "text": "hello"}]}}
    _write_run(fake["runs"], "eeeeee", "interrupted", None, [init, txt])
    p = fake["runs"] / "eeeeee" / "stream-1.jsonl"
    with open(p, "a", encoding="utf-8") as f:
        f.write("not json at all\n")
        f.write('{"type": "assistant", "message": {"content": [{"type": "te')
    v = runner.view("eeeeee")
    assert [a["text"] for a in v["actions"]] == ["hello"]


def test_only_one_live_run(fake):
    from fastapi.testclient import TestClient
    from dashboard import server
    fake["script"]({"hang": True})
    rid = start()
    with pytest.raises(runner.Busy):
        start()
    c = TestClient(server.app)
    r = c.post("/api/agent/start", json={"network": NET, "description": DESC, "environment": "so100_sort",
                                         "request": REQ, "ask": True})
    assert r.status_code == 409
    runner.stop(rid)
    wait_state(rid, "stopped")


def test_start_bad_input_422(fake):
    from fastapi.testclient import TestClient
    from dashboard import server
    c = TestClient(server.app)
    ok = {"network": NET, "description": DESC, "environment": "so100_sort", "request": REQ, "ask": True}
    for bad in ({"request": " "}, {"description": ""}, {"environment": "so100_fly"},
                {"network": {"kind": "models", "name": "nope.pt"}}, {"network": {"kind": "models", "name": "../x.pt"}},
                {"network": {"kind": "upload", "id": "ffffffffffff"}}):
        assert c.post("/api/agent/start", json={**ok, **bad}).status_code == 422, bad
    assert list(fake["runs"].glob("*/meta.yaml")) == []


def test_options(fake):
    from fastapi.testclient import TestClient
    from dashboard import server
    o = TestClient(server.app).get("/api/agent/options").json()
    assert "so100_sort_bc.pt" in o["networks"]
    env = {e["id"]: e for e in o["environments"]}
    assert set(env) == {"so100_sort", "so100_stack", "so100_transport"}
    assert env["so100_sort"]["description"].startswith("An SO-100 robot arm picks up a block")


def test_settings_and_prompt(fake):
    fake["script"]({"result": "done"})
    rid = start(ask=False)
    d = fake["runs"] / rid
    s = json.loads((d / "settings.json").read_text(encoding="utf-8"))
    allow, deny = s["permissions"]["allow"], s["permissions"]["deny"]
    assert "Bash(.venv/Scripts/python.exe .claude/skills/arm-edit-agent/scripts/ae.py *)" in allow
    assert any(r.endswith(f"/tasks/so100_sort_{rid}.py)") and r.startswith("Edit(") for r in allow)
    assert any(r.startswith("Edit(") and r.endswith("/tasks/so100_sort.py)") for r in deny)
    assert any("train_bc" in r for r in deny) and not any(r.startswith("Write(") for r in allow + deny)
    assert not any(r.startswith("Bash(find") for r in allow)   # find -delete / -exec would bypass Edit denies
    wait_state(rid, "done")
    msg = message(fake["argv"]()[0])
    assert msg == (d / "message-1.txt").read_text(encoding="utf-8")
    assert "Ask setting: don't ask; use assumed" in msg and "load_torch" in msg
    assert f"tasks/so100_sort_{rid}.py" in msg and "tasks/so100_sort.py" in msg and "redefines" in msg
    assert "{" + "request}" not in msg and REQ in msg


def test_protection_flags_changed_file(tmp_path):
    root = tmp_path / "runs"
    (root / "keep").mkdir(parents=True)
    (root / "mine").mkdir()
    a = root / "keep" / "a.txt"
    a.write_text("1", encoding="utf-8")
    (root / "keep" / "b.txt").write_text("1", encoding="utf-8")
    excl = [root / "mine"]
    base = protect.snapshot([root], excl)
    (root / "mine" / "new.txt").write_text("x", encoding="utf-8")
    (root / "keep" / "__pycache__").mkdir()
    (root / "keep" / "__pycache__" / "x.pyc").write_bytes(b"0")
    assert protect.changed(base, [root], excl) == []
    a.write_text("22", encoding="utf-8")
    (root / "keep" / "b.txt").unlink()
    (root / "keep" / "c.txt").write_text("x", encoding="utf-8")
    ch = protect.changed(base, [root], excl)
    assert sorted(Path(p).name for p in ch) == ["a.txt", "b.txt", "c.txt"]


def test_upload_rejects_other_types(fake):
    from fastapi.testclient import TestClient
    from dashboard import server
    c = TestClient(server.app)
    r = c.post("/api/agent/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 422
    r = c.post("/api/agent/upload", files={"file": ("my net.pt", b"\x80\x02fake", "application/octet-stream")})
    assert r.status_code == 200
    up = r.json()
    assert up["name"] == "my net.pt"
    stored = list((fake["runs"] / "uploads").iterdir())
    assert [p.name for p in stored] == [up["upload_id"] + ".pt"]
    fake["script"]({"result": "done"})
    rid = runner.start({"kind": "upload", "id": up["upload_id"]}, DESC, "so100_sort", REQ, True)
    m = runner.load_meta(rid)
    assert m["network"]["kind"] == "upload" and m["network"]["path"].endswith(f"{rid}/inputs/{up['upload_id']}.pt")
    assert (fake["runs"] / rid / "inputs" / f"{up['upload_id']}.pt").read_bytes() == b"\x80\x02fake"
    wait_state(rid, "done")


def test_settings_schema_shape(tmp_path, monkeypatch):
    """The shape the real CLI (2.1.333) loaded in the Round 1 smoke test: only permissions.{defaultMode, allow, deny};
    rules are Tool or Tool(specifier); file rules are Edit/Read (Write(...) never matches) anchored with //<drive>/."""
    import re
    monkeypatch.setattr(paths, "AGENT_RUNS", tmp_path / "agent_runs")
    s = runner.build_settings("zz0000", paths.ROOT / "tasks" / "so100_sort_zz0000.py", paths.ROOT / "runs" / "so100_sort_zz0000")
    json.loads(json.dumps(s))
    assert set(s) == {"permissions"} and set(s["permissions"]) == {"defaultMode", "allow", "deny"}
    assert s["permissions"]["defaultMode"] in ("acceptEdits", "auto", "bypassPermissions", "manual", "dontAsk", "plan")
    assert s["permissions"]["defaultMode"] == "dontAsk" and runner.PERMISSION_MODE == ["--permission-mode", "dontAsk"]
    rule = re.compile(r"^(Bash|Read|Edit|Skill|WebFetch|WebSearch)(\((?P<spec>[^()]+)\))?$")
    for r in s["permissions"]["allow"] + s["permissions"]["deny"]:
        m = rule.match(r)
        assert m, r
        if r.startswith(("Edit(", "Read(")):
            assert re.match(r"^//([a-z]/|[^/])", m.group("spec")), r   # absolute, POSIX form, lowercase drive
    assert len(set(s["permissions"]["allow"])) == len(s["permissions"]["allow"])


def test_prompt_names_no_task_specifics():
    """The prompt must not hint at any task's mechanism: no input, color, bin or outcome names (only the user's
    own request text, filled in at run time, may carry a hint)."""
    import re
    texts = [runner.PROMPT.read_text(encoding="utf-8"), runner.ASK_ON, runner.ASK_OFF]
    for t in texts:
        for w in ("color", "red", "blue", "bin", "wrong_bin", "block_is_red", "swap"):
            assert not re.search(rf"\b{w}\b", t, re.I), w
    assert "find" not in re.findall(r"`(\w+)`", texts[0])


def test_outcome_tolerates_markdown_and_preamble():
    st, _, q = runner._outcome({"result": "**QUESTION: group**\ngroup.yaml: color_choice\nReasons: r"}, 0)
    assert st == "waiting" and q["kind"] == "group" and "color_choice" in q["text"]
    st, _, q = runner._outcome({"result": "Preamble.\n\nQUESTION: plan\nplan.yaml with prediction"}, 0)
    assert st == "waiting" and q["kind"] == "plan"
    assert "Preamble." in q["text"] and "plan.yaml with prediction" in q["text"]
    st, _, q = runner._outcome({"result": "## QUESTION: plan\nx"}, 0)
    assert st == "waiting" and q["kind"] == "plan"
    st, reason, _ = runner._outcome({"result": "I looked.\n\n**CANNOT:** network is not an MLP"}, 0)
    assert st == "failed" and "network is not an MLP" in reason and "I looked." in reason
    assert runner._outcome({"result": "Done. No question here."}, 0) == ("done", None, None)


def test_continue_after_done(fake):
    fake["script"]({"result": "Finished without an edit."}, {"result": "done again"})
    rid = start()
    m = wait_state(rid, "done")
    assert runner.view(rid)["final_text"] == "Finished without an edit."
    runner.continue_run(rid)
    m = wait_state(rid, "done")
    second = fake["argv"]()[1]
    assert second[second.index("--resume") + 1] == m["session_id"]
    assert m["segments"][-1]["kind"] == "continue"
    assert runner.view(rid)["final_text"] == "done again"


def test_recover_starting_is_interrupted(fake):
    _write_run(fake["runs"], "ffffff", "starting", None, [])
    runner.recover()
    assert runner.load_meta("ffffff")["state"] == "interrupted"


def test_child_env_has_long_bash_timeouts(monkeypatch):
    monkeypatch.delenv("BASH_DEFAULT_TIMEOUT_MS", raising=False)
    monkeypatch.setenv("CLAUDECODE", "1")
    env = runner.child_env()
    assert env["BASH_DEFAULT_TIMEOUT_MS"] == "600000" and env["BASH_MAX_TIMEOUT_MS"] == "3600000"
    assert "CLAUDECODE" not in env
    monkeypatch.setenv("BASH_DEFAULT_TIMEOUT_MS", "5")
    assert runner.child_env()["BASH_DEFAULT_TIMEOUT_MS"] == "5"


def test_edit_of_reports_edit_check():
    e = runner._edit_of({"run_dir": "runs/so100_sort", "adapter": "so100_sort"})
    card = yaml.safe_load((paths.ROOT / "runs/so100_sort/groups" / e["group"] / "edits" / e["edit"] / "edit_card.yaml")
                          .read_text(encoding="utf-8"))
    assert e["passed"] is (bool(card["passed"]) if "passed" in card else None)   # None: edit-check never ran
