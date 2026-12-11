import datetime
import json
import shutil

import pytest
import yaml

from dashboard import paths, verify
from armedit import policy as policy_mod
from armedit.task import Task  # noqa: E402


def save_copy_of_stack_edit(tmp_path, name="verify_test"):
    """A saved edit as the dashboard's save endpoint writes it: policy.pt + record.yaml."""
    src = paths.TASKS["so100_stack"]["run"] / "groups" / "placement" / "edits" / "left_1cm"
    plan = yaml.safe_load((src / "plan.yaml").read_text(encoding="utf-8"))
    saved = tmp_path / name
    saved.mkdir()
    policy_mod.save_torch(policy_mod.load_torch(src / "policy_edited.pt"), saved / "policy.pt")
    record = {"task": "so100_stack", "group": "placement", "source_edit": "left_1cm", "ops": plan["ops"],
              "values": {"op:0": plan["ops"][0]["amount"]},
              "created": datetime.datetime.now().isoformat(timespec="seconds"), "status": "unverified"}
    (saved / "record.yaml").write_text(yaml.safe_dump(record, sort_keys=False), encoding="utf-8")
    return saved


def snapshot_mtimes(root):
    return {str(p): (p.stat().st_mtime_ns, p.stat().st_size) for p in root.rglob("*") if p.is_file()}


@pytest.mark.slow
def test_verify_saved_stack_edit_writes_only_under_saved(tmp_path):
    saved = save_copy_of_stack_edit(tmp_path)
    before = snapshot_mtimes(paths.ROOT / "runs")
    r = verify.verify(saved)
    assert r["status"] in ("verified", "failed"), r["log"]
    assert (saved / "verify.json").exists()
    assert set(r) >= {"status", "failed_checks", "weak_checks", "edit_card", "log"}
    assert snapshot_mtimes(paths.ROOT / "runs") == before
    assert not (saved / "verify_run" / "groups" / "placement" / "edits" / "left_1cm").exists()
    print(r["status"], r["failed_checks"], r["weak_checks"])


# ---- fast tests (no rollouts)

class _P:
    def __init__(self, out, rc=0):
        self.stdout, self.stderr, self.returncode = out, "", rc


def _fake_ae(step_results):
    def fake(args, run_dir, adapter, log):
        return _P(json.dumps(step_results[args[0]]))
    return fake


OK = {"passed": True, "failed": [], "weak_checks": []}


def test_request_and_plan_check_failures_make_status_failed(tmp_path, monkeypatch):
    saved = save_copy_of_stack_edit(tmp_path)
    monkeypatch.setattr(verify, "_ae", _fake_ae({
        "request-check": {"passed": False, "failed": ["r1"]},
        "plan-check": {"passed": False, "failed": ["in_range"]},
        "edit-check": OK}))
    r = verify.verify(saved)
    assert r["status"] == "failed"
    assert "request-check: r1" in r["failed_checks"] and "plan-check: in_range" in r["failed_checks"]
    assert "saved_weights_match_ops" not in r["failed_checks"]


def test_weight_mismatch_is_failed(tmp_path, monkeypatch):
    saved = save_copy_of_stack_edit(tmp_path)
    base = Task(paths.TASKS["so100_stack"]["adapter"]).load_policy()
    policy_mod.save_torch(base, saved / "policy.pt")          # the unedited weights, not the saved ops'
    monkeypatch.setattr(verify, "_ae", _fake_ae({"request-check": OK, "plan-check": OK, "edit-check": OK}))
    r = verify.verify(saved)
    assert r["status"] == "failed" and "saved_weights_match_ops" in r["failed_checks"]


def test_prediction_interpolated_on_real_card():
    src = paths.TASKS["so100_stack"]["run"] / "groups" / "placement" / "edits" / "left_1cm"
    plan = yaml.safe_load((src / "plan.yaml").read_text(encoding="utf-8"))
    req = yaml.safe_load((src / "request.yaml").read_text(encoding="utf-8"))
    p = verify.predict("so100_stack", "placement", req, plan, [dict(plan["ops"][0], amount=-0.0075)])
    assert p["place_dx"] == pytest.approx(0.0069)             # exactly a curve row
    p = verify.predict("so100_stack", "placement", req, plan, [dict(plan["ops"][0], amount=-0.00625)])
    assert p["place_dx"] == pytest.approx((0.0053 + 0.0069) / 2, abs=1e-4)
    p = verify.predict("so100_stack", "placement", req, plan, [dict(plan["ops"][0], amount=-0.05)])
    assert p["place_dx"] == pytest.approx(0.0164)             # clamped to the curve's range
    assert p["return_frac"] == plan["prediction"]["return_frac"]
