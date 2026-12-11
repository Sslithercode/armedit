import shutil

import yaml

from dashboard import paths


def _meta(tmp_path, with_setup):
    adapter = tmp_path / "tasks" / "so100_sort_ab12cd.py"
    adapter.parent.mkdir(parents=True)
    src = (paths.ROOT / "tasks" / "so100_sort.py").read_text(encoding="utf-8")
    adapter.write_text(src.replace('NAME = "so100_sort"', 'NAME = "so100_sort_ab12cd"'), encoding="utf-8")
    run = tmp_path / "runs" / "so100_sort_ab12cd"
    run.mkdir(parents=True)
    if with_setup:
        (run / "setup.json").write_text("{}", encoding="utf-8")
    d = tmp_path / "agent_runs" / "ab12cd"
    d.mkdir(parents=True)
    meta = {"id": "ab12cd", "adapter": "so100_sort_ab12cd", "adapter_path": str(adapter), "run_dir": str(run),
            "environment": "so100_sort", "request": "place red blocks in the right bin, whatever the colour"}
    (d / "meta.yaml").write_text(yaml.safe_dump(meta), encoding="utf-8")
    (tmp_path / "agent_runs" / "uploads").mkdir()


def test_agent_run_with_setup_is_listed(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "TASKS", dict(paths.TASKS))
    monkeypatch.setattr(paths, "AGENT_RUNS", tmp_path / "agent_runs")
    _meta(tmp_path, True)
    t = paths.refresh_tasks()
    e = t["so100_sort_ab12cd"]
    assert e["env"] == "so100_sort" and e["agent_run"] == "ab12cd" and e["run"].name == "so100_sort_ab12cd"
    assert e["label"] == "Sorting · place red blocks in the right bin, whate"
    assert t["so100_sort"]["agent_run"] is None and t["so100_stack"]["env"] == "so100_stack"
    shutil.rmtree(tmp_path / "tasks")
    assert "so100_sort_ab12cd" not in paths.refresh_tasks()


def test_agent_run_without_setup_is_not_listed(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "TASKS", dict(paths.TASKS))
    monkeypatch.setattr(paths, "AGENT_RUNS", tmp_path / "agent_runs")
    _meta(tmp_path, False)
    assert "so100_sort_ab12cd" not in paths.refresh_tasks()


def test_unparsable_meta_keeps_the_entry(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "TASKS", dict(paths.TASKS))
    monkeypatch.setattr(paths, "AGENT_RUNS", tmp_path / "agent_runs")
    _meta(tmp_path, True)
    assert "so100_sort_ab12cd" in paths.refresh_tasks()
    meta = tmp_path / "agent_runs" / "ab12cd" / "meta.yaml"
    meta.write_text("id: [unclosed", encoding="utf-8")
    assert "so100_sort_ab12cd" in paths.refresh_tasks()
    (tmp_path / "runs" / "so100_sort_ab12cd" / "setup.json").unlink()
    assert "so100_sort_ab12cd" in paths.refresh_tasks()
    meta.unlink()
    assert "so100_sort_ab12cd" not in paths.refresh_tasks()
