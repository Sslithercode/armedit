import shutil

import yaml

from dashboard import content, paths


def test_list_tasks_has_builtin_tasks_and_known_edits():
    """The three built-in tasks are listed with their known edits; later runs may add more edits (or agent tasks)."""
    t = {x["task"]: x for x in content.list_tasks()}
    assert {"so100_sort", "so100_stack", "so100_transport"} <= set(t)
    assert ("placement", "left_1cm") in [(e["group"], e["edit"]) for e in t["so100_stack"]["edits"]]
    assert ("placement", "top_left") in [(e["group"], e["edit"]) for e in t["so100_sort"]["edits"]]


def test_stack_edit_loads_cards_handles_first_and_test_set_column():
    e = content.load_edit("so100_stack", "placement", "left_1cm")
    ids = [c["id"] for c in e["cards"]]
    assert ids[0] == "D.in_over_x" and e["cards"][0]["is_edit_handle"]
    assert set(ids) >= {"L1.n63", "L1.n130", "L1.n93", "L2.n9", "L2.n164"}
    assert not any(i.startswith("_retired") for i in ids)
    c = {x["id"]: x for x in e["cards"]}
    assert c["D.in_over_x"]["test_set"] == "passed"
    assert c["L1.n63"]["test_set"] == "failed"
    assert c["L1.n93"]["test_set"] == "not verified"


def test_edit_handle_slider_uses_the_plan_value_and_measured_safe_range():
    e = content.load_edit("so100_stack", "placement", "left_1cm")
    s = e["cards"][0]["slider"]
    assert s["target"] == ["op", 0] and s["op"] == "shift"
    assert abs(s["value"] - (-0.01)) < 1e-9 and s["safe"] == [-0.0125, 0.01]
    assert s["min"] <= -0.015 and s["max"] >= 0.01


def test_unit_without_dose_curve_gets_neutral_scale_slider():
    e = content.load_edit("so100_stack", "placement", "left_1cm")
    s = {x["id"]: x for x in e["cards"]}["L2.n9"]["slider"]
    assert s["op"] == "scale" and s["value"] == 1.0 and s["safe"] is None
    assert s["min"] == 0.0 and s["max"] == 1.5


def test_explanation_override_wins_and_measured_line_comes_from_edit_card():
    e = content.load_edit("so100_stack", "placement", "left_1cm")
    assert len(e["explanation"]["steps"]) == 3
    assert abs(e["measured"]["value"] - 0.0113) < 1e-9
    assert "30 validation episodes" in e["measured"]["label"] and "place dx +1.13 cm" in e["measured"]["label"]


def test_missing_model_or_stale_cards_become_notes_not_errors(tmp_path, monkeypatch):
    run = tmp_path / "so100_stack"
    shutil.copytree(paths.ROOT / "runs/so100_stack/groups", run / "groups")
    (run / "groups/placement/edits/left_1cm/policy_edited.pt").unlink()
    card = run / "groups/placement/cards/L2.n9.yaml"
    d = yaml.safe_load(card.read_text(encoding="utf-8")); d["weights"] = {"mechanism": "0000000000000000"}
    card.write_text(yaml.safe_dump(d), encoding="utf-8")
    monkeypatch.setitem(paths.TASKS["so100_stack"], "run", run)
    e = content.load_edit("so100_stack", "placement", "left_1cm")
    assert any("policy_edited.pt" in n for n in e["notes"])
    assert any("L2.n9" in n and "other weights" in n for n in e["notes"])


def test_sort_edit_loads_with_old_cards_and_three_handles_first():
    e = content.load_edit("so100_sort", "placement", "top_left")
    ids = [c["id"] for c in e["cards"]]
    assert ids[:3] == ["D.L1.red_x", "D.L1.red_reach", "D.L1.blue_x"]
    assert [c["slider"]["target"] for c in e["cards"][:3]] == [["op", 0], ["op", 1], ["op", 2]]
    assert e["cards"][0]["fires_when"] == "while carrying a red block (gate L1.n198 on)"
    assert e["cards"][3]["slider"]["op"] in ("scale", "shift")
    assert e["cards"][3]["test_set"] == "not verified"
    assert len(e["explanation"]["steps"]) == 3


def test_slider_spec_without_curve_is_neutral_and_directions_default_range():
    s = content.slider_spec({"id": "X", "kind": "unit"}, None)
    assert s["safe"] is None and (s["min"], s["max"], s["value"]) == (0.0, 1.5, 1.0)
    d = content.slider_spec({"id": "D", "kind": "direction"}, None)
    assert d["op"] == "shift" and d["safe"] is None and (d["min"], d["max"]) == (-0.02, 0.02)


def _copy_stack(tmp_path, monkeypatch):
    run = tmp_path / "so100_stack"
    shutil.copytree(paths.ROOT / "runs/so100_stack/groups", run / "groups")
    monkeypatch.setitem(paths.TASKS["so100_stack"], "run", run)
    return run / "groups/placement"


def test_corrupt_card_yaml_is_skipped_with_a_note(tmp_path, monkeypatch):
    g = _copy_stack(tmp_path, monkeypatch)
    (g / "cards/L1.n63.yaml").write_text("id: [unclosed\n  : :", encoding="utf-8")
    e = content.load_edit("so100_stack", "placement", "left_1cm")
    assert any("L1.n63.yaml" in n for n in e["notes"])
    assert "L1.n63" not in [c["id"] for c in e["cards"]]
    assert "L1.n130" in [c["id"] for c in e["cards"]]


def test_missing_plan_or_edit_card_gives_notes(tmp_path, monkeypatch):
    g = _copy_stack(tmp_path, monkeypatch)
    (g / "edits/left_1cm/plan.yaml").unlink()
    (g / "edits/left_1cm/edit_card.yaml").write_text("{{ nope", encoding="utf-8")
    e = content.load_edit("so100_stack", "placement", "left_1cm")
    assert any("plan.yaml" in n for n in e["notes"])
    assert any("edit_card.yaml" in n for n in e["notes"])
    assert e["ops"] == [] and e["measured"]["value"] is None


def test_handle_without_card_file_gives_a_note(tmp_path, monkeypatch):
    g = _copy_stack(tmp_path, monkeypatch)
    (g / "cards/D.in_over_x.yaml").unlink()
    e = content.load_edit("so100_stack", "placement", "left_1cm")
    assert any("D.in_over_x" in n and "missing" in n for n in e["notes"])


def test_op_referenced_card_without_file_gives_a_note(tmp_path, monkeypatch):
    g = _copy_stack(tmp_path, monkeypatch)
    plan = g / "edits/left_1cm/plan.yaml"
    d = yaml.safe_load(plan.read_text(encoding="utf-8"))
    d["cards"] = []                      # only the op names the card now
    plan.write_text(yaml.safe_dump(d), encoding="utf-8")
    (g / "cards/D.in_over_x.yaml").unlink()
    e = content.load_edit("so100_stack", "placement", "left_1cm")
    assert any("D.in_over_x" in n and "missing" in n for n in e["notes"])


def test_empty_card_file_gives_a_note(tmp_path, monkeypatch):
    g = _copy_stack(tmp_path, monkeypatch)
    (g / "cards/L1.n93.yaml").write_text("", encoding="utf-8")
    e = content.load_edit("so100_stack", "placement", "left_1cm")
    assert any("L1.n93.yaml" in n and "empty" in n for n in e["notes"])


def test_add_unit_op_without_card_key_refers_to_u_name_card(tmp_path, monkeypatch):
    g = _copy_stack(tmp_path, monkeypatch)
    plan = g / "edits/left_1cm/plan.yaml"
    d = yaml.safe_load(plan.read_text(encoding="utf-8"))
    d["ops"].append({"op": "add_unit", "layer": "L1", "name": "lift_mid", "amount": 1.0})
    plan.write_text(yaml.safe_dump(d), encoding="utf-8")
    e = content.load_edit("so100_stack", "placement", "left_1cm")
    assert any("U.lift_mid" in n and "missing" in n for n in e["notes"])
    assert not any("Card file for lift_mid " in n for n in e["notes"])
    (g / "cards/U.lift_mid.yaml").write_text("id: U.lift_mid\nkind: new_unit\nlayer: L1\n", encoding="utf-8")
    e = content.load_edit("so100_stack", "placement", "left_1cm")
    c = {x["id"]: x for x in e["cards"]}["U.lift_mid"]
    assert c["kind"] == "new_unit" and c["is_edit_handle"] and c["slider"]["target"] == ["op", 1]
    assert not any("U.lift_mid" in n for n in e["notes"])


def test_sort_measured_label_lists_every_change_member_over_60_episodes():
    m = content.load_edit("so100_sort", "placement", "top_left")["measured"]
    assert m["label"].startswith("measured by the skill's edit-check (change vs the original, 60 validation episodes): ")
    for part in ("red release x +2.10 cm", "red release y -3.49 cm", "blue release x +2.78 cm", "blue release y -2.43 cm"):
        assert part in m["label"]
    assert abs(m["value"] - 0.021) < 1e-9


def _card(e, cid):
    return next(c for c in e["cards"] if c["id"] == cid)


def test_non_handle_direction_is_gated_like_its_curve():
    e = content.load_edit("so100_sort", "placement", "top_left")
    assert _card(e, "D.L1.red_y")["fires_when"] != "always"


def test_localize_only_card_says_not_described_yet_and_described_cards_unchanged():
    e = content.load_edit("so100_sort", "placement", "top_left")
    c = _card(e, "L1.n1")
    assert c["what_it_does"].startswith("Not described yet")
    assert "blue release x +0.5 cm" in c["what_it_does"] and "blue release y" not in c["what_it_does"]
    assert c["fires_when"] == "not studied yet"
    s = _card(content.load_edit("so100_stack", "placement", "left_1cm"), "L1.n63")
    assert s["what_it_does"] and not s["what_it_does"].startswith("Not described yet")
    assert s["fires_when"] != "not studied yet"


def test_sort_fires_when_overrides_name_the_block_colour():
    e = content.load_edit("so100_sort", "placement", "top_left")
    assert "blue block" in _card(e, "D.L1.blue_x")["fires_when"]
    for cid in ("D.L1.red_x", "D.L1.red_reach", "D.L1.red_y"):
        assert "red block" in _card(e, cid)["fires_when"]


def test_edit_listed_only_with_policy_file(tmp_path, monkeypatch):
    run = tmp_path / "so100_stack"
    shutil.copytree(paths.ROOT / "runs/so100_stack/groups", run / "groups")
    monkeypatch.setitem(paths.TASKS, "so100_stack", {**paths.TASKS["so100_stack"], "run": run})
    t = {x["task"]: x for x in content.list_tasks()}
    assert [e["edit"] for e in t["so100_stack"]["edits"]] == ["left_1cm"]
    (run / "groups/placement/edits/left_1cm/policy_edited.pt").unlink()
    t = {x["task"]: x for x in content.list_tasks()}
    assert t["so100_stack"]["edits"] == [] and t["so100_stack"]["env"] == "so100_stack"


def test_flip_op_slider(flip_task):
    e = content.load_edit(**flip_task)
    c = e["cards"][0]
    s = c["slider"]
    assert c["id"] == "I.block_is_red" and c["name"] == "block_is_red" and c["is_edit_handle"]
    assert (s["op"], s["min"], s["max"], s["value"]) == ("flip", 0.0, 1.0, 1)
    assert s["safe"] == [0.75, 1.0] and s["target"] == ["op", 0]
    assert "1 − x" in c["what_it_does"]


def test_input_card_test_set_says_no_held_out_test():
    e = content.load_edit("so100_sort", "bin_swap", "swap_bins")
    c = {x["id"]: x for x in e["cards"]}["I.block_is_red"]
    assert c["test_set"] == "input (no held-out test)"


def test_list_tasks_has_network_names_verdicts_and_requests():
    """/api/tasks gives the home screen the network file, each edit's edit-check verdict and its request text."""
    t = {x["task"]: x for x in content.list_tasks()}
    assert t["so100_sort"]["network"] == "so100_sort_bc.pt"
    assert t["so100_stack"]["network"] == "so100_stack_bc.pt"
    e = {(x["task"], d["edit"]): d for x in t.values() for d in x["edits"]}
    assert e[("so100_sort", "top_left")]["passed"] is False
    assert e[("so100_sort", "swap_bins")]["passed"] is True
    assert e[("so100_stack", "left_1cm")]["passed"] is True
    assert e[("so100_sort", "top_left")]["request"].startswith("place blocks ~3 cm toward the top-left corner")


def test_network_name_falls_back_to_the_agent_meta(tmp_path, monkeypatch):
    adapter = tmp_path / "a.py"
    adapter.write_text('NAME = "x"\n', encoding="utf-8")
    d = tmp_path / "agent_runs" / "ab12cd"
    d.mkdir(parents=True)
    (d / "meta.yaml").write_text(yaml.safe_dump({"network": {"kind": "upload", "path": "dashboard/agent_runs/uploads/u1/net.zip"}}),
                                 encoding="utf-8")
    monkeypatch.setattr(paths, "AGENT_RUNS", tmp_path / "agent_runs")
    assert content._network_name({"adapter": adapter, "agent_run": "ab12cd"}) == "net.zip"
    assert content._network_name({"adapter": adapter, "agent_run": None}) is None
    adapter.write_text('MODEL = ROOT / "models" / "m.pt"\n', encoding="utf-8")
    assert content._network_name({"adapter": adapter, "agent_run": "ab12cd"}) == "m.pt"


def test_edit_without_card_or_request_is_not_checked(tmp_path, monkeypatch):
    run = tmp_path / "so100_stack"
    shutil.copytree(paths.ROOT / "runs/so100_stack/groups", run / "groups")
    edir = run / "groups/placement/edits/left_1cm"
    (edir / "edit_card.yaml").unlink()
    (edir / "request.yaml").unlink(missing_ok=True)
    monkeypatch.setitem(paths.TASKS, "so100_stack", {**paths.TASKS["so100_stack"], "run": run})
    e = {x["task"]: x for x in content.list_tasks()}["so100_stack"]["edits"][0]
    assert e["passed"] is None and e["request"] == ""
