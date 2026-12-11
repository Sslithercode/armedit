from dashboard import sim


def test_scene_contains_robot_meshes_and_task_objects():
    s = sim.scene("so100_stack")
    assert len(s["meshes"]) >= 1 and all(len(m["faces"]) % 3 == 0 for m in s["meshes"])
    names = s["bodies"]
    assert "block" in names and "base" in names
    assert any(g["type"] == "mesh" for g in s["geoms"])
    assert not any(g.get("group") == 3 for g in s["geoms"])  # collision meshes excluded
    assert s["bodies"] == sim.run_episode("so100_stack", 100, None, [])["bodies"]
    assert s["camera"] == {"lookat": [0.0, -0.22, 0.0], "distance": 0.9, "azimuth": -60, "elevation": -38}
    for g in s["geoms"]:
        assert -1 <= g["body"] < len(names)
        assert len(g["size"]) == 3 and len(g["pos"]) == 3 and len(g["quat"]) == 4 and len(g["rgba"]) == 4
        assert (g["mesh"] is not None) == (g["type"] == "mesh")


def test_scene_for_each_task():
    for t in ("so100_sort", "so100_stack", "so100_transport"):
        assert sim.scene(t)["geoms"]


def test_run_reports_episode_colours_that_differ_from_the_static_scene():
    """Sorting picks the block colour per episode (red or blue): the run says which, so the view can draw it."""
    s = sim.scene("so100_sort")
    block = next(i for i, g in enumerate(s["geoms"]) if s["bodies"][g["body"]] == "block")
    seen = set()
    for seed in range(100, 106):
        r = sim.run_episode("so100_sort", seed, [], [])
        rgba = r["geom_rgba"].get(str(block), s["geoms"][block]["rgba"])
        is_red = r["obs"][0][sim._task("so100_sort").inputs.index("block_is_red")] > 0.5
        assert (rgba[0] > rgba[2]) == is_red
        seen.add(is_red)
    assert seen == {True, False}
    assert sim.run_episode("so100_stack", 100, [], [])["geom_rgba"] == {}
