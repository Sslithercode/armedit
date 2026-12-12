"""armedit.versions: ids, resolved layer ops, the stack file and the effective policy (base + enabled layers)."""

import copy
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from armedit import edit
from armedit.policy import MLPPolicy, load_torch, save_torch

HERE = Path(__file__).parent
SORT_RUN = HERE / "fixtures" / "so100_sort_run"


@pytest.fixture
def sort_run(monkeypatch, tmp_path):
    """(task, policy, run dir, root): the sorting task with its state bank in a scratch run folder."""
    from armedit.task import Task
    monkeypatch.delenv("ARMEDIT_BASE", raising=False)
    root = tmp_path / "ws"
    run = root / "runs" / "so100" / "sort"
    shutil.copytree(SORT_RUN, run)
    monkeypatch.chdir(root)
    task = Task("so100/sort")
    return task, task.load_policy(), run, root


@pytest.fixture
def small():
    torch.manual_seed(0)
    return MLPPolicy([8, 32, 16, 2], "relu", "tanh").eval()


def _direction(root, rel, layer, n, seed):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    v = (np.random.default_rng(seed).standard_normal(n) * 0.05).tolist()
    p.write_text(json.dumps({"layer": layer, "vector": v}))
    return p


def test_ids_deterministic(small):
    from armedit import versions as V
    b = V.base_id(small)
    assert b.startswith("base:") and len(b) == len("base:") + 12
    assert V.base_id(copy.deepcopy(small)) == b
    other = copy.deepcopy(small)
    other.layers[0].bias.data[0] += 1e-3
    assert V.base_id(other) != b
    grown, _ = edit.apply(small, [{"op": "add_unit", "layer": "L1", "name": "u", "detector": {"terms": {"0": 1.0},
                                   "bias": 0.0, "shape": "ramp"}, "action": {"shift": {"vector": {"0": 0.0}}},
                                   "amount": 0.0}])
    assert V.base_id(grown) != b

    ops = [{"op": "bias", "layer": "L2", "unit": 3, "delta": -0.2},
           {"op": "shift", "layer": "L1", "vector": [0.5] * 32, "amount": 1.0, "gate": 4}]
    reordered = [{"delta": -0.2, "unit": 3, "layer": "L2", "op": "bias"}, dict(reversed(list(ops[1].items())))]
    e = V.edit_id("v-000000000000", ops)
    assert e.startswith("e-") and len(e) == 14
    assert V.edit_id("v-000000000000", reordered) == e                   # canonical JSON: key order is irrelevant
    assert V.edit_id("v-000000000000", json.loads(json.dumps(ops))) == e  # survives a JSON round trip
    assert V.edit_id("v-111111111111", ops) != e
    assert V.edit_id("v-000000000000", ops[:1]) != e

    v0 = V.version_id(b, [])
    assert v0.startswith("v-") and len(v0) == 14
    assert V.version_id(b, []) == v0
    assert V.version_id(b, [e]) != v0
    assert V.version_id(b, ["e-aaaaaaaaaaaa", "e-bbbbbbbbbbbb"]) != V.version_id(b, ["e-bbbbbbbbbbbb", "e-aaaaaaaaaaaa"])


def test_resolved_ops_apply_identically(sort_run):
    from armedit import versions as V
    task, pol, run, root = sort_run
    d = _direction(root, "dirs/d_L1.json", "L1", 256, 1)
    red, holding = task.inputs.index("block_is_red"), task.inputs.index("holding")
    plan_ops = [
        {"op": "add_unit", "layer": "L1", "name": "x", "card": "U.x",
         "detector": {"terms": {"grip_z": 4.0}, "bias": -0.1, "shape": "step", "sharpness": 50, "gate": "holding"},
         "action": {"shift": {"vector": {"file": "dirs/d_L1.json"}}}, "amount": 0.0},
        {"op": "shift", "layer": "L1", "vector": {"file": "dirs/d_L1.json"}, "amount": 0.7, "gate": "n3",
         "card": "D.lift"},
        {"op": "shift", "layer": "L1", "vector": {"file": "dirs/d_L1.json"}, "amount": 0.4, "gate": "U.x",
         "gate_norm": 0.5, "card": "D.lift"},
        {"op": "flip_input", "input": "block_is_red", "amount": 1, "card": "I.block_is_red"},
        {"op": "scale_out", "layer": "L2", "unit": 7, "output": "Jaw", "scale": 0.8},
    ]
    by_index = [
        {"op": "add_unit", "layer": "L1", "name": "x",
         "detector": {"terms": {str(task.inputs.index("grip_z")): 4.0}, "bias": -0.1, "shape": "step",
                      "sharpness": 50, "gate": str(holding)},
         "action": {"shift": {"vector": {"file": str(d)}}}, "amount": 0.0},
        {"op": "shift", "layer": "L1", "vector": {"file": str(d)}, "amount": 0.7, "gate": 3},
        {"op": "shift", "layer": "L1", "vector": {"file": str(d)}, "amount": 0.4, "gate": "U.x", "gate_norm": 0.5},
        {"op": "flip_input", "input": red, "amount": 1.0},
        {"op": "scale_out", "layer": "L2", "unit": 7, "output": task.actions.index("Jaw"), "scale": 0.8},
    ]
    want, _ = edit.apply(pol, by_index)
    assert not edit.identical(want, pol)

    resolved = V.resolve_layer_ops(pol, plan_ops, task, root, run=run)
    assert len(resolved) == len(plan_ops)
    sha = hashlib.sha256(d.read_bytes()).hexdigest()
    for i in (1, 2):
        assert isinstance(resolved[i]["vector"], list) and all(isinstance(x, float) for x in resolved[i]["vector"])
        assert resolved[i]["vector_source"] == {"file": "dirs/d_L1.json", "sha256": sha}
    assert isinstance(resolved[0]["action"]["shift"]["vector"], list)
    assert resolved[0]["vector_source"] == {"file": "dirs/d_L1.json", "sha256": sha}
    assert resolved[0]["detector"]["gate"] == str(holding)
    assert resolved[2]["gate"] == "U.x" and resolved[1]["gate"] == 3
    assert resolved[3]["input"] == red
    assert resolved[4]["unit"] == 7 and resolved[4]["output"] == task.actions.index("Jaw")
    assert [o["op"] for o in resolved] == [o["op"] for o in plan_ops]       # U.x's add_unit stays first, in order

    got, _ = edit.apply(pol, resolved)
    assert edit.identical(got, want)
    # what a layer file holds (JSON) replays identically, without the direction file
    d.unlink()
    again, _ = edit.apply(pol, json.loads(json.dumps(resolved, indent=1)))
    assert edit.identical(again, want)


def _layer_ops(task, pol, root, run):
    from armedit import versions as V
    _direction(root, "dirs/d_L2.json", "L2", 256, 2)
    ops1 = V.resolve_layer_ops(pol, [
        {"op": "shift", "layer": "L2", "vector": {"file": "dirs/d_L2.json"}, "amount": 0.3, "gate": "n5"},
        {"op": "bias", "layer": "L1", "unit": 11, "delta": -0.2}], task, root, run=run)
    ops2 = V.resolve_layer_ops(pol, [
        {"op": "add_unit", "layer": "L2", "name": "late", "detector": {"terms": {"n1": 2.0}, "bias": -0.5,
         "shape": "ramp"}, "action": {"push": {"Jaw": 0.5}}, "amount": 1.0},
        {"op": "scale_unit", "layer": "L2", "unit": 9, "scale": 0.7}], task, root, run=run)
    return ops1, ops2


def _stack_two(run, pol, ops1, ops2):
    from armedit import versions as V
    st = V.Stack.load(run, pol)
    v0 = st.active
    l1 = V.make_layer(v0, ops1, group="g", name="first")
    st.append(l1)
    v1 = st.active
    l2 = V.make_layer(v1, ops2, group="g", name="second")
    st.append(l2)
    st.save()
    return st, v0, v1, l1, l2


def test_effective_equals_apply_bit_for_bit(sort_run):
    from armedit import versions as V
    task, pol, run, root = sort_run
    ops1, ops2 = _layer_ops(task, pol, root, run)
    pristine = copy.deepcopy(pol)
    st = V.Stack.load(run, pol)
    assert (run / "versions" / "stack.yaml").exists()
    assert st.base == V.base_id(pol) and st.layers == [] and st.active == V.version_id(st.base, [])
    eff0, ver0, path0 = V.effective_policy(run, pol)
    assert ver0 == st.active and edit.identical(eff0, pol) and Path(path0).exists()

    st, v0, v1, l1, l2 = _stack_two(run, pol, ops1, ops2)
    assert l1["id"] == V.edit_id(v0, ops1) and l2["id"] == V.edit_id(v1, ops2) and l2["parent"] == v1
    assert v1 == V.version_id(st.base, [l1["id"]])
    assert st.active == V.version_id(st.base, [l1["id"], l2["id"]])
    assert [x["id"] for x in st.layers] == [l1["id"], l2["id"]]
    assert all(x["enabled"] for x in st.layers) and st.layers[1]["verified_on"] == v1
    f1 = run / "versions" / "layers" / f"{l1['id']}.json"
    assert f1.exists() and "\n " in f1.read_text()                       # human-readable (indent=1)
    assert json.loads(f1.read_text())["ops"] == ops1

    want = edit.apply(edit.apply(pol, ops1)[0], ops2)[0]
    assert edit.identical(want, edit.apply(pol, ops1 + ops2)[0])
    reloaded = V.Stack.load(run)
    assert reloaded.active == st.active and reloaded.layers == st.layers and reloaded.enabled_ids() == [l1["id"], l2["id"]]
    eff, ver, path = V.effective_policy(run, pol)
    assert ver == st.active and Path(path) == run / "versions" / "cache" / f"{ver}.pt"
    assert edit.identical(eff, want)
    assert edit.identical(load_torch(path), want)
    eff_cached, ver_c, _ = V.effective_policy(run, pol)              # from the cache
    assert ver_c == ver and edit.identical(eff_cached, want)
    assert edit.identical(pol, pristine)                              # the base policy itself is never modified

    # disable the first layer: the second replays alone on the base
    st.set_enabled(l1["id"], False)
    assert st.enabled_ids() == [l2["id"]] and st.active == V.version_id(st.base, [l2["id"]])
    eff2, ver2, _ = V.effective_policy(run, pol, st)
    assert ver2 == st.active and edit.identical(eff2, edit.apply(pol, ops2)[0])
    st.set_enabled(l1["id"], True)
    assert st.active == ver

    # checkout an earlier version (a prefix)
    st.checkout(v1)
    assert st.active == v1 and st.enabled_ids() == [l1["id"]]
    eff3, ver3, _ = V.effective_policy(run, pol, st)
    assert ver3 == v1 and edit.identical(eff3, edit.apply(pol, ops1)[0])
    with pytest.raises(ValueError):
        st.checkout("v-000000000000")
    st.checkout(ver)
    assert st.enabled_ids() == [l1["id"], l2["id"]]

    # a different base policy is refused
    other = copy.deepcopy(pol)
    other.layers[0].bias.data[0] += 1.0
    with pytest.raises(ValueError):
        V.effective_policy(run, other)


def test_cache_tamper_rebuilt(sort_run):
    from armedit import versions as V
    task, pol, run, root = sort_run
    ops1, ops2 = _layer_ops(task, pol, root, run)
    st, v0, v1, l1, l2 = _stack_two(run, pol, ops1, ops2)
    want = edit.apply(edit.apply(pol, ops1)[0], ops2)[0]
    _, ver, path = V.effective_policy(run, pol)
    path = Path(path)
    side = path.with_suffix(".json")
    from armedit.task import policy_hash
    assert json.loads(side.read_text()) == {"weights_hash": policy_hash(want), "base_id": V.base_id(want)}

    # weights edited by hand: the hash no longer matches the sidecar -> rebuilt, never loaded
    bad = load_torch(path)
    bad.layers[1].weight.data[0, 0] += 0.5
    save_torch(bad, path)
    eff, _, _ = V.effective_policy(run, pol)
    assert edit.identical(eff, want) and edit.identical(load_torch(path), want)

    # no sidecar -> rebuilt
    save_torch(bad, path)
    side.unlink()
    eff, _, _ = V.effective_policy(run, pol)
    assert edit.identical(eff, want) and side.exists() and edit.identical(load_torch(path), want)

    # cache deleted -> rebuilt
    path.unlink()
    eff, _, _ = V.effective_policy(run, pol)
    assert edit.identical(eff, want) and path.exists()

    # a layer's recorded `after` (weights hash on its parent) is checked when it replays on that parent
    f1 = run / "versions" / "layers" / f"{l1['id']}.json"
    lay1 = json.loads(f1.read_text())
    lay1["after"] = policy_hash(edit.apply(pol, ops1)[0])
    f1.write_text(json.dumps(lay1, indent=1))
    path.unlink()
    assert edit.identical(V.effective_policy(run, pol)[0], want)
    lay1["after"] = "0123456789abcdef"
    f1.write_text(json.dumps(lay1, indent=1))
    path.unlink()
    with pytest.raises(ValueError, match="recorded"):
        V.effective_policy(run, pol)
    lay1["after"] = None
    f1.write_text(json.dumps(lay1, indent=1))

    # a layer file edited by hand: its id no longer matches its ops -> refused
    path.unlink(missing_ok=True)
    f = run / "versions" / "layers" / f"{l2['id']}.json"
    lay = json.loads(f.read_text())
    lay["ops"][1]["scale"] = 0.9
    f.write_text(json.dumps(lay, indent=1))
    with pytest.raises(ValueError, match=l2["id"]):
        V.effective_policy(run, pol)


def test_layer_replays_after_direction_file_changes(sort_run):
    from armedit import versions as V
    task, pol, run, root = sort_run
    ops1, ops2 = _layer_ops(task, pol, root, run)
    st, v0, v1, l1, l2 = _stack_two(run, pol, ops1, ops2)
    eff, ver, path = V.effective_policy(run, pol)
    assert V.changed_sources(ops1, root) == []

    _direction(root, "dirs/d_L2.json", "L2", 256, 99)                  # the direction file changes after accept
    Path(path).unlink()
    again, ver2, _ = V.effective_policy(run, pol)
    assert ver2 == ver and edit.identical(again, eff)                  # replays exactly as accepted
    changed = V.changed_sources(ops1, root)
    assert [c["file"] for c in changed] == ["dirs/d_L2.json"]
    assert changed[0]["sha256"] == ops1[0]["vector_source"]["sha256"]
    assert changed[0]["now"] != changed[0]["sha256"]
    (root / "dirs" / "d_L2.json").unlink()
    assert V.changed_sources(ops1, root)[0]["now"] is None             # missing file: reported, replay unaffected
    Path(path).unlink()
    assert edit.identical(V.effective_policy(run, pol)[0], eff)


# ---------------------------------------------------------------- fix round 1

def _unit_layers(task, pol, root, run):
    """Layer A adds U.lift (a ramp on L1, action off); layer B shifts gated by U.lift (A's unit)."""
    from armedit import versions as V
    _direction(root, "dirs/d_L1.json", "L1", 256, 3)
    ops_a = V.resolve_layer_ops(pol, [
        {"op": "add_unit", "layer": "L1", "name": "lift", "detector": {"terms": {"grip_z": 3.0}, "bias": -0.1,
         "shape": "ramp"}, "action": {"shift": {"vector": {"file": "dirs/d_L1.json"}}}, "amount": 0.0}],
        task, root, run=run)
    edited_a = edit.apply(pol, ops_a)[0]
    ops_b = V.resolve_layer_ops(edited_a, [
        {"op": "shift", "layer": "L1", "vector": {"file": "dirs/d_L1.json"}, "amount": 0.2, "gate": "U.lift"},
        {"op": "bias", "layer": "L2", "unit": 4, "delta": 0.1}], task, root, run=run)
    return ops_a, ops_b


def test_layer_needs_and_dependents_and_named_replay_error(sort_run):
    from armedit import versions as V
    task, pol, run, root = sort_run
    ops_a, ops_b = _unit_layers(task, pol, root, run)
    assert V.unit_needs(ops_a) == [] and V.unit_needs(ops_b) == ["U.lift"]
    st = V.Stack.load(run, pol)
    la = st.append(V.make_layer(st.active, ops_a, group="g", name="a"))
    lb = st.append(V.make_layer(st.active, ops_b, group="g", name="b"))
    st.save()
    assert lb["needs"] == ["U.lift"] and la["needs"] == []
    assert json.loads((run / "versions" / "layers" / f"{lb['id']}.json").read_text())["needs"] == ["U.lift"]
    assert lb["id"] == V.edit_id(lb["parent"], ops_b)                    # needs is outside the id
    assert V.dependents(run, st, la["id"]) == [lb["id"]]
    assert V.dependents(run, st, lb["id"]) == []
    eff, _, _ = V.effective_policy(run, pol, st)
    assert edit.identical(eff, edit.apply(pol, ops_a + ops_b)[0])

    st.set_enabled(la["id"], False)
    with pytest.raises(ValueError) as ex:
        V.effective_policy(run, pol, st)
    msg = str(ex.value)
    assert f"layer {lb['id']} (g/b)" in msg and f"U.lift is added by disabled layer {la['id']}" in msg
    st.set_enabled(lb["id"], False)
    assert V.dependents(run, st, la["id"]) == []                         # only enabled later layers count


def test_edit_id_ignores_vector_source_path():
    from armedit import versions as V
    op = {"op": "shift", "layer": "L1", "vector": [0.1, 0.2], "amount": 1.0}
    a = [{**op, "vector_source": {"file": "dirs/d.json", "sha256": "ab"}}]
    b = [{**op, "vector_source": {"file": "C:/elsewhere/dirs/d.json", "sha256": "cd"}}]
    assert V.edit_id("v-0", a) == V.edit_id("v-0", b) == V.edit_id("v-0", [op])
    lay = V.make_layer("v-0", b)
    V._check_id(lay)                                                     # the stored layer still checks


def test_gdir_card_provenance(sort_run):
    from armedit import behavior as B
    from armedit import versions as V
    task, pol, run, root = sort_run
    d = _direction(root, "dirs/d_L1.json", "L1", 256, 4)
    gdir = B.group_dir(run, "g")
    card_op = {"op": "add_unit", "layer": "L1", "detector": {"terms": {"grip_z": 3.0}, "bias": -0.1, "shape": "ramp"},
               "action": {"shift": {"vector": {"file": "dirs/d_L1.json"}}}, "amount": 0.5}
    B.write_yaml(B.card_path(gdir, "U.lift"), {"id": "U.lift", "kind": "new_unit", "op": card_op})
    sha = hashlib.sha256(d.read_bytes()).hexdigest()
    shift = {"op": "shift", "layer": "L1", "vector": [0.0] * 256, "amount": 0.2, "gate": "U.lift"}

    # the plan leaves U.lift's add_unit out: it comes from the card, whose vector is the file
    out = V.resolve_layer_ops(pol, [shift], task, root, run=run, gdir=gdir)
    assert [o["op"] for o in out] == ["add_unit", "shift"] and out[0]["amount"] == 0.0
    assert out[0]["vector_source"] == {"file": "dirs/d_L1.json", "sha256": sha}
    assert "vector_source" not in out[1]

    # the plan's own add_unit (inline vector, labelled with the card): not from the file, no provenance
    inline = {**card_op, "name": "lift", "card": "U.lift", "action": {"shift": {"vector": [0.01] * 256}}}
    out = V.resolve_layer_ops(pol, [inline, shift], task, root, run=run, gdir=gdir)
    assert len(out) == 2 and "vector_source" not in out[0]


def test_cache_sidecar_base_id_and_busy_replace(sort_run, monkeypatch):
    from armedit import versions as V
    from armedit.task import policy_hash
    task, pol, run, root = sort_run
    ops_a, ops_b = _unit_layers(task, pol, root, run)
    st = V.Stack.load(run, pol)
    st.append(V.make_layer(st.active, ops_a))
    st.save()
    want = edit.apply(pol, ops_a)[0]
    _, ver, path = V.effective_policy(run, pol)
    side = Path(path).with_suffix(".json")
    assert json.loads(side.read_text()) == {"weights_hash": policy_hash(want), "base_id": V.base_id(want)}

    # same weights, added-unit names edited by hand: weights_hash matches, base_id doesn't -> rebuilt
    bad = load_torch(path)
    bad.added_units = {"L1": {"renamed": bad.added_units["L1"]["lift"]}}
    save_torch(bad, path)
    eff, _, _ = V.effective_policy(run, pol)
    assert edit.identical(eff, want) and edit.identical(load_torch(path), want)

    # another process holds the cache file: os.replace raises PermissionError -> the file is re-read and verified
    side.unlink()
    real = V.os.replace
    def busy(src, dst):
        if str(dst).endswith(".pt"):
            Path(src).unlink()
            raise PermissionError("in use")
        return real(src, dst)
    monkeypatch.setattr(V.os, "replace", busy)
    eff, _, p2 = V.effective_policy(run, pol)
    assert edit.identical(eff, want) and Path(p2) == Path(path) and not list(Path(path).parent.glob("*.tmp"))

    # held and wrong: refused, not loaded
    bad.added_units = want.added_units
    bad.layers[0].bias.data[0] += 1.0
    save_torch(bad, path)
    side.unlink()
    with pytest.raises(ValueError, match="cache"):
        V.effective_policy(run, pol)


# ---------------------------------------------------------------- Task 2: wired in (loading, edit-check, edit-accept, migration)

SRC = HERE.parent / "src" / "armedit"
EXAMPLES = SRC / "examples"
BIG_BIAS = [{"op": "bias", "layer": "L2", "unit": u, "delta": 4.0} for u in range(0, 40)]


def test_no_armedit_base_env(sort_run):
    import os
    from armedit.ops.context import context
    hits = [str(p) for p in SRC.rglob("*.py") if "ARMEDIT_BASE" in p.read_text(encoding="utf8")]
    assert not hits, hits
    task, pol, run, root = sort_run
    ctx = context("so100/sort", None, run=str(run))
    assert "ARMEDIT_BASE" not in os.environ
    assert ctx["version"].startswith("v-") and Path(ctx["task"].base).exists()


def test_workers_use_active_version(sort_run):
    """Rollout workers (spawned processes) run the active version: the base path is an init argument."""
    from armedit import versions as V
    from armedit.ops.context import context, runner
    from armedit.rollouts import run_episode, summarize
    task, pol, run, root = sort_run
    st = V.Stack.load(run, pol)
    st.append(V.make_layer(st.active, BIG_BIAS, group="g", name="n"))
    st.save()
    ctx = context("so100/sort", None, run=str(run))
    assert ctx["version"] == st.active
    edited = edit.apply(pol, BIG_BIAS)[0]
    assert edit.identical(ctx["task"].load_policy(), edited)
    seeds = [100, 101]
    r = runner(ctx)
    r.workers = 2
    try:
        got = r.stats(seeds)
        assert r._pool is not None                     # the episodes ran in worker processes
    finally:
        r.close()
        r.db.close()
    want = summarize(task, [run_episode(task, edited, s) for s in seeds])
    base = summarize(task, [run_episode(task, pol, s) for s in seeds])
    same = lambda x, y: json.dumps(x, sort_keys=True) == json.dumps(y, sort_keys=True)   # NaN metrics included
    assert same(got, want)
    assert not same(got, base)


def _example_ws(tmp_path, monkeypatch):
    from armedit.workspace import init_workspace
    monkeypatch.delenv("ARMEDIT_WORKSPACE", raising=False)
    monkeypatch.chdir(tmp_path)
    ws = init_workspace(tmp_path / "ws")
    shutil.copytree(SORT_RUN / "bank", ws.run_dir("so100/sort") / "bank")
    return ws


def test_edit_check_saves_layer_not_weights(tmp_path, monkeypatch):
    from armedit import versions as V
    from armedit.behavior import read_yaml
    from armedit.ops import run_op
    from armedit.task import Task, policy_hash
    ws = _example_ws(tmp_path, monkeypatch)
    d = ws.run_dir("so100/sort") / "groups" / "release_height" / "edits" / "lower_release"
    (d / "policy_edited.pt").unlink()
    got = run_op("edit-check", "so100/sort", ws, group="release_height", name="lower_release", random=2, save=True)
    assert "version" not in got                       # the output keeps its keys (a golden compares it)
    assert not (d / "policy_edited.pt").exists()
    assert (d / "edit_log.json").exists()
    layer = json.loads((d / "layer.json").read_text())
    run = ws.run_dir("so100/sort")
    st = V.Stack.load(run)
    assert layer["parent"] == st.active
    assert layer["verdict"]["passed"] == got["passed"]
    assert layer["request"] and layer["plan"]["ops"]
    op = layer["ops"][0]
    assert isinstance(op["vector"], list) and op["vector_source"]["file"].endswith("D.input.grip_up.json")
    pol = Task("so100/sort", workspace=ws.root).load_policy()
    assert policy_hash(edit.apply(pol, layer["ops"])[0]) == layer["after"]
    assert read_yaml(d / "edit_card.yaml")["version"] == st.active


def _candidate(run, group, name, parent, ops, passed=True):
    d = run / "groups" / group / "edits" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "layer.json").write_text(json.dumps({"parent": parent, "ops": ops, "verdict": {"passed": passed, "failed": []},
                                              "request": {"change": []}, "plan": {"ops": ops}}))
    return d


def test_accept_appends_and_refuses_stale_parent(tmp_path, monkeypatch):
    from armedit import versions as V
    from armedit.ops import OpRefused, run_op
    from armedit.ops.context import context
    ws = _example_ws(tmp_path, monkeypatch)
    run = ws.run_dir("so100/sort")
    v0 = context("so100/sort", ws)["version"]
    ops1 = [{"op": "bias", "layer": "L2", "unit": 3, "delta": 0.1}]
    ops2 = [{"op": "bias", "layer": "L2", "unit": 4, "delta": 0.1}]
    _candidate(run, "release_height", "a", v0, ops1)
    _candidate(run, "release_height", "b", v0, ops2)
    _candidate(run, "release_height", "bad", v0, ops2, passed=False)

    with pytest.raises(OpRefused, match="passed"):
        run_op("edit-accept", "so100/sort", ws, group="release_height", name="bad")
    out = run_op("edit-accept", "so100/sort", ws, group="release_height", name="a")
    st = V.Stack.load(run)
    assert out["accepted"] == V.edit_id(v0, ops1) and out["version"] == st.active != v0
    assert [x["id"] for x in st.layers] == [out["accepted"]]
    assert context("so100/sort", ws)["version"] == st.active
    with pytest.raises(OpRefused, match="the stack moved since edit-check; re-run edit-check"):
        run_op("edit-accept", "so100/sort", ws, group="release_height", name="b")
    assert len(V.Stack.load(run).layers) == 1

    # an unpassed check with --force-reason: accepted (on the active version), logged to decisions.md
    _candidate(run, "release_height", "bad", st.active, ops2, passed=False)
    out2 = run_op("edit-accept", "so100/sort", ws, group="release_height", name="bad", force_reason="user insists")
    assert out2["version"] == V.Stack.load(run).active
    assert "user insists" in (run / "groups" / "release_height" / "decisions.md").read_text(encoding="utf8")


def test_migration_current_pt_once(sort_run):
    from armedit import versions as V
    from armedit.ops.context import context
    task, pol, run, root = sort_run
    merged = edit.apply(pol, BIG_BIAS)[0]
    (run / "base").mkdir()
    save_torch(merged, run / "base" / "current.pt")
    hist = [{"version": 1, "from": "g/n", "weights": "abc"}]
    (run / "base" / "versions.json").write_text(json.dumps(hist))
    ctx = context("so100/sort", None, run=str(run))
    import yaml
    sy = run / "versions" / "stack.yaml"
    d = yaml.safe_load(sy.read_text())
    assert d["base"] == V.base_id(merged) and d["base_source"] == "merged: base/current.pt"
    assert d["base_manifest"]["history"] == hist and d["layers"] == []
    assert edit.identical(ctx["task"].load_policy(), merged)
    text, v = sy.read_text(), ctx["version"]
    ctx2 = context("so100/sort", None, run=str(run))      # nothing re-imported on the next command
    assert sy.read_text() == text and ctx2["version"] == v
    assert edit.identical(ctx2["task"].load_policy(), merged)


def test_old_policy_edited_still_loads(sort_run):
    from armedit.ops import run_op
    from armedit.ops.context import context
    for p in EXAMPLES.rglob("policy_edited.pt"):
        assert load_torch(p) is not None, p
    task, pol, run, root = sort_run
    ops = [{"op": "bias", "layer": "L2", "unit": 3, "delta": 0.3}]
    # an old edit: policy_edited.pt + edit_log.json
    edited, log = edit.apply(pol, ops)
    old = run / "edits" / "old"
    old.mkdir(parents=True)
    save_torch(edited, old / "policy_edited.pt")
    (old / "edit_log.json").write_text(json.dumps({"ops": log}, default=float))
    assert run_op("edit-undo", "so100/sort", None, run=str(run), name="old")["restored_matches_original"] is True
    # a new edit: layer.json + edit_log.json, no weights
    v = context("so100/sort", None, run=str(run))["version"]
    new = run / "edits" / "new"
    new.mkdir(parents=True)
    (new / "layer.json").write_text(json.dumps({"parent": v, "ops": ops}))
    (new / "edit_log.json").write_text(json.dumps({"ops": log}, default=float))
    assert run_op("edit-undo", "so100/sort", None, run=str(run), name="new")["restored_matches_original"] is True
