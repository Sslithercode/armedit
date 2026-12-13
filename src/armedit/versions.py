"""Versions: accepted edits as layers over a frozen base (docs/superpowers/specs/2026-12-11-armedit-versioning-design.md).

Ids (12 hex of sha256):
  base:<..>  the base policy's weights (state_dict tensors in key order) and its added-unit names;
  e-<..>     an edit layer: its parent version id + the canonical JSON of its resolved ops;
  v-<..>     a version: the base id + the ordered ids of the enabled layers (none: still a v- id).
Canonical JSON = json.dumps(obj, sort_keys=True, separators=(",", ":")), floats as Python floats.

Files, under the run directory:
  versions/stack.yaml           {base, [base_source, base_manifest,] layers: [{id, enabled, verified_on,
                                [unverified]}], active}; base_source "merged: base/current.pt" for an old run
                                imported once (run_base); base_manifest: the history that came with the base (an
                                old run's base/versions.json, or the <policy file>.manifest.json of a merged edit
                                used as the task's policy); unverified: true when the layers below it changed since
                                it was checked (mark_unverified), when it was accepted with --force-reason over a
                                failed edit-check, or when `verify` failed; cleared by a passing `verify`
  versions/index.json           {version: [enabled layer ids]} of every version the stack has held (so `diff` can
                                name a version that is no longer a prefix of the stack)
  versions/layers/<id>.json     one layer: {id, parent, created, group, name, ops, request, plan, verdict,
                                approved_by, after}; ops are self-contained (see resolve_layer_ops)
  versions/cache/<v>.pt         the effective policy of version v (disposable), with <v>.json {weights_hash}

The effective policy of a version is the base with each enabled layer's ops applied in order by `edit.apply`
(unchanged), so it equals today's edits bit for bit. History is linear: `checkout` makes an earlier version (a
prefix of the stack) active; `append` adds a layer on top of the active head.
"""

import copy
import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from . import edit
from .policy import load_torch, save_torch


# ---------------------------------------------------------------- ids

def _np_default(x):
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return x.as_posix()
    raise TypeError(f"not JSON serializable: {type(x).__name__}")


def plain(obj):
    """`obj` as plain JSON data (numpy numbers -> Python, tuples -> lists, dict keys -> strings): what a layer
    file holds after a round trip, so ids computed before and after saving agree."""
    return json.loads(json.dumps(obj, default=_np_default))


def canonical(obj):
    return json.dumps(plain(obj), sort_keys=True, separators=(",", ":"))


def _h12(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:12]


def base_id(policy):
    """"base:" + 12 hex of sha256 over the state_dict tensors' bytes (in key order) and the added-unit names."""
    h = hashlib.sha256()
    for t in policy.state_dict().values():
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    names = {L: sorted(d) for L, d in (getattr(policy, "added_units", None) or {}).items() if d}
    h.update(canonical(names).encode("utf-8"))
    return "base:" + h.hexdigest()[:12]


def _id_ops(ops):
    """The ops as hashed for an edit id: without `vector_source` (provenance: a file path that depends on the
    machine and a hash of a file the op no longer reads)."""
    return [{k: v for k, v in o.items() if k != "vector_source"} if isinstance(o, dict) else o
            for o in plain(ops or [])]


def edit_id(parent_version, ops):
    """"e-" + 12 hex: the same resolved ops on the same parent version always get the same id (`vector_source`
    left out, so the id doesn't depend on where the direction file was)."""
    return "e-" + _h12(str(parent_version) + canonical(_id_ops(ops)))


def version_id(base, layer_ids):
    """"v-" + 12 hex of the base id and the ordered enabled layer ids (with no layers it is still a v- id)."""
    return "v-" + _h12(str(base) + "".join(layer_ids))


# ---------------------------------------------------------------- resolved (self-contained) ops

def _sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _rel(path, root):
    """The file path as stored in the layer: relative to the workspace root when it lies under it."""
    p = Path(path)
    if root is not None and p.is_absolute():
        try:
            return p.resolve().relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            pass
    return p.as_posix()


def _vector_file(op):
    """The {"file": ...} an op's vector reads (a shift's vector, an add_unit shift action's vector), or None."""
    if op.get("op") == "add_unit":
        sh = (op.get("action") or {}).get("shift")
        v = sh.get("vector") if isinstance(sh, dict) and "vector" in sh else sh
    else:
        v = op.get("vector")
    return v["file"] if isinstance(v, dict) and "file" in v else None


def _source(file, root):
    return {"file": _rel(file, root), "sha256": _sha256_file(edit.at_base(file, root))}


def resolve_layer_ops(policy, ops, task, root, run=None, gdir=None):
    """Self-contained ops for a layer file: names turned into indices (INPUTS, ACTIONS, nK) and {"file": ...}
    vectors inlined as float lists, by the same code edit-check uses (`workflow.resolve_ops`, and with `gdir` the
    group's `with_gate_units`); an op whose vector came from a file records `vector_source: {"file": <path
    relative to root>, "sha256": ...}` (provenance only: replaying never reads the file). U.<name> gates and
    terms are kept, with their add_unit op, in order. `run`: the run directory (flip_input checks its input in the
    state bank). The ops are applied to `policy` once, so a layer that can't replay is refused here."""
    from . import behavior as B
    from .workflow import resolve_ops, with_gate_units
    ops = [dict(o) for o in ops or []]
    sources = [_source(f, root) if (f := _vector_file(o)) is not None else None for o in ops]
    out = resolve_ops(task, ops, run, root)
    for o, s in zip(out, sources):
        if s is not None:
            o["vector_source"] = s
    if gdir is not None:
        own = {o.get("name") for o in out if o.get("op") == "add_unit"}
        out = with_gate_units(gdir, task, policy, out, out, root)
        for o in out:
            # an add_unit op with_gate_units took from the group's U.<name> card (not one of the plan's own ops):
            # its vector was read from the card's file only when the card's op names one
            if o.get("op") == "add_unit" and o.get("name") not in own:
                c = B.load_card(gdir, "U." + o["name"])
                f = _vector_file({**(c.get("op") or {}), "op": "add_unit"}) if c else None
                if f is not None:
                    o["vector_source"] = _source(f, root)
    out = plain(out)
    edit.apply(policy, out)
    return out


def changed_sources(ops, root):
    """The vector files whose contents changed since the ops were resolved: [{file, sha256 (as resolved), now
    (sha256 today, None if the file is gone)}]. Provenance only: the layer replays from its inlined vectors."""
    out = []
    for o in ops or []:
        s = o.get("vector_source")
        if not s:
            continue
        p = edit.at_base(s["file"], root)
        now = _sha256_file(p) if p.exists() else None
        if now != s["sha256"]:
            out.append({"file": s["file"], "sha256": s["sha256"], "now": now})
    return out


def _u(key):
    return isinstance(key, str) and key.startswith("U.")


def unit_adds(ops):
    """The units the ops add (add_unit), as "U.<name>"."""
    return ["U." + o["name"] for o in ops or [] if o.get("op") == "add_unit" and o.get("name")]


def unit_needs(ops):
    """Every U.<name> the ops read (shift gates and vector keys, add_unit detector terms and gate, shift-action
    vector keys) that they don't add themselves: units an earlier layer must add. Sorted."""
    refs = set()
    for o in ops or []:
        if o.get("op") == "add_unit":
            det = o.get("detector") or {}
            refs.update(k for k in (det.get("terms") or {}) if _u(k))
            if _u(det.get("gate")):
                refs.add(det["gate"])
            sh = (o.get("action") or {}).get("shift")
            v = sh.get("vector") if isinstance(sh, dict) and "vector" in sh else sh
        else:
            if _u(o.get("gate")):
                refs.add(o["gate"])
            v = o.get("vector")
        if isinstance(v, dict) and "file" not in v:
            refs.update(k for k in v if _u(k))
    return sorted(refs - set(unit_adds(ops)))


def make_layer(parent, ops, **fields):
    """A layer record for resolved `ops` built on version `parent`: {id, parent, created, needs, ops, **fields}
    (fields: group, name, request, plan, verdict, approved_by, after). `needs` (unit_needs, outside the id): the
    U.<name> units an earlier layer adds."""
    ops = plain(ops)
    return {"id": edit_id(parent, ops), "parent": parent,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), **plain(fields),
            "needs": unit_needs(ops), "ops": ops}


# ---------------------------------------------------------------- files

def versions_dir(run_dir):
    return Path(run_dir) / "versions"


def layer_path(run_dir, lid):
    return versions_dir(run_dir) / "layers" / f"{lid}.json"


def index_path(run_dir):
    return versions_dir(run_dir) / "index.json"


def layers_of(run_dir, stack, version):
    """The ordered enabled layer ids of `version`: a prefix of the stack, or a version it held before
    (versions/index.json). ValueError for a version this run never had."""
    for k, v in enumerate(stack.versions()):
        if v == version:
            return stack._ids(stack.layers[:k])
    idx = index_path(run_dir)
    known = json.loads(idx.read_text()) if idx.exists() else {}
    if version in known and version_id(stack.base, known[version]) == version:
        return list(known[version])
    raise ValueError(f"unknown version {version}: not a version of this run's stack (now: {stack.versions()}; "
                     f"held before: {sorted(set(known) - set(stack.versions()))})")


def policy_of(run_dir, base_policy, stack, ids):
    """(policy, version, cache path) of the base with layers `ids` applied in order (any list of this run's layers,
    e.g. a version's or the layers below one layer): through effective_policy, so cached and checked the same way.
    The stack itself is not changed."""
    tmp = Stack(run_dir, stack.base, [{"id": i, "enabled": True, "verified_on": None} for i in ids])
    return effective_policy(run_dir, base_policy, tmp)


def _write_atomic(path, text=None, policy=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    if policy is not None:
        save_torch(policy, tmp)
    else:
        tmp.write_text(text)
    try:
        os.replace(tmp, path)
    except PermissionError:
        # Windows: another process holds `path` open (e.g. it is writing or reading the same cache file)
        tmp.unlink(missing_ok=True)
        raise


def write_layer(run_dir, layer):
    """Save a layer file (indent=1, human-readable); its id must match its parent and ops."""
    layer = plain(layer)
    _check_id(layer)
    _write_atomic(layer_path(run_dir, layer["id"]), json.dumps(layer, indent=1))
    return layer_path(run_dir, layer["id"])


def read_layer(run_dir, lid):
    """A layer file, checked: its id must still match its parent and ops (a layer edited by hand is refused)."""
    p = layer_path(run_dir, lid)
    if not p.exists():
        raise ValueError(f"layer {lid}: no file {p}")
    layer = json.loads(p.read_text())
    if layer.get("id") != lid:
        raise ValueError(f"layer file {p} holds id {layer.get('id')!r}, not {lid}")
    _check_id(layer)
    return layer


def _check_id(layer):
    want = edit_id(layer.get("parent"), layer.get("ops") or [])
    if layer.get("id") != want:
        raise ValueError(f"layer {layer.get('id')}: its ops or parent no longer give its id ({want}); the layer file "
                         f"was changed after it was saved")


# ---------------------------------------------------------------- the stack

class Stack:
    """versions/stack.yaml: {base, layers: [{id, enabled, verified_on}], active}. `active` is the version of a prefix
    of `layers` (its enabled ones): the whole stack unless an earlier version was checked out."""

    def __init__(self, run_dir, base, layers=None, active=None, meta=None):
        self.run_dir = Path(run_dir)
        self.base = base
        self.layers = [dict(x) for x in layers or []]
        self.active = active if active is not None else self.head()
        # other stack.yaml fields, kept as they are: base_source ("merged: <path relative to the run>" when the base
        # is a merged weights file, e.g. an old run's base/current.pt) and base_manifest (that file's history)
        self.meta = dict(meta or {})

    @property
    def path(self):
        return versions_dir(self.run_dir) / "stack.yaml"

    @classmethod
    def load(cls, run_dir, base_policy=None):
        """The run's stack. With no versions/stack.yaml yet, it is created (and saved) with `base_policy` as its base
        (the task's default policy: the caller loads it, so this module needs no Task)."""
        p = versions_dir(run_dir) / "stack.yaml"
        if p.exists():
            d = yaml.safe_load(p.read_text()) or {}
            st = cls(run_dir, d["base"], d.get("layers") or [], d.get("active"),
                     {k: v for k, v in d.items() if k not in ("base", "layers", "active")})
            st._prefix()                 # a hand-edited active that names no prefix is refused here
            return st
        if base_policy is None:
            raise ValueError(f"no {p}: give the base policy to create the stack")
        st = cls(run_dir, base_id(base_policy))
        st.save()
        return st

    def save(self):
        d = {"base": self.base, **self.meta,
             "layers": [{"id": x["id"], "enabled": bool(x["enabled"]), "verified_on": x.get("verified_on"),
                         **({"unverified": True} if x.get("unverified") else {})}
                        for x in self.layers],
             "active": self.active}
        _write_atomic(self.path, yaml.safe_dump(d, sort_keys=False))
        idx = index_path(self.run_dir)
        known = json.loads(idx.read_text()) if idx.exists() else {}
        new = {self.version_at(k): self._ids(self.layers[:k]) for k in range(len(self.layers) + 1)}
        if any(known.get(v) != ids for v, ids in new.items()):
            _write_atomic(idx, json.dumps({**known, **new}, indent=1))
        return self.path

    def versions(self):
        """The versions of the stack's prefixes, in order: [version_at(0) (the base alone), ..., head]."""
        return [self.version_at(k) for k in range(len(self.layers) + 1)]

    def index(self, lid):
        """The position of layer `lid` in the stack."""
        for i, x in enumerate(self.layers):
            if x["id"] == lid:
                return i
        raise ValueError(f"no layer {lid} in the stack; layers: {[x['id'] for x in self.layers]}")

    def checked_out(self):
        """The refusal text when an earlier version is checked out (None at the head)."""
        if self.active == self.head():
            return None
        return f"an earlier version is checked out ({self.active}); `checkout --version {self.head()}` first"

    def mark_unverified(self, first):
        """The unverified rule, after the enabled flags of layers changed from position `first` on: every enabled
        layer from `first` on whose `verified_on` is not a version of the new stack that keeps the layers below it
        as they were (version_at(k) for some k >= its position) gets `unverified: true`; one whose verified_on is
        such a version again (the change was undone) loses it. Returns the ids newly marked."""
        marked = []
        for i in range(first, len(self.layers)):
            x = self.layers[i]
            if not x["enabled"]:
                continue
            ok = x.get("verified_on") in {self.version_at(k) for k in range(i, len(self.layers) + 1)}
            if ok:
                x.pop("unverified", None)
            elif not x.get("unverified"):
                x["unverified"] = True
                marked.append(x["id"])
        return marked

    def _ids(self, layers):
        return [x["id"] for x in layers if x["enabled"]]

    def version_at(self, k):
        """The version of the first k layers (their enabled ones)."""
        return version_id(self.base, self._ids(self.layers[:k]))

    def head(self):
        return self.version_at(len(self.layers))

    def _prefix(self):
        """How many layers the active version covers (the shortest prefix with its id)."""
        for k in range(len(self.layers) + 1):
            if self.version_at(k) == self.active:
                return k
        raise ValueError(f"the active version {self.active} is not a version of this stack (base {self.base}, "
                         f"layers {[x['id'] for x in self.layers]})")

    def enabled_ids(self):
        """The ordered ids of the active version's enabled layers."""
        return self._ids(self.layers[:self._prefix()])

    def _find(self, lid):
        for x in self.layers:
            if x["id"] == lid:
                return x
        raise ValueError(f"no layer {lid} in the stack; layers: {[x['id'] for x in self.layers]}")

    def append(self, layer):
        """Save the layer file and add it on top, enabled (verified_on = its parent); it becomes active. The layer
        must be built on the active version, which must be the head (linear history). A layer accepted over a failed
        edit-check (`forced`) was never verified: verified_on None, unverified until `verify` passes."""
        layer = plain(layer)
        if "id" not in layer:
            layer["id"] = edit_id(layer.get("parent"), layer.get("ops") or [])
        if any(x["id"] == layer["id"] for x in self.layers):
            raise ValueError(f"layer {layer['id']} is already in the stack")
        if self.active != self.head():
            raise ValueError(f"an earlier version ({self.active}) is checked out; check out the head ({self.head()}) "
                             f"before adding a layer")
        if layer.get("parent") != self.active:
            raise ValueError(f"layer {layer['id']} was built on {layer.get('parent')}, not the active version "
                             f"{self.active}")
        if "needs" not in layer:
            layer["needs"] = unit_needs(layer.get("ops") or [])
        write_layer(self.run_dir, layer)
        if layer.get("forced"):
            self.layers.append({"id": layer["id"], "enabled": True, "verified_on": None, "unverified": True})
        else:
            self.layers.append({"id": layer["id"], "enabled": True, "verified_on": layer["parent"]})
        self.active = self.head()
        return layer

    def set_enabled(self, lid, enabled):
        """Turn a layer on or off; the active version becomes the head of the stack. Refused while an earlier version
        is checked out (the change would silently move the active version to the head)."""
        x = self._find(lid)
        if self.checked_out():
            raise ValueError(self.checked_out())
        x["enabled"] = bool(enabled)
        self.active = self.head()

    def checkout(self, version):
        """Make `version` (a prefix of the stack, with today's enabled flags) active."""
        for k in range(len(self.layers) + 1):
            if self.version_at(k) == version:
                self.active = version
                return
        lines = "; ".join(f"{v} ({k} layer{'s' if k != 1 else ''}: {self._ids(self.layers[:k]) or 'the base alone'})"
                          for k, v in enumerate(self.versions()))
        raise ValueError(f"{version} is not a version of this stack: checkout only moves along the current stack, to "
                         f"a prefix of its layers with today's enabled flags (another set of enabled layers is made "
                         f"with enable/disable at the head). The stack's versions: {lines}")


# ---------------------------------------------------------------- the effective policy

def cache_path(run_dir, version):
    return versions_dir(run_dir) / "cache" / f"{version}.pt"


def _stamp(policy):
    """What a cache sidecar records: the weights hash and the base id (which also covers added-unit names)."""
    from .task import policy_hash
    return {"weights_hash": policy_hash(policy), "base_id": base_id(policy)}


def _load_cached(path):
    """The cached policy if its weights hash and base id match its sidecar, else None (it is rebuilt)."""
    side = path.with_suffix(".json")
    if not (path.exists() and side.exists()):
        return None
    try:
        want = json.loads(side.read_text())
        pol = load_torch(path)
    except Exception:
        return None
    if not isinstance(want, dict):
        return None
    return pol if want.get("weights_hash") and want.get("base_id") and _stamp(pol) == \
        {k: want.get(k) for k in ("weights_hash", "base_id")} else None


def dependents(run_dir, stack, lid):
    """The enabled layers after `lid` whose ops read a unit `lid` adds (their `needs`): disabling `lid` breaks them."""
    ids = [x["id"] for x in stack.layers]
    if lid not in ids:
        raise ValueError(f"no layer {lid} in the stack; layers: {ids}")
    adds = set(unit_adds(read_layer(run_dir, lid)["ops"]))
    out = []
    for x in stack.layers[ids.index(lid) + 1:]:
        if not x["enabled"] or not adds:
            continue
        lay = read_layer(run_dir, x["id"])
        needs = lay["needs"] if "needs" in lay else unit_needs(lay["ops"])
        if adds & set(needs):
            out.append(x["id"])
    return out


def _replay_error(run_dir, stack, layer, pol, ex):
    """A ValueError naming the layer that failed to replay, and which layer adds each unit it misses."""
    who = f" ({layer['group']}/{layer['name']})" if layer.get("group") and layer.get("name") else ""
    notes = []
    needs = layer["needs"] if "needs" in layer else unit_needs(layer.get("ops") or [])
    for u in needs:
        if edit.find_added(pol, u)[1] is not None:
            continue
        by = None
        for x in stack.layers:
            try:
                if u in unit_adds(read_layer(run_dir, x["id"])["ops"]):
                    by = x
                    break
            except ValueError:
                continue
        if by is None:
            notes.append(f"{u} is added by no layer of the stack")
        elif not by["enabled"]:
            notes.append(f"{u} is added by disabled layer {by['id']}")
        else:
            notes.append(f"{u} is added by layer {by['id']}, which is not before it in the active version")
    return ValueError(f"layer {layer['id']}{who}: {ex}" + (f" ({'; '.join(notes)})" if notes else ""))


def effective_policy(run_dir, base_policy, stack=None):
    """(policy, version id, cache path) of the active version: `base_policy` with each enabled layer's ops applied in
    order by `edit.apply`. Cached at versions/cache/<version>.pt with <version>.json {weights_hash}; a cache that is
    missing, has no sidecar, or whose weights no longer hash to it is rebuilt. `base_policy` must be the stack's
    base (same base id) and is not modified."""
    from .task import policy_hash
    stack = stack if stack is not None else Stack.load(run_dir, base_policy)
    b = base_id(base_policy)
    if b != stack.base:
        raise ValueError(f"the base policy given ({b}) is not this stack's base ({stack.base})")
    ids = stack.enabled_ids()
    version = version_id(stack.base, ids)
    if version != stack.active:
        raise ValueError(f"the stack's active version {stack.active} doesn't match its layers ({version})")
    path = cache_path(run_dir, version)
    pol = _load_cached(path)
    if pol is not None:
        return pol, version, path
    pol = copy.deepcopy(base_policy)
    done = []
    for lid in ids:
        layer = read_layer(run_dir, lid)
        try:
            pol, _ = edit.apply(pol, layer["ops"])
        except Exception as ex:
            raise _replay_error(run_dir, stack, layer, pol, ex) from ex
        done.append(lid)
        if layer.get("after") and layer.get("parent") == version_id(stack.base, done[:-1]) \
                and policy_hash(pol) != layer["after"]:
            raise ValueError(f"layer {lid} replayed on its own parent gives weights {policy_hash(pol)}, not the "
                             f"{layer['after']} it recorded")
    stamp = _stamp(pol)
    try:
        _write_atomic(path, policy=pol)
    except PermissionError:
        # another process holds the file (on Windows, while it writes or reads the same version): it should hold
        # these weights; re-read and verify instead of failing
        try:
            held = _stamp(load_torch(path))
        except Exception:
            held = None
        if held != stamp:
            raise ValueError(f"the cache {path} is held by another process and doesn't hold version {version} "
                             f"({held} != {stamp}); remove it and retry")
    side = path.with_suffix(".json")
    try:
        _write_atomic(side, json.dumps(stamp))
    except PermissionError:
        try:
            ok = json.loads(side.read_text()) == stamp
        except Exception:
            ok = False
        if not ok:
            raise ValueError(f"the cache sidecar {side} is held by another process and doesn't match version "
                             f"{version}; remove it and retry")
    return pol, version, path


# ---------------------------------------------------------------- a run's base

MERGED = "merged: "


def run_base(run_dir, load_default, base_file=None):
    """(stack, base policy) of a run. `load_default()` loads the task's default policy (called only when the base
    is that policy). With no versions/stack.yaml yet the stack is created: an old run with base/current.pt (today's
    edit-accept) is imported once as a merged base (base_source "merged: base/current.pt", base_manifest {history:
    base/versions.json}); otherwise the base is the default policy, and when its file (`base_file`) has a
    <file>.manifest.json next to it (a merged edit used as the task's policy) that manifest is recorded as
    base_manifest. The old files are left in place. A merged base file that has gone missing is a ValueError naming
    it."""
    run_dir = Path(run_dir)
    if (versions_dir(run_dir) / "stack.yaml").exists():
        st = Stack.load(run_dir)
        src = st.meta.get("base_source")
        if isinstance(src, str) and src.startswith(MERGED):
            f = run_dir / src[len(MERGED):]
            if not f.is_file():
                raise ValueError(f"this run's base is the merged file {f} ({src}), which is missing: restore it, or "
                                 f"move {versions_dir(run_dir)}/ aside to start the run's versions again")
            return st, load_torch(f)
        return st, load_default()
    cur = run_dir / "base" / "current.pt"
    if cur.exists():
        pol = load_torch(cur)
        vj = run_dir / "base" / "versions.json"
        hist = json.loads(vj.read_text()) if vj.exists() else []
        st = Stack(run_dir, base_id(pol), meta={"base_source": MERGED + "base/current.pt",
                                                "base_manifest": {"history": hist}})
        st.save()
        return st, pol
    pol = load_default()
    man = Path(str(base_file) + ".manifest.json") if base_file else None
    if man is not None and man.is_file():
        try:
            meta = {"base_manifest": json.loads(man.read_text())}
        except ValueError as e:
            raise ValueError(f"{man} (the manifest of the task's policy file) is not JSON: {e}") from None
        st = Stack(run_dir, base_id(pol), meta=meta)
        st.save()
        return st, pol
    return Stack.load(run_dir, pol), pol
