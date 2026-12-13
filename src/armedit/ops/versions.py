"""Version commands (docs/superpowers/specs/2026-12-11-armedit-versioning-design.md): history, show, diff, enable,
disable, revert, checkout, verify, merge. They read and change the run's stack (armedit.versions); every refusal is
a SystemExit with the reason (run_op turns it into OpRefused)."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

from .. import behavior as B
from .. import edit, versions
from ..policy import save_torch
from ..task import policy_hash
from .context import emit


# ---------------------------------------------------------------- shared

def _stack(ctx):
    """(stack, base policy) of the run. The base is the stack's own (the task's default policy, or a merged file)."""
    if ctx.get("version") is None:
        raise SystemExit("this run has no versions yet: the task has no policy (train one first)")
    t = copy.copy(ctx["task"])
    t.base = None                                  # load_policy() then loads the task's default policy
    try:
        return versions.run_base(ctx["run"], t.load_policy)
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(f"cannot read this run's stack: {e}") from None


def _lid(stack, s):
    """A layer id from a full id or a unique prefix."""
    ids = [x["id"] for x in stack.layers]
    if s in ids:
        return s
    hits = [i for i in ids if i.startswith(str(s))]
    if len(hits) == 1:
        return hits[0]
    if hits:
        raise SystemExit(f"{s!r} names several layers: {hits}")
    raise SystemExit(f"no layer {s!r} in the stack; layers: {ids}")


def _read(ctx, lid):
    try:
        return versions.read_layer(ctx["run"], lid)
    except ValueError as e:
        raise SystemExit(str(e)) from None


def _policy(ctx, base, stack, ids):
    try:
        return versions.policy_of(ctx["run"], base, stack, ids)
    except ValueError as e:
        raise SystemExit(str(e)) from None


def _who(layer):
    return f"{layer.get('group')}/{layer.get('name')}" if layer.get("group") else (layer.get("name") or "")


def tensor_diff(a, b):
    """The weight tensors that differ between policies a and b: [{tensor, shape_before, shape_after,
    max_abs_change}]. For a tensor whose shape changed (an added unit), the change is over the shared part."""
    sa, sb = a.state_dict(), b.state_dict()
    out = []
    for k in list(sa) + [k for k in sb if k not in sa]:
        ta, tb = sa.get(k), sb.get(k)
        row = {"tensor": k, "shape_before": list(ta.shape) if ta is not None else None,
               "shape_after": list(tb.shape) if tb is not None else None}
        if ta is None or tb is None:
            out.append({**row, "max_abs_change": None})
            continue
        if ta.dim() != tb.dim():
            out.append({**row, "max_abs_change": None})
            continue
        cut = tuple(slice(0, min(x, y)) for x, y in zip(ta.shape, tb.shape))
        d = (tb[cut].double() - ta[cut].double()).abs()
        m = float(d.max()) if d.numel() else 0.0
        if m > 0 or list(ta.shape) != list(tb.shape):
            out.append({**row, "max_abs_change": m})
    return out


def _apply(stack, ctx, base):
    """Check that the changed stack replays (refused otherwise, with nothing saved), save it, build its cache."""
    try:
        _, version, _ = versions.effective_policy(ctx["run"], base, stack)
    except ValueError as e:
        raise SystemExit(f"{e}; nothing changed") from None
    stack.save()
    return version


def _set(ctx, args, enabled):
    stack, base = _stack(ctx)
    lid = _lid(stack, args.edit)
    if stack.checked_out():
        raise SystemExit(stack.checked_out())
    i = stack.index(lid)
    x = stack.layers[i]
    if bool(x["enabled"]) == enabled:
        return stack, lid, [], f"{lid} was already {'enabled' if enabled else 'disabled'}"
    if not enabled:
        chain = _dependents(ctx, stack, lid)
        if chain:
            adds = versions.unit_adds(_read(ctx, lid)["ops"])
            raise SystemExit(f"layer {lid} adds {adds}, which enabled later layers need: {chain} (directly or through "
                             f"each other). Disable those first (last to first), or `revert --edit {lid}` to turn off "
                             f"{lid} and every layer after it")
    stack.set_enabled(lid, enabled)
    marked = stack.mark_unverified(i)
    _apply(stack, ctx, base)
    return stack, lid, marked, None


def _dependents(ctx, stack, lid):
    """Every enabled later layer that needs a unit `lid` adds, directly or through a chain (B needs A's unit, C
    needs B's): versions.dependents applied repeatedly."""
    out, todo = [], [lid]
    while todo:
        cur = todo.pop(0)
        try:
            deps = versions.dependents(ctx["run"], stack, cur)
        except ValueError as e:
            raise SystemExit(str(e)) from None
        for d in deps:
            if d not in out:
                out.append(d)
                todo.append(d)
    return sorted(out, key=stack.index)


def _result(stack, lid, marked, **kw):
    return {"edit": lid, "version": stack.active, "unverified": marked,
            **({"next": f"`verify --edit <id>` for {marked} (re-runs their edit-check on this stack); merge refuses "
                        f"unverified layers"} if marked else {}), **kw}


# ---------------------------------------------------------------- commands

def cmd_history(ctx, args):
    stack, _ = _stack(ctx)
    active_ids = set(stack.enabled_ids())
    rows = []
    for x in stack.layers:
        lay = _read(ctx, x["id"])
        rows.append({"id": x["id"], "group": lay.get("group"), "name": lay.get("name"), "request": lay.get("request"),
                     "verdict": lay.get("verdict"), "enabled": bool(x["enabled"]), "verified_on": x.get("verified_on"),
                     "unverified": bool(x.get("unverified")), "in_active": x["id"] in active_ids,
                     **({"forced": lay["forced"]} if lay.get("forced") else {})})
    out = {"base": stack.base, "base_source": stack.meta.get("base_source"), "active": stack.active,
           "head": stack.head(), "checked_out": stack.active != stack.head(), "layers": rows,
           "versions": [{"version": v, "layers": stack._ids(stack.layers[:k])} for k, v in enumerate(stack.versions())]}
    return emit(ctx, "history", out)


def _op_summary(o):
    amount = next((o[k] for k in ("amount", "scale", "delta", "value") if k in o), None)
    return {"kind": o.get("op"), "layer": o.get("layer"), "card": o.get("card"), "gate": o.get("gate"),
            "amount": amount}


def cmd_show(ctx, args):
    stack, base = _stack(ctx)
    lid = _lid(stack, args.edit)
    lay = _read(ctx, lid)
    i = stack.index(lid)
    below = stack._ids(stack.layers[:i])
    touched, why = None, None
    try:
        before, on, _ = versions.policy_of(ctx["run"], base, stack, below)
        touched = tensor_diff(before, edit.apply(before, lay["ops"])[0])
    except (ValueError, KeyError) as e:         # e.g. a unit it needs is added by a disabled layer
        why = f"can't replay it on the enabled layers below it: {e}"
        on = None
    sources = []
    changed = {(c["file"], c["sha256"]) for c in versions.changed_sources(lay["ops"], ctx.get("root"))}
    for n, o in enumerate(lay["ops"]):
        s = o.get("vector_source")
        if s:
            sources.append({"op": n, "file": s["file"], "sha256": s["sha256"],
                            "matches": (s["file"], s["sha256"]) not in changed})
    x = stack.layers[i]
    out = {"id": lid, "group": lay.get("group"), "name": lay.get("name"), "parent": lay.get("parent"),
           "request": lay.get("request"), "verdict": lay.get("verdict"), "approved_by": lay.get("approved_by"),
           **({"forced": lay["forced"]} if lay.get("forced") else {}),
           "enabled": bool(x["enabled"]), "verified_on": x.get("verified_on"), "unverified": bool(x.get("unverified")),
           "needs": lay.get("needs", versions.unit_needs(lay["ops"])), "adds": versions.unit_adds(lay["ops"]),
           "ops": [_op_summary(o) for o in lay["ops"]], "touched_on": on, "touched": touched,
           **({"touched_error": why} if why else {}), "sources": sources}
    return emit(ctx, "show", out, lid)


def cmd_diff(ctx, args):
    stack, base = _stack(ctx)
    src, dst = getattr(args, "from"), args.to or stack.active
    try:
        a_ids, b_ids = versions.layers_of(ctx["run"], stack, src), versions.layers_of(ctx["run"], stack, dst)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    a, _, _ = _policy(ctx, base, stack, a_ids)
    b, _, _ = _policy(ctx, base, stack, b_ids)
    out = {"from": src, "to": dst, "added": [i for i in b_ids if i not in a_ids],
           "removed": [i for i in a_ids if i not in b_ids], "tensors": tensor_diff(a, b)}
    return emit(ctx, "diff", out, f"{src}-{dst}")


def cmd_enable(ctx, args):
    stack, lid, marked, note = _set(ctx, args, True)
    return emit(ctx, "enable", _result(stack, lid, marked, **({"note": note} if note else {})), lid)


def cmd_disable(ctx, args):
    stack, lid, marked, note = _set(ctx, args, False)
    return emit(ctx, "disable", _result(stack, lid, marked, **({"note": note} if note else {})), lid)


def cmd_revert(ctx, args):
    """Disable the layer and every later layer: the state before it (dependents go with it)."""
    stack, base = _stack(ctx)
    lid = _lid(stack, args.edit)
    if stack.checked_out():
        raise SystemExit(stack.checked_out())
    i = stack.index(lid)
    off = [x["id"] for x in stack.layers[i:] if x["enabled"]]
    for x in off:
        stack.set_enabled(x, False)
    marked = stack.mark_unverified(i)
    _apply(stack, ctx, base)
    return emit(ctx, "revert", _result(stack, lid, marked, disabled=off), lid)


def cmd_checkout(ctx, args):
    stack, base = _stack(ctx)
    try:
        stack.checkout(args.version)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    _apply(stack, ctx, base)
    head = stack.head()
    return emit(ctx, "checkout", {"version": stack.active, "head": head, "layers": stack.enabled_ids(),
                                  **({"note": "an earlier version is checked out: edit-accept, enable, disable and "
                                              f"revert are refused until `checkout --version {head}`"}
                                     if stack.active != head else {})}, args.version)


def cmd_verify(ctx, args):
    """Re-run the layer's edit-check (its group/name request.yaml and plan.yaml, which must still give the layer's
    recorded request and ops) on the enabled layers below it in the active version. On pass, verified_on = the
    active version and `unverified` is cleared. The group's status.yaml is left as it was (a re-check of an
    accepted layer is not a workflow step); the result is logged to decisions.md."""
    from .. import workflow
    stack, base = _stack(ctx)
    lid = _lid(stack, args.edit)
    if lid not in stack.enabled_ids():
        raise SystemExit(f"{lid} is not in the active version {stack.active} (disabled, or after the checked-out "
                         f"version): enable it (or check out the head) first")
    lay = _read(ctx, lid)
    if not lay.get("group") or not lay.get("name"):
        raise SystemExit(f"{lid} has no group/name: only a layer accepted from a group edit (edit-accept) can be "
                         f"re-checked")
    i = stack.index(lid)
    below = stack._ids(stack.layers[:i])
    pol, on, path = _policy(ctx, base, stack, below)
    gdir = B.group_dir(ctx["run"], lay["group"])
    d = gdir / "edits" / lay["name"]
    if not ((d / "request.yaml").exists() and (d / "plan.yaml").exists()):
        raise SystemExit(f"verify: {d} has no request.yaml/plan.yaml to re-check {lid} with")
    if versions.plain(B.read_yaml(d / "request.yaml")) != versions.plain(lay.get("request")):
        raise SystemExit(f"verify: {d / 'request.yaml'} is not the request {lid} was accepted with; restore it (the "
                         f"layer records it) to re-check this layer")
    t = copy.copy(ctx["task"])
    t.base = Path(path).resolve()
    plan = B.read_yaml(d / "plan.yaml")
    try:
        now = versions.resolve_layer_ops(pol, plan["ops"], t, ctx.get("root"), run=ctx["run"], gdir=gdir)
    except (ValueError, KeyError) as e:
        raise SystemExit(f"verify: {d / 'plan.yaml'} no longer resolves on {on}: {e}") from None
    ops_match = versions.canonical(versions._id_ops(now)) == versions.canonical(versions._id_ops(lay["ops"]))
    if not ops_match:
        raise SystemExit(f"verify: {d / 'plan.yaml'} resolves on {on} to other ops than {lid} recorded (the plan, a "
                         f"card or a direction file changed since it was accepted); the layer replays its recorded "
                         f"ops, so re-checking the plan would check another edit")
    ctx2 = {**ctx, "task": t, "version": on}
    ctx2.pop("runner", None)
    st_file = gdir / "status.yaml"
    kept = st_file.read_bytes() if st_file.exists() else None
    try:
        res = workflow.edit_check(ctx2, SimpleNamespace(group=lay["group"], name=lay["name"], save=False,
                                                        random=args.random,
                                                        force_reason=f"verify --edit {lid}: re-checking an accepted "
                                                                     f"layer on {on}"))
    finally:
        if kept is not None:
            st_file.write_bytes(kept)
        if "runner" in ctx2:
            ctx2["runner"].close()
            ctx2["runner"].db.close()
    passed = bool(res["passed"])
    x = stack.layers[i]
    if passed:
        x["verified_on"] = stack.active
        x.pop("unverified", None)
    else:                                       # it fails on this stack: not verified on any version until it passes
        x["verified_on"] = None
        x["unverified"] = True
    stack.save()
    B.decision(gdir, f"verify {lid} ({_who(lay)}) on {on} (active {stack.active}): "
                     f"{'passed' if passed else 'failed ' + str(res['failed'])}")
    out = {"edit": lid, "passed": passed, "checked_on": on, "ops_match": ops_match,
           "verified_on": x.get("verified_on"), "unverified": bool(x.get("unverified")), "failed": res["failed"],
           "weak_checks": res["weak_checks"], "effects_val": res["effects_val"], "checks": res["checks"],
           "next": "merge can include it" if passed else
                   f"it fails on this stack: disable it (`disable --edit {lid}`), or re-plan the edit"}
    return emit(ctx, "verify", out, lid)


def cmd_merge(ctx, args):
    """The active version's effective policy as a plain weights file (a merged edit) and <file>.manifest.json. The
    manifest lists each layer (with `forced` for one accepted over a failed edit-check) and carries on the history
    that came with the base (`base_manifest`). Refused: unverified enabled layers (without --force-reason), and an
    output inside the run's versions/ folder or onto the base's own file."""
    stack, base = _stack(ctx)
    out = Path(args.out).resolve()
    vdir = versions.versions_dir(ctx["run"]).resolve()
    if out == vdir or vdir in out.parents:
        raise SystemExit(f"merge --out {out}: inside the run's {vdir} (armedit's own files); write it elsewhere")
    t = copy.copy(ctx["task"])
    t.base = None
    src = stack.meta.get("base_source")
    base_files = [ctx["run"] / src[len(versions.MERGED):]] if isinstance(src, str) and src.startswith(versions.MERGED) \
        else [t.policy_file()]
    if any(f is not None and Path(f).resolve() == out for f in base_files):
        raise SystemExit(f"merge --out {out}: that is the base policy's own file; write the merged edit elsewhere")
    ids = stack.enabled_ids()
    unver = [x["id"] for x in stack.layers if x["id"] in ids and x.get("unverified")]
    if unver and not args.force_reason:
        raise SystemExit(f"unverified enabled layers {unver}: the layers below them changed since they were checked. "
                         f"`verify --edit <id>` each, or re-run with --force-reason '<why>' (recorded in the manifest)")
    try:
        pol, version, _ = versions.effective_policy(ctx["run"], base, stack)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    out.parent.mkdir(parents=True, exist_ok=True)
    save_torch(pol, out)
    rows = []
    for lid in ids:
        lay = _read(ctx, lid)
        rows.append({"id": lid, "group": lay.get("group"), "name": lay.get("name"), "request": lay.get("request"),
                     **({"forced": lay["forced"]} if lay.get("forced") else {})})
    forced_layers = [{"id": r["id"], "forced": r["forced"]} for r in rows if r.get("forced")]
    src = stack.meta.get("base_source") or f"default policy of task {getattr(ctx['task'], 'ref', ctx['task'])}"
    man = {"base": stack.base, "base_source": src, "layers": rows, "version": version,
           "weights_hash": policy_hash(pol),
           **({"base_manifest": stack.meta["base_manifest"]} if stack.meta.get("base_manifest") else {}),
           **({"forced": args.force_reason, "unverified": unver} if unver else {})}
    mp = out.with_name(out.name + ".manifest.json")
    mp.write_text(json.dumps(versions.plain(man), indent=1))
    return emit(ctx, "merge", {"out": str(out), "manifest": str(mp), "version": version,
                               "weights_hash": man["weights_hash"], "layers": ids,
                               **({"forced_layers": forced_layers} if forced_layers else {}),
                               **({"forced": args.force_reason, "unverified": unver} if unver else {})})
