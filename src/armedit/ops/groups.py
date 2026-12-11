"""The behavior-group workflow commands (the original research CLI's `addg` commands): each runs one
armedit.workflow step, which refuses to run before its prerequisite checkpoint passes unless forced with a reason (logged to decisions.md)."""

from .. import workflow
from .context import wf

STEPS = {
    "group-check": workflow.group_check,
    "localize": workflow.localize,
    "subsets": workflow.subsets,
    "set-type": workflow.set_type,
    "design-unit": workflow.design_unit,
    "coupling": workflow.coupling,
    "sensitivity": workflow.sensitivity,
    "group-rulebook": workflow.group_rulebook,
    "request-check": workflow.request_check,
    "plan-check": workflow.plan_check,
    "edit-accept": workflow.edit_accept,
    "status": workflow.show_status,
    "verdict": workflow.verdict,
}

COMMANDS = {name: wf(fn, name) for name, fn in STEPS.items()}
