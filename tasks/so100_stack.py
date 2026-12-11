"""Legacy adapter shim: the task now lives in the package (armedit.tasks.so100.stack); NAME keeps the old run directory."""
import sys
from pathlib import Path

from armedit.registry import get_task

# the old dashboard and tests import the old arm/ modules after loading this adapter
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "arm"))
_ns = get_task("so100/stack").as_adapter_namespace()
globals().update(_ns)
DESCRIPTION = ('An SO-100 robot arm picks up a small red block from the table and stacks it on top of a '
               'larger blue base block. It reaches over the red block, lowers with the gripper pointing '
               "down, closes the jaw, lifts, carries the block over the base, lowers it onto the base's "
               'top, opens the jaw, backs away upward and returns to its home pose. Block positions come'
               ' from noisy perception.')      # literal: the dashboard reads it statically (test_registry checks it matches the package)
NAME = "so100_stack"      # old runs/so100_stack directory (the old dashboard and ae.py use it)
MODEL = _ns["MODEL"].parent / "so100_stack_bc.pt"      # literal name: the dashboard reads it statically
