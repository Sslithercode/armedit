"""Legacy adapter shim: the task now lives in the package (armedit.tasks.so100.transport); NAME keeps the old run directory."""
import sys
from pathlib import Path

from armedit.registry import get_task

# the old dashboard and tests import the old arm/ modules after loading this adapter
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "arm"))
_ns = get_task("so100/transport").as_adapter_namespace()
globals().update(_ns)
DESCRIPTION = ('An SO-100 robot arm picks up a red block on its right, lifts it, carries it over a 4 cm '
               'wall that runs straight out from the robot along the middle of the table, and sets it '
               'down on a green target pad on its left. It reaches over the block, lowers with the '
               'gripper pointing down, closes the jaw, lifts, carries the block across above the wall, '
               'lowers it onto the pad, opens the jaw, backs away upward and returns to its home pose. '
               'Block and pad positions come from noisy perception. The wall is fixed: x = 0, y from '
               '-0.34 to -0.13, 4 cm tall, 1 cm thick.')      # literal: the dashboard reads it statically (test_registry checks it matches the package)
NAME = "so100_transport"      # old runs/so100_transport directory (the old dashboard and ae.py use it)
MODEL = _ns["MODEL"].parent / "so100_transport_bc.pt"      # literal name: the dashboard reads it statically
