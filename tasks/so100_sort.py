"""Legacy adapter shim: the task now lives in the package (armedit.tasks.so100.sort); NAME keeps the old run directory."""
import sys
from pathlib import Path

from armedit.registry import get_task

# the old dashboard and tests import the old arm/ modules after loading this adapter
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "arm"))
_ns = get_task("so100/sort").as_adapter_namespace()
globals().update(_ns)
DESCRIPTION = ('An SO-100 robot arm picks up a block from the table and drops it into a bin by color: '
               'red blocks go in the left bin, blue blocks in the right bin. It reaches over the block, '
               'lowers with the gripper pointing down, closes the jaw, lifts, carries the block over the'
               ' bin, opens the jaw, and returns to its home pose.')      # literal: the dashboard reads it statically (test_registry checks it matches the package)
NAME = "so100_sort"      # old runs/so100_sort directory (the old dashboard and ae.py use it)
MODEL = _ns["MODEL"].parent / "so100_sort_bc.pt"      # literal name: the dashboard reads it statically
