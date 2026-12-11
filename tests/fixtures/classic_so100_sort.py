"""A classic task adapter file, the form the compatibility `--task <adapter.py>` and `Task(path)` take: module-level
NAME, DESCRIPTION, ACTIONS, VARIABLES, make_env and load_policy. Like the original research code's sorting adapter
(archived outside the repo), it re-exports the packaged sorting task and keeps the old NAME (run directory
runs/so100_sort)."""
from armedit.registry import get_task

globals().update(get_task("so100/sort").as_adapter_namespace())
NAME = "so100_sort"
