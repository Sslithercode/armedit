"""Operations: every command of the agent CLI as a function. `run_op(name, task, workspace, **params)` runs one
and returns its result; `COMMANDS` describes them (the `armedit` CLI and the compatibility parser,
cli.main.build_legacy_parser, are built from it)."""

from .commands import COMMANDS, Command, Param, run_op
from .context import OpRefused

__all__ = ["COMMANDS", "Command", "Param", "run_op", "OpRefused"]
