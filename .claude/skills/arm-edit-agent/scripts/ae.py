"""arm-edit-agent tools (legacy entry point). The commands now live in the armedit package (armedit.ops); this
shim keeps today's arguments working: `python ae.py <command> --task <adapter.py> [--run <dir>] ...`.
Run `python ae.py --help` for the command list, `python ae.py <command> --help` for each command's options.
"""
from armedit.cli.main import legacy_main
from armedit.ops.edits import refuse_unitless_ops  # noqa: F401  (old tests import it from ae)

if __name__ == "__main__":      # guarded: rollout workers (spawn) re-import this file as __main__'s source
    legacy_main()
