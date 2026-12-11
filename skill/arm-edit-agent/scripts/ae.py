"""arm-edit-agent tools (legacy entry point). The commands live in the installed armedit package (armedit.ops); this
shim keeps the old arguments working from any folder: `python ae.py <command> --task <adapter.py or so100/sort>
[--run <dir>] ...`. The `armedit <command> --task so100/sort --workspace W ...` CLI runs the same commands.
Run `python ae.py --help` for the command list, `python ae.py <command> --help` for each command's options.
"""
from armedit.cli.main import legacy_main

if __name__ == "__main__":      # guarded: rollout workers (spawn) re-import this file as __main__'s source
    legacy_main()
