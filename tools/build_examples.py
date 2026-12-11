"""Maintainer tool: build src/armedit/examples/runs/ from an archive of the original research runs (read only).

    uv run python tools/build_examples.py <archive>

<archive> is the research code's archived `runs/` folder (the 2026-12-10 snapshot the packaged examples were
built from), which holds so100_sort/ and so100_stack/ run folders; it is kept outside this repository. Users
never need this: the examples ship in the package.

Copies the curated groups (never caches, banks, held-out data, retired cards or results), rewrites
`--task tasks/so100_<t>.py` to the task key and absolute paths to workspace-relative ones. Deterministic:
running it again rewrites the same files."""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "src" / "armedit" / "examples" / "runs" / "so100"

# (archive run folder, task folder in the example, groups to copy)
SOURCES = [
    ("so100_sort", "sort", ["bin_swap", "placement", "release_height"]),
    ("so100_stack", "stack", ["placement"]),      # holds the 1 cm edit: edits/left_1cm
]
SKIP_DIRS = {"bank", "heldout", "_retired", "results", "__pycache__"}
TEXT = {".yaml", ".yml", ".json", ".md"}

_ABS = re.compile(r"""[A-Za-z]:(?:\\{1,2}|/)[^\s"',]*""")
_TASK = re.compile(r"tasks[/\\]+so100_(\w+)\.py")
_RUNS = re.compile(r"runs/so100_(\w+)")


def _abs_to_relative(m: re.Match) -> str:
    p = re.sub(r"\\+|/+", "/", m.group(0))
    i = p.find("runs/")
    if i < 0:
        raise SystemExit(f"cannot make {m.group(0)!r} workspace-relative (no runs/ in it)")
    return p[i:]


def rewrite(text: str) -> str:
    text = _ABS.sub(_abs_to_relative, text)
    text = _TASK.sub(lambda m: f"so100/{m.group(1)}", text)
    return _RUNS.sub(lambda m: f"runs/so100/{m.group(1)}", text)


def copy_tree(src: Path, dst: Path) -> None:
    for f in sorted(src.rglob("*")):
        rel = f.relative_to(src)
        if not f.is_file() or SKIP_DIRS & set(rel.parts) or f.suffix == ".sqlite":
            continue
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if f.suffix in TEXT:
            out.write_text(rewrite(f.read_text(encoding="utf8")), encoding="utf8", newline="\n")
        else:
            shutil.copyfile(f, out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build src/armedit/examples/runs/ from archived research runs.")
    ap.add_argument("archive", type=Path, help="the archived runs/ folder (holds so100_sort/, so100_stack/)")
    archive = ap.parse_args(argv).archive
    for run, _, groups in SOURCES:
        for g in groups:
            if not (archive / run / "groups" / g).is_dir():
                raise SystemExit(f"{archive / run / 'groups' / g} not found: is {archive} the archived runs/ folder?")
    if OUT.exists():
        shutil.rmtree(OUT)
    for run, task, groups in SOURCES:
        for g in groups:
            copy_tree(archive / run / "groups" / g, OUT / task / "groups" / g)
    total = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"wrote {sum(1 for f in OUT.rglob('*') if f.is_file())} files, {total / 1e6:.2f} MB to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
