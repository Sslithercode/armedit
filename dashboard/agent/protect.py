"""Protection check for a launched agent run: which files outside the run's own adapter and run folder were
added, removed or changed under the protected roots (runs/, tasks/, models/, arm/, .claude/).

A file is compared by [size, mtime_ns]. Python bytecode caches (__pycache__/, *.pyc) are skipped: importing a
module writes them, and they are not content."""
import os
from pathlib import Path

ROOT_NAMES = ("runs", "tasks", "models", "arm", ".claude")


def default_roots(root: Path) -> list:
    return [Path(root) / n for n in ROOT_NAMES]


def _norm(p) -> str:
    return os.path.normcase(os.path.abspath(str(p)))


def _excluded(path: str, excl: list) -> bool:
    return any(path == e or path.startswith(e + os.sep) for e in excl)


def snapshot(roots, exclude) -> dict:
    """{absolute path: [size, mtime_ns]} for every file under roots, minus exclude (files or folders)."""
    excl = [_norm(e) for e in exclude]
    out = {}
    for r in roots:
        r = Path(r)
        if r.is_file():
            files = [(str(r.parent), [r.name])]
        elif r.is_dir():
            files = []
            for dirpath, dirnames, filenames in os.walk(r):
                dirnames[:] = [d for d in dirnames if d != "__pycache__"
                               and not _excluded(_norm(os.path.join(dirpath, d)), excl)]
                files.append((dirpath, filenames))
        else:
            continue
        for dirpath, names in files:
            for n in names:
                if n.endswith(".pyc"):
                    continue
                p = os.path.join(dirpath, n)
                if _excluded(_norm(p), excl):
                    continue
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                out[os.path.abspath(p)] = [st.st_size, st.st_mtime_ns]
    return out


def changed(baseline: dict, roots, exclude) -> list:
    """Sorted paths added, removed or changed since baseline (outside exclude)."""
    excl = [_norm(e) for e in exclude]
    now = snapshot(roots, exclude)
    base = {k: v for k, v in baseline.items() if not _excluded(_norm(k), excl)}
    return sorted(p for p in set(base) | set(now) if base.get(p) != now.get(p))
