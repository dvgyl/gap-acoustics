"""python -m studies <name> [<name> ...] | --all | --list"""
from __future__ import annotations

import argparse
import importlib
import pkgutil
import re
import sys
import time
import traceback
from pathlib import Path

import studies


def discover() -> list[str]:
    """Names of all studies: modules in studies/ with a top-level run() or main().

    The check reads the source text, so helper modules are not imported.
    """
    names = []
    for m in pkgutil.iter_modules(studies.__path__):
        if m.name.startswith("_"):
            continue
        path = Path(studies.__path__[0]) / (f"{m.name}/__init__.py" if m.ispkg else f"{m.name}.py")
        if path.is_file() and re.search(r"^def (run|main)\(", path.read_text(errors="replace"), re.M):
            names.append(m.name)
    return sorted(names)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m studies", description="Run studies; each writes results/<name>.json.")
    ap.add_argument("names", nargs="*", help="study names (file names in studies/ without .py)")
    ap.add_argument("--all", action="store_true", help="run every study")
    ap.add_argument("--list", action="store_true", help="list the studies and stop")
    args = ap.parse_args(argv)

    known = discover()
    if args.list:
        print("\n".join(known))
        return 0
    names = known if args.all else args.names
    if not names:
        ap.print_help()
        return 2
    unknown = [n for n in names if n not in known]
    if unknown:
        print(f"unknown studies: {', '.join(unknown)}. Known: {', '.join(known)}", file=sys.stderr)
        return 2

    failed = []
    for name in names:
        t0 = time.perf_counter()
        try:
            mod = importlib.import_module(f"studies.{name}")
            entry = getattr(mod, "run", None) or getattr(mod, "main")
            entry()
            print(f"[ok]   {name} ({time.perf_counter() - t0:.1f} s)")
        except Exception:
            failed.append(name)
            print(f"[fail] {name}", file=sys.stderr)
            traceback.print_exc()
    if failed:
        print(f"failed: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
