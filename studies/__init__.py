"""Studies: one module per result file.

Run a study from the project folder with `python -m studies <name>`, or all of
them with `python -m studies --all`. A study is any module in this folder
whose name does not start with "_" and that defines `run()` (or `main()`). To add a study,
add a file; nothing else needs an edit.

A study writes its result with `write_result`. The file records the code
version, the inputs and the air properties, and it is written atomically.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DATA = ROOT / "data"

__all__ = ["ROOT", "RESULTS", "DATA", "code_version", "write_result", "read_result", "to_jsonable"]


def code_version() -> dict:
    """Package version, a hash of all library sources, and the versions of the main packages."""
    import scipy

    import gap_acoustics

    h = hashlib.sha256()
    pkg = Path(gap_acoustics.__file__).resolve().parent
    for p in sorted(pkg.rglob("*.py")):
        if p.name.startswith("._"):
            continue
        h.update(p.relative_to(pkg).as_posix().encode())
        h.update(p.read_bytes())
    return {
        "gap_acoustics": gap_acoustics.__version__,
        "source_sha256": h.hexdigest(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def to_jsonable(x):
    """Convert numpy values, tuples and dataclasses to plain JSON types."""
    import dataclasses

    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {"type": type(x).__name__, **{k: to_jsonable(v) for k, v in dataclasses.asdict(x).items()}}
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return to_jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if np.isfinite(v) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, complex):
        return {"re": x.real, "im": x.imag}
    return x


def write_result(name: str, data: dict, inputs: dict, air) -> Path:
    """Write results/<name>.json atomically (temporary file, then rename)."""
    RESULTS.mkdir(exist_ok=True)
    doc = {
        "study": name,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "code_version": code_version(),
        "air": air.as_dict(),
        "inputs": to_jsonable(inputs),
        "data": to_jsonable(data),
    }
    target = RESULTS / f"{name}.json"
    fd, tmp = tempfile.mkstemp(prefix=f".{name}.", suffix=".tmp", dir=RESULTS)
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(doc, fh, indent=1)
            fh.write("\n")
        os.replace(tmp, target)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return target


def read_result(name: str) -> dict:
    """Read results/<name>.json."""
    with open(RESULTS / f"{name}.json") as fh:
        return json.load(fh)
