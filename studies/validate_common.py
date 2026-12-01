"""Shared helpers for the validation studies (validate_E1 ... validate_E8).

Each study compares the model with digitized published data in `data/`.
No parameter is fitted. Each study writes one JSON file in `results/`.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gap_acoustics as ga  # noqa: E402


# ---------------------------------------------------------------- data files
def _scalar(text: str):
    t = text.strip()
    if t.startswith('"') and t.endswith('"'):
        return t[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    if t in ("true", "false"):
        return t == "true"
    if t in ("null", "~", ""):
        return None
    try:
        return int(t)
    except ValueError:
        pass
    try:
        return float(t)
    except ValueError:
        return t


def _split_flow(body: str):
    items, cur, quote = [], "", False
    for ch in body:
        if ch == '"':
            quote = not quote
        if ch == "," and not quote:
            items.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip():
        items.append(cur)
    return [_scalar(x) for x in items]


def load_yaml(name: str) -> dict:
    """Read the YAML subset of the data files: nested mappings, scalars, flow lists."""
    root: dict = {}
    stack = [(-1, root)]
    for raw in (DATA / name).read_text().splitlines():
        line = raw.rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        key, _, rest = line.strip().partition(":")
        while stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1]
        rest = rest.strip()
        if rest == "":
            parent[key] = {}
            stack.append((indent, parent[key]))
        elif rest.startswith("[") and rest.endswith("]"):
            parent[key] = _split_flow(rest[1:-1])
        else:
            parent[key] = _scalar(rest)
    return root


def load_csv(name: str) -> list[dict]:
    """Rows of a data CSV as dicts. Numbers become floats; empty cells become nan."""
    with open(DATA / name, newline="") as fh:
        lines = [l for l in fh if not l.startswith("#")]
    rows = []
    for r in csv.DictReader(lines):
        out = {}
        for k, v in r.items():
            try:
                out[k] = float(v) if v != "" else math.nan
            except ValueError:
                out[k] = v
        rows.append(out)
    return rows


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inputs(*names: str) -> dict:
    return {n: sha256(DATA / n) for n in names}


# ---------------------------------------------------------------- statistics
def errors(pred, meas) -> dict:
    """Mean error (pred - meas), root-mean-square error and mean absolute error."""
    d = np.asarray(pred, float) - np.asarray(meas, float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return dict(n=0, mean=None, rms=None, mae=None, max_abs=None)
    return dict(n=int(d.size), mean=float(d.mean()), rms=float(np.sqrt((d**2).mean())),
                mae=float(np.abs(d).mean()), max_abs=float(np.abs(d).max()))


def digitizing_error(a, b) -> dict:
    """Difference between the two digitizing passes A and B."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return dict(n=0, rms=None, max_abs=None, mean=None)
    return dict(n=int(d.size), rms=float(np.sqrt((d**2).mean())), max_abs=float(np.abs(d).max()),
                mean=float(d.mean()))


def criterion(cid: str, text: str, value, threshold, passed: bool, **details) -> dict:
    return dict(id=cid, criterion=text, value=value, threshold=threshold, passed=bool(passed), **details)


# ---------------------------------------------------------------- output
def code_version(study_file: str) -> dict:
    """Hash of the library source and of the study files, and the library version."""
    h = hashlib.sha256()
    for p in sorted((ROOT / "gap_acoustics").rglob("*.py")):
        h.update(p.relative_to(ROOT).as_posix().encode())
        h.update(p.read_bytes())
    s = hashlib.sha256()
    for p in (Path(study_file), Path(__file__)):
        s.update(p.read_bytes())
    return dict(gap_acoustics=ga.__version__, library_sha256=h.hexdigest(), study_sha256=s.hexdigest(),
                numpy=np.__version__)


def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    return obj


def write_result(name: str, obj: dict) -> Path:
    """Write results/<name>.json atomically (temporary file, then rename)."""
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(_clean(obj), indent=1, sort_keys=False) + "\n")
    os.replace(tmp, path)
    return path


def summary(criteria: list[dict]) -> dict:
    return dict(n=len(criteria), passed=sum(c["passed"] for c in criteria),
                failed=[c["id"] for c in criteria if not c["passed"]])


def print_criteria(name: str, criteria: list[dict]) -> None:
    for c in criteria:
        flag = "PASS" if c["passed"] else "FAIL"
        print(f"[{flag}] {name} {c['id']}: {c['criterion']} | value={c['value']} threshold={c['threshold']}")


# ---------------------------------------------------------------- physics helpers
def ViscousOnlyAir(T_celsius: float = 20.0, p_atm: float = 101325.0) -> ga.Air:
    """Air without the thermal loss of the channel: ga.Air(thermal=False).

    Kept for old calls. It removes the thermal boundary layer and keeps the
    viscous one; the speed of sound does not change.
    """
    return ga.Air(T_celsius, p_atm, thermal=False)


def peak_frequency(fun, f_lo: float, f_hi: float, n: int = 400) -> float:
    """Frequency of the largest value of fun(f) in [f_lo, f_hi], refined by golden search."""
    from scipy import optimize
    f = np.linspace(f_lo, f_hi, n)
    v = np.asarray(fun(f), float)
    i = int(np.argmax(v))
    lo, hi = f[max(i - 1, 0)], f[min(i + 1, n - 1)]
    res = optimize.minimize_scalar(lambda x: -float(np.asarray(fun(np.array([x])), float)[0]),
                                   bounds=(lo, hi), method="bounded", options=dict(xatol=1e-3))
    return float(res.x)
