"""One call for every solver level: sigma(gap, f, s, air, lossy, level).

A solver level registers a function under a name:

    from gap_acoustics import levels

    @levels.register("mm")
    def sigma_mm(gap, f, s=0.0, air=Air(), lossy=True, **options) -> float: ...

The function returns the transmission cross-section for one plane wave:
metres for a SlitGap (per metre of slit length), square metres for a HoleGap.
It takes scalar f and s. Pass vectorized=True to `register` if it also takes
numpy arrays; otherwise `sigma` loops over the array elements.

`sigma` imports the module of a known level the first time that level is
asked for, so a solver module registers itself on import and no file here
needs an edit. Use `add_provider` for a level that lives in another module.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .air import Air
from .shapes import HoleGap, SlitGap

__all__ = ["register", "add_provider", "solver", "sigma", "available"]


@dataclass(frozen=True)
class _Entry:
    fn: Callable
    vectorized: bool


_REGISTRY: dict[str, _Entry] = {}

# level name -> module that registers it on import
_PROVIDERS: dict[str, str] = {
    "tl": "gap_acoustics.incidence",
    "mm": "gap_acoustics.modematch",
    "slns": "gap_acoustics.fem.slns",
    "flns": "gap_acoustics.fem.flns",
}


def register(level: str, fn: Callable | None = None, *, vectorized: bool = False):
    """Register `fn` as the solver for `level`. Works as a decorator too."""

    def _do(f: Callable) -> Callable:
        _REGISTRY[level] = _Entry(f, vectorized)
        return f

    return _do if fn is None else _do(fn)


def add_provider(level: str, module: str) -> None:
    """Name the module that registers `level` when it is imported."""
    _PROVIDERS[level] = module


def solver(level: str) -> Callable:
    """The registered function for `level`. Imports its module if necessary."""
    if level not in _REGISTRY and level in _PROVIDERS:
        importlib.import_module(_PROVIDERS[level])
    try:
        return _REGISTRY[level].fn
    except KeyError:
        raise KeyError(f"no solver registered for level {level!r}; known: {available()}") from None


def available() -> list[str]:
    """Names of registered levels and of levels with a known module."""
    return sorted(set(_REGISTRY) | set(_PROVIDERS))


def _level1_only(gap) -> bool:
    """A hole at an edge or in a corner, and a slit array, exist at level 1 only."""
    if isinstance(gap, HoleGap):
        return gap.mount != "mid"
    return isinstance(gap, SlitGap) and gap.pitch is not None


def sigma(gap, f, s=0.0, air: Air = Air(), lossy: bool = True, level: str = "tl", **options):
    """Transmission cross-section of `gap` for one plane wave at level `level`.

    f: frequency in Hz. s: fraction of the incident wavevector along the slit
    (for a single hole: the sine of the angle from the normal). Scalars give a
    float, arrays give an array of the broadcast shape.
    """
    if level != "tl" and _level1_only(gap):
        raise NotImplementedError(f"level {level!r} does not model {gap!r}; use level 'tl'")
    fn = solver(level)
    entry = _REGISTRY[level]
    if entry.vectorized or (np.ndim(f) == 0 and np.ndim(s) == 0):
        out = fn(gap, f, s=s, air=air, lossy=lossy, **options)
        return float(out) if np.ndim(out) == 0 else out
    fb, sb = np.broadcast_arrays(np.asarray(f, float), np.asarray(s, float))
    out = np.empty(fb.shape)
    for idx in np.ndindex(fb.shape):
        out[idx] = fn(gap, float(fb[idx]), s=float(sb[idx]), air=air, lossy=lossy, **options)
    return out
