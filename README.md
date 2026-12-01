# gap-acoustics

This library calculates how much sound goes through a small opening in a wall or a door: a slit, a round hole, a row of holes, a stepped or tapered gap, or a gap with side grooves. The model has no fitted parameters. It includes the viscous and thermal boundary layers on the walls of the opening, which control the transmission when the opening is narrow.

## What it calculates

- The transmission cross-section `sigma` for one plane wave: the transmitted power divided by the incident intensity. For a slit it is in metres (per metre of slit length). For a hole it is in square metres.
- The diffuse-field transmission coefficient `tau_diffuse`: the transmitted power divided by the power that falls on the open area, for sound from all directions. Field incidence (for example up to 78 degrees from the normal) is an option.
- The leak area `leak_area`: `tau_diffuse` times the open area.
- The sound reduction index of a door with gaps, `door_R`, in third-octave bands, and the single-number ratings `rating_Rw` (ISO 717-1) and `rating_STC` (ASTM E413).

## Solver levels

Every level gives the same call, `sigma(gap, f, s, air, lossy, level=...)`, so a study can change the level with one argument.

| Level | Method | Module |
|---|---|---|
| `tl` | Transmission line with exact narrow-channel functions (analytic, fast) | `gap_acoustics/incidence.py` |
| `mm` | Mode matching | `gap_acoustics/modematch.py` |
| `slns` | Sequential linearized Navier-Stokes, finite elements | `gap_acoustics/fem/slns.py` |
| `flns` | Full linearized Navier-Stokes, finite elements | `gap_acoustics/fem/flns.py` |

A solver module registers its level when it is imported:

```python
from gap_acoustics import levels

@levels.register("mm")
def sigma_mm(gap, f, s=0.0, air=Air(), lossy=True, **options): ...
```

## Example

```python
import numpy as np
from gap_acoustics import Air, Branch, Door, SlitGap, MassLawLeaf, bands
from gap_acoustics import sigma, tau_diffuse, door_R, rating_Rw, rating_STC

air = Air(T_celsius=20.0)
gap = SlitGap.straight(2e-3, 40e-3)                 # 2 mm wide, 40 mm deep
print(sigma(gap, 4000.0, s=0.0, air=air))           # one plane wave at normal incidence, m
print(tau_diffuse(gap, [1000.0, 4000.0], air=air))  # diffuse field

comb = Branch(0.15e-3, 22e-3, count=16, pitch=0.3e-3)   # 16 grooves along the gap depth
gap_with_comb = SlitGap.straight(2e-3, 40e-3, branches=(comb,))

door = Door(area=1.89, gaps=((gap, 5.8),), leaf=MassLawLeaf(surface_mass=25.0))
fc = bands.nominal(100, 5000)
R = door_R(door, fc, air=air)
print(rating_Rw(R, fc), rating_STC(R, fc))
```

## Level-2 helpers

`gap_acoustics/modematch.py` (level 2, mode matching) also gives these functions. Import the module to use them, for example `from gap_acoustics import modematch`.

| Function | What it gives |
|---|---|
| `finite_slit_leak_area(width, depth, length, f, air=Air(), lossy=True, mount="mid", n_y=None)` | Diffuse-field leak area (m2) of a slit of finite `length` with rigid end walls. `width` is a number, or a function `w(y)` for a width that changes along the slit. Valid for `length` much larger than `width`. |
| `finite_slit_sigma(width, depth, length, f, s=0.0, air=Air(), lossy=True, mount="mid", n_y=None)` | `sigma` per metre of a slit of finite `length`, for one plane wave. |
| `infinite_slit_leak_area(width, depth, f, air=Air(), lossy=True, mount="mid", rtol=1e-7)` | Leak area per metre (m2/m) of an infinite slit in the same model. It is the limit of `finite_slit_leak_area / length`. |
| `row_impedance(radius, pitch, f, s=0.0, air=Air(), n_modes=8, method="auto")` | Radiation impedance (Pa s/m3) of one mouth of a hole in an infinite row. `pitch=None` gives one hole. |

For a row of holes, use the level-2 solver through the normal call:

```python
from gap_acoustics import HoleGap, levels
row = HoleGap(2e-3, 40e-3, pitch=20e-3)              # radius 2 mm, wall 40 mm, holes 20 mm apart
print(levels.sigma(row, 1000.0, 0.3, level="mm"))   # m2 per hole
```

## Stepped and L-shaped gaps

Each change of width adds a junction inertance. Level 1 uses the exact low-frequency value from level 2 (`modematch.junctions`). The value for each pair of widths is calculated once and kept in a cache. To compare with the older uniform-velocity estimate, which is 2.5% to 16% too high, give it explicitly:

```python
from gap_acoustics import Segment, SlitGap, network
g = SlitGap((Segment(2e-3, 40e-3), Segment(0.5e-3, 12e-3)))
g_bound = SlitGap(g.segments, junctions=network.junctions(g, "bound"))
```

## Gap at a rigid floor

Below the first resonance, a gap at a rigid floor (`mount="edge"`) transmits up to about 6 dB more than the same gap in the middle of a wall, in a diffuse field. The floor doubles the pressure on the gap, so the transmitted power increases by a factor of 4. The mouth of the gap at the floor acts as a mouth of double width, so its end correction is larger, and the gain is a little less than 6 dB: the factor is 4 (d_eff,mid / d_eff,edge)^2, with d_eff = depth + 2 x end correction. A narrow, deep gap comes closest to 6 dB. Levels 1 and 2 give the same gain.

The gain has two equal parts: the floor doubles the mean-square pressure that drives the gap, and it doubles the radiation resistance of the mouth on the other side. Reciprocity ties the two parts together. `leak_area` (angle integral) and `leak_area_channel` (radiation resistances only) give the same value.

A field measurement of the level difference Dp between two points is not R. In a receiving room with absorption area A, a gap adds L A_leak G / 4 to 10^(-Dp/10), with G = G_direct + 4 / A at the microphones, not L A_leak / S. `studies/diagnose_E7.py` shows the effect for doors with a bottom gap.

## Viscous-only air

`Air(thermal=False)` removes the thermal boundary layer and keeps the viscous one. Use it only to separate the two losses, because real air has both. Every solver level reads the switch through `Air.gamma`. The speed of sound does not change.

```python
from gap_acoustics import Air, HoleGap, sigma
tube = HoleGap(2.2e-3, 0.528)
print(sigma(tube, 946.0, 0.0, Air()), sigma(tube, 946.0, 0.0, Air(thermal=False)))
```

## Holes near a floor or a corner, and slit arrays

Level 1 (`tl`) also models two mounts that use the radiation helpers below:

```python
from gap_acoustics import Air, HoleGap, SlitGap, leak_area, sigma
hole = HoleGap(1.9e-3, 0.22, mount="corner")   # touches a floor and a side wall
print(leak_area(hole, 750.0, Air()))
array = SlitGap.straight(1e-3, 40e-3, pitch=20e-3)   # one of many parallel slits, 20 mm apart
print(sigma(array, 4000.0, s=0.0, air=Air()))        # m per slit and per metre of slit length
```

- `HoleGap(mount="edge" | "corner", offset=h)`: the hole is near one rigid plane (a floor) or two (a floor and a side wall), on both sides of the wall. `offset` is the distance from the hole centre to each plane; the default is the radius. Each plane adds an image mouth (`radiation.disc_impedance_near_planes`). `sigma` is the mean over the wave and its images, so it does not depend on the angle, and the angle integral equals the channel form. A damped hole in a corner transmits about 12 dB more than in the middle of a wall; a lossless resonance gains almost nothing.
- `SlitGap(pitch=p)`: the slit is one of an infinite array of parallel slits in a mid-wall (`radiation.slit_array_impedance`). `sigma(..., s, sx=...)` takes the fraction `s` of the incident wavevector along the slits and `sx` across them. Without loss, the peak passes all the power that falls on one period (`sigma = pitch`). `leak_area` and `tau_diffuse` are not implemented for an array: its diffuse field needs a two-dimensional angle integral.
- The other levels do not model these mounts. `levels.sigma` raises `NotImplementedError` for them.

## Radiation helpers

| Function | What it gives |
|---|---|
| `radiation.slit_array_impedance(width, pitch, f, s=0.0, kx=0.0, air=Air(), n_orders=4000)` | Radiation impedance of one mouth in an infinite array of parallel slits, `pitch` apart, per metre of slit length. |
| `radiation.disc_impedance_near_planes(radius, f, air=Air(), distances=())` | Radiation impedance of a round mouth near one rigid plane (an edge) or two (a corner), with image mouths. |

## Very narrow or very deep gaps

When a gap attenuates very strongly (|Im k_s| d of several hundred), the transfer matrix overflows. `network.gap_matrix_scaled` returns the matrix as exp(scale) times a finite matrix, and level 1 uses it, so the transmission becomes 0 instead of an error. `network.gap_matrix` keeps its old output.

## Conventions

- SI units. Time dependence exp(+i omega t).
- `s` is the fraction of the incident wavevector along the slit (0 to 1). For a single hole it is the sine of the angle from the normal.
- `SlitGap.width` is the width of the narrowest segment. It sets the open area per metre.
- `mount="edge"` puts the slit along a rigid floor (mirror rule). Its `sigma` is the mean over a wave and its image in the floor. See "Gap at a rigid floor".
- A `Branch` with `pitch` (or `septum`) is a comb of grooves spaced along the gap depth. Without them, all grooves act as one point shunt.

## Folders

- `gap_acoustics/`: the library.
- `studies/`: one script per result.
- `results/`: one JSON file per study. Each file records the code version, the inputs and the air properties.
- `data/`: digitized published curves, as CSV with one YAML file per source.
- `tests/`: unit tests.

## Set-up

Use Python 3.14 with the packages in `requirements.txt`. The project uses relative paths only, so you can move or copy the folder.

## Run the tests

From this folder:

```
python -m unittest discover -s tests             # the fast tests, under a minute
GAP_SLOW=1 python -m unittest discover -s tests  # also the slow finite element and shape tests
```

The slow tests solve level 4 and refined meshes live. Without `GAP_SLOW=1` they are skipped, and the finite element tests check the stored results in `results/benchmark_flns.json` instead.

## Run the studies

From this folder:

```
python -m studies --list          # names of the studies
python -m studies <name>          # one study
python -m studies --all           # all studies
```

The level-4 benchmark has two additions that run separately and keep every stored point. Each one can stop and start again, and it continues where it stopped:

```
python -m studies.benchmark_flns extras   # a lossless 2 mm and a 4 mm slit at their peaks
python -m studies.benchmark_flns refine   # the points that fail the energy check, on finer meshes
```

To add a study, add a file `studies/<name>.py` with a function `run()` (or `main()`). The function writes its result with `studies.write_result(name, data, inputs, air)`, which writes `results/<name>.json` atomically.
