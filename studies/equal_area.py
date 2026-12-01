"""D5: shape at a fixed open area (claims C6a, C6b and C6c).

Six openings with the same open area, 9 cm2, through a wall 40 mm thick:
one round hole, a row of 10 holes, a row of 100 holes, and the slits
0.5 mm x 1.8 m, 1 mm x 0.9 m and 3 mm x 0.3 m.

C6a  Channel counting. In a diffuse field the leak area of an opening is
     A_leak = (lambda^2 / pi) x (sum of the transmission factors T_n of its
     radiation channels), 0 <= T_n <= 1. This is a known principle (reciprocity
     between radiation and diffuse loading; Shorter and Langley 2005, Cordioli
     et al. 2009). The study applies it and checks it against the direct angle
     integral: criterion 0.2 dB, for the slit, the hole, the finite slit and a
     finite row of holes.
C6b  A round hole has the critical radius a_c,n = [delta_eff d^2 / (2 n pi)]^(1/3).
     The study finds the radius at which the resonant peak falls to 1/4 of the
     lossless peak (wall loss = radiation loss) in the tube model and compares.
C6c  A row of holes at pitch p has min(1, 2 p / lambda) radiation channels per
     hole. At the resonance of the tubes every channel can transmit fully, so
     the peak leak area per hole is (lambda^2 / pi) min(1, 2 p / lambda).
     Test (fixed before the run): from p = 0.1 lambda to p = 2 lambda the peak
     leak area per hole changes by the factor 0.2 (-7.0 dB), within 1 dB.

Finite row of holes (this file): each hole is a tube (plane mode, level 1).
The mouths of all holes couple through the radiation impedance matrix of
baffled discs: the resistance is the exact Gram integral over the hemisphere,
the mutual reactance is the far-field term of two discs.

The band series of F7 are stored in real air and in ideal air (no boundary
layers), both at the preferred level. `shape_keys` reads the shape story from
them: the hole's peak band, the bands where it leaks most, the crossing with
the short slit, real over ideal air at 4 kHz, and the largest real-air
channel T of the row of 100 holes.

Writes results/equal_area.json (figures F7 and F8).
Level 3 (axisymmetric hole, normal incidence) runs unless STUDY_LEVEL3=0.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np
from scipy import optimize, special

from gap_acoustics import Air, HoleGap, SlitGap, bands, channel, leak_area, leak_area_channel, levels, network, radiation
from gap_acoustics import modematch as mm
from gap_acoustics.incidence import integrate_adaptive
from studies import write_result

NAME = "equal_area"
AIR = Air()
DEPTH = 0.04
OPEN_AREA = 9e-4
C6A_CRITERION_DB = 0.2
C6C_CRITERION_DB = 1.0
C6C_PITCHES = (0.1, 2.0)              # pitch / lambda at the two ends of the test
F7_FREQS = np.geomspace(100.0, 10000.0, 121)
F7_FREQS_L2_SPARSE = F7_FREQS[::3]    # level-2 holes and rows are the slowest series
BANDS = bands.nominal(100.0, 10000.0)
F8_PITCH_OVER_LAMBDA = np.geomspace(0.1, 2.0, 25)
F8_ROW_RADIUS = float(np.sqrt(OPEN_AREA / (100 * np.pi)))   # the hole of the 100-hole row
LEVEL3 = os.environ.get("STUDY_LEVEL3", "1") not in ("", "0")
GRAZING_STOP_DEG = 90.0 - 1e-4
# Series used for the band values and the findings: the hole at level 1 (level 2 agrees within 0.3 dB),
# the rows as finite rows (level 1, this file), the slits as finite slits (level 2). An infinite
# slit (level 1) overestimates a short slit at low frequency.
PREFERRED_LEVEL = {"hole": 1, "row": 1, "slit": 2}


# ---------------------------------------------------------------- shapes

@dataclass(frozen=True)
class HoleRow:
    """`count` equal round holes of `radius` in a straight line at `pitch`, through `depth`."""

    radius: float
    depth: float
    pitch: float
    count: int

    @property
    def y(self) -> np.ndarray:
        """Hole centres along the row, symmetric about 0."""
        return self.pitch * (np.arange(self.count) - 0.5 * (self.count - 1))

    @property
    def length(self) -> float:
        return self.pitch * self.count

    @property
    def area(self) -> float:
        return self.count * np.pi * self.radius**2


def shapes() -> list[dict]:
    """The six openings of 9 cm2. Rows and slits of equal length share their length."""
    out = [{"name": "hole_1", "kind": "hole", "radius": float(np.sqrt(OPEN_AREA / np.pi)), "count": 1}]
    for n, pitch in ((10, 0.09), (100, 0.018)):
        out.append({"name": f"holes_{n}", "kind": "row", "radius": float(np.sqrt(OPEN_AREA / (n * np.pi))),
                    "count": n, "pitch": pitch})
    for w, L in ((0.5e-3, 1.8), (1e-3, 0.9), (3e-3, 0.3)):
        out.append({"name": f"slit_{w * 1e3:g}mm_{L:g}m", "kind": "slit", "width": w, "length": L})
    for s in out:
        s["open_area_m2"] = (np.pi * s["radius"] ** 2 * s["count"]) if s["kind"] != "slit" else s["width"] * s["length"]
    return out


# ---------------------------------------------------------------- finite row of holes (level 1)

def _disc(x):
    """2 J1(x) / x, the far-field directivity of a uniform disc."""
    x = np.asarray(x, float)
    xs = np.where(np.abs(x) < 1e-8, 1.0, x)
    return np.where(np.abs(x) < 1e-8, 1.0 - x**2 / 8.0, 2.0 * special.j1(xs) / xs)


def row_impedance_matrix(row: HoleRow, f: float, air: Air = AIR):
    """(Z, R): mouth impedance matrix of the row (pressure per volume velocity, Pa s/m^3) and its real part.

    R_ij = (rho0 c k^2 / 2 pi) integral_0^(pi/2) D(k a sin t)^2 J0(k r_ij sin t) sin t dt,
    the Gram form of baffled discs (positive semi-definite; R_ii is the exact piston value).
    X_ii is the flanged-disc reactance of `radiation.disc_impedance`; X_ij is the
    far-field term omega rho0 cos(k r) D(k a)^2 / (2 pi r).
    """
    k = float(air.k(f))
    om = float(air.omega(f))
    a, n = row.radius, row.count
    r = row.pitch * np.arange(n)
    n_t = int(1.5 * k * r[-1]) + 48
    x, w = np.polynomial.legendre.leggauss(n_t)
    t = 0.25 * np.pi * (x + 1.0)
    w = 0.25 * np.pi * w
    st = np.sin(t)
    kern = _disc(k * a * st) ** 2 * st * w
    Rm = air.Z0 * k**2 / (2.0 * np.pi) * (special.j0(k * np.outer(r, st)) @ kern)
    Xm = np.empty(n)
    Xm[0] = float(np.imag(radiation.disc_impedance(a, f, air)))
    Xm[1:] = om * air.rho0 * np.cos(k * r[1:]) * _disc(k * a) ** 2 / (2.0 * np.pi * r[1:])
    idx = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    R = Rm[idx]
    return R + 1j * Xm[idx], R


def row_transfer(row: HoleRow, f: float, air: Air = AIR, lossy: bool = True):
    """(Y, R): volume velocities out of side 2 per blocked pressure on side 1 (matrix), and R."""
    Z, R = row_impedance_matrix(row, f, air)
    T = network.segment_matrix(row.radius, row.depth, f, 0.0, air, "tube", lossy)
    A, B, C, D = (complex(T[i, j]) for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)))
    eye = np.eye(row.count)
    M = A * Z + B * eye + Z @ (C * Z + D * eye)
    return np.linalg.inv(M), R


def _sqrt_psd(R):
    lam, V = np.linalg.eigh(R)
    return (V * np.sqrt(np.clip(lam, 0.0, None))) @ V.T


def row_channels(row: HoleRow, f: float, air: Air = AIR, lossy: bool = True) -> np.ndarray:
    """Transmission factors T_n (descending): squared singular values of t = 2 R^(1/2) Y R^(1/2)."""
    Y, R = row_transfer(row, f, air, lossy)
    S = _sqrt_psd(R)
    return np.linalg.svd(2.0 * S @ Y @ S, compute_uv=False) ** 2


def row_leak_area_channel(row: HoleRow, f: float, air: Air = AIR, lossy: bool = True) -> float:
    """Channel form: (lambda^2 / pi) sum T_n = (4 pi / k^2) tr(4 R Y^H R Y), m^2."""
    Y, R = row_transfer(row, f, air, lossy)
    k = float(air.k(f))
    return float(4.0 * np.pi / k**2 * np.real(np.trace(4.0 * R @ Y.conj().T @ R @ Y)))


def row_leak_area_angle(row: HoleRow, f: float, air: Air = AIR, lossy: bool = True, rtol: float = 1e-6) -> float:
    """Direct angle integral over the hemisphere: A_leak = (1 / pi) integral sigma dOmega, m^2.

    A plane wave with the in-plane component u = sin(t) sin(phi) along the row drives
    hole j with the blocked pressure 2 D(k a sin t) exp(-i k u y_j). With the disc
    factor taken out, sigma depends on u only, and the rest of the hemisphere gives the
    weight W(u) = integral_(-pi/2)^(pi/2) D(k a sqrt(u^2 + (1 - u^2) sin^2 psi))^2 dpsi
    (W = pi for point holes). Then A_leak = (2 / pi) integral_0^1 sigma_0(u) W(u) du.
    """
    Y, R = row_transfer(row, f, air, lossy)
    k = float(air.k(f))
    y = row.y
    xg, wg = np.polynomial.legendre.leggauss(32)
    psi = 0.5 * np.pi * xg
    wpsi = 0.5 * np.pi * wg

    def fun(u):
        u = np.asarray(u, float)
        P = 2.0 * np.exp(-1j * k * np.outer(y, u))
        Q = Y @ P
        sig = air.Z0 * np.real(np.sum(np.conj(Q) * (R @ Q), axis=0))
        rho = np.sqrt(u[:, None] ** 2 + (1.0 - u[:, None] ** 2) * np.sin(psi[None, :]) ** 2)
        W = (_disc(k * row.radius * rho) ** 2) @ wpsi
        return sig * W

    nb = int(k * row.length / np.pi) + 9
    return 2.0 / np.pi * integrate_adaptive(fun, np.linspace(0.0, 1.0, nb), rtol)


# ---------------------------------------------------------------- leak areas of the six shapes (F7)

def leak_series(shape: dict, freqs, level: int, lossy: bool = True) -> np.ndarray:
    """Leak area (m^2) of one of the six openings at `freqs`, at level 1 or 2; lossy False is ideal air."""
    freqs = np.asarray(freqs, float)
    kind = shape["kind"]
    if kind == "hole":
        gap = HoleGap(shape["radius"], DEPTH)
        return np.asarray(leak_area(gap, freqs, AIR, lossy, level="tl" if level == 1 else "mm"), float)
    if kind == "row":
        if level == 1:
            row = HoleRow(shape["radius"], DEPTH, shape["pitch"], shape["count"])
            return np.array([row_leak_area_channel(row, f, lossy=lossy) for f in freqs])
        gap = HoleGap(shape["radius"], DEPTH, shape["pitch"])
        # The level-2 row returns NaN at exact grazing incidence (s = 1); stop 1e-4 degrees short of it.
        return shape["count"] * np.asarray(leak_area(gap, freqs, AIR, lossy, max_angle=GRAZING_STOP_DEG, level="mm"),
                                           float)
    w, L = shape["width"], shape["length"]
    if level == 1:
        return L * np.asarray(leak_area(SlitGap.straight(w, DEPTH), freqs, AIR, lossy), float)
    return np.array([mm.finite_slit_leak_area(w, DEPTH, L, f, AIR, lossy=lossy) for f in freqs])


def figure_F7(shp):
    out = {"f_Hz": F7_FREQS, "f_Hz_level2_holes": F7_FREQS_L2_SPARSE, "series": {}}
    pts = bands.band_points(BANDS, 9)
    band = {"bands_Hz": BANDS, "points_per_band": 9, "series": {}}
    for s in shp:
        t0 = time.perf_counter()
        l1 = leak_series(s, F7_FREQS, 1)
        l2 = leak_series(s, F7_FREQS if s["kind"] == "slit" else F7_FREQS_L2_SPARSE, 2)
        b1 = leak_series(s, pts.ravel(), 1).reshape(pts.shape).mean(axis=1)
        pref = PREFERRED_LEVEL[s["kind"]]
        bp = b1 if pref == 1 else leak_series(s, pts.ravel(), 2).reshape(pts.shape).mean(axis=1)
        bi = leak_series(s, pts.ravel(), pref, lossy=False).reshape(pts.shape).mean(axis=1)
        out["series"][s["name"]] = {
            "level1_m2": l1, "level2_m2": l2, "preferred_level": pref,
            "level1_model": {"hole": "tube + flanged disc", "row": "finite row, tubes + disc matrix (this study)",
                             "slit": "infinite slit x length"}[s["kind"]],
            "level2_model": {"hole": "mode matching, one hole", "row": "mode matching, infinite row x count",
                             "slit": "mode matching, finite slit (channel form)"}[s["kind"]],
        }
        band["series"][s["name"]] = {"level1_m2": b1, "tau_d_level1": b1 / s["open_area_m2"],
                                     "preferred_m2": bp, "tau_d_preferred": bp / s["open_area_m2"],
                                     "ideal_m2": bi, "tau_d_ideal": bi / s["open_area_m2"],
                                     "real_over_ideal": bp / bi, "preferred_level": pref}
        print(f"  F7 {s['name']}: {time.perf_counter() - t0:.1f} s")
    out["bands"] = band
    return out


# ---------------------------------------------------------------- C6a

def _db(a, b):
    return float(10.0 * np.log10(a / b))


def check_C6a(shp):
    """Channel form against the direct angle integral, for four kinds of opening."""
    freqs = (500.0, 2000.0, 4000.0, 6300.0)
    cases = []
    slit = SlitGap.straight(1e-3, DEPTH)
    hole = HoleGap(shp[0]["radius"], DEPTH)
    small_hole = HoleGap(F8_ROW_RADIUS, DEPTH)
    for f in freqs:
        lam2 = float(AIR.wavelength(f)) ** 2 / np.pi
        a1, c1 = leak_area(slit, f, AIR, rtol=1e-7), leak_area_channel(slit, f, AIR, rtol=1e-7)
        cases.append({"opening": "slit 1 mm, infinite (per metre)", "level": 1, "f_Hz": f, "angle_m2": a1,
                      "channel_m2": c1, "diff_dB": _db(c1, a1)})
        for h, label in ((hole, "hole a = 16.9 mm"), (small_hole, "hole a = 1.69 mm")):
            a2, c2 = leak_area(h, f, AIR, rtol=1e-7), leak_area_channel(h, f, AIR)
            cases.append({"opening": label, "level": 1, "f_Hz": f, "angle_m2": a2, "channel_m2": c2,
                          "diff_dB": _db(c2, a2), "T": c2 / lam2})
        fs = SlitGap.straight(1e-3, DEPTH, length=0.9)
        a3 = leak_area(fs, f, AIR, level="mm", rtol=1e-6)
        c3 = mm.finite_slit_leak_area(1e-3, DEPTH, 0.9, f, AIR)
        cases.append({"opening": "slit 1 mm x 0.9 m", "level": 2, "f_Hz": f, "angle_m2": a3, "channel_m2": c3,
                      "diff_dB": _db(c3, a3), "channels_2L_over_lambda": 2 * 0.9 / float(AIR.wavelength(f))})
        for s in shp[1:3]:
            row = HoleRow(s["radius"], DEPTH, s["pitch"], s["count"])
            T = row_channels(row, f)
            a4, c4 = row_leak_area_angle(row, f), row_leak_area_channel(row, f)
            cases.append({"opening": f"row of {s['count']} holes", "level": 1, "f_Hz": f, "angle_m2": a4,
                          "channel_m2": c4, "diff_dB": _db(c4, a4), "sum_T_from_eigenvalues": float(T.sum()),
                          "sum_T_from_trace": c4 / lam2, "T_max": float(T.max()),
                          "channels_with_T_above_0.5": int(np.sum(T > 0.5)),
                          "channels_2L_over_lambda": 2 * row.length / float(AIR.wavelength(f))})
    worst = max(abs(c["diff_dB"]) for c in cases)
    return {
        "statement": "A_leak = (lambda^2/pi) x sum of T_n; a known principle (Shorter and Langley 2005, "
                     "Cordioli et al. 2009), applied here and checked against the direct angle integral",
        "criterion_dB": C6A_CRITERION_DB, "max_abs_diff_dB": worst, "pass": bool(worst <= C6A_CRITERION_DB),
        "cases": cases,
    }


def row_channel_spectrum(shp, f=4000.0):
    """T_n of the two rows and the lossless rows at one frequency: the count of open channels."""
    out = {"f_Hz": f, "lambda_m": float(AIR.wavelength(f)), "rows": {}}
    for s in shp[1:3]:
        row = HoleRow(s["radius"], DEPTH, s["pitch"], s["count"])
        out["rows"][s["name"]] = {
            "T_lossy": row_channels(row, f), "T_lossless": row_channels(row, f, lossy=False),
            "two_L_over_lambda": 2 * row.length / float(AIR.wavelength(f)), "count": s["count"],
        }
    return out


# ---------------------------------------------------------------- C6b

def _hole_sigma(a, f, lossy, level="tl"):
    return levels.sigma(HoleGap(a, DEPTH), f, 0.0, AIR, lossy, level)


def hole_peak(a, n, lossy, level="tl"):
    """(f_peak, sigma_peak) of the n-th resonance of a hole at normal incidence."""
    f0 = n * AIR.c0 / (2.0 * (DEPTH + 2.0 * radiation.FLANGED_TUBE_END * a))
    lo, hi = 0.8 * f0, min(1.2 * f0, (n + 0.5) * f0 / n)
    grid = np.linspace(lo, hi, 41)
    vals = [(_hole_sigma(a, f, lossy, level), f) for f in grid]
    i = int(np.argmax([v[0] for v in vals]))
    a_lo, a_hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    res = optimize.minimize_scalar(lambda f: -_hole_sigma(a, f, lossy, level), bounds=(a_lo, a_hi),
                                   method="bounded", options={"xatol": 1e-3})
    return float(res.x), float(-res.fun)


def a_crit_formula(n, f):
    """a_c,n = [delta_eff d^2 / (2 n pi)]^(1/3)."""
    return float((AIR.delta_eff(f) * DEPTH**2 / (2.0 * n * np.pi)) ** (1.0 / 3.0))


def check_C6b():
    radii = np.geomspace(0.6e-3, 12e-3, 31)
    rows = []
    for n in (1, 2, 3):
        ratio, fpk = [], []
        for a in radii:
            f_l, p_l = hole_peak(a, n, False)
            f_r, p_r = hole_peak(a, n, True)
            ratio.append(p_r / p_l)
            fpk.append(f_r)
        ratio = np.array(ratio)
        # radius where the peak ratio crosses 1/4 (critical coupling), by interpolation in log a
        j = int(np.nonzero(ratio > 0.25)[0][0])
        la = np.interp(np.log(0.25), np.log(ratio[j - 1:j + 1]), np.log(radii[j - 1:j + 1]))
        a_star = float(np.exp(la))
        f_star = float(np.exp(np.interp(la, np.log(radii), np.log(fpk))))
        a_form = a_crit_formula(n, f_star)
        law = (1.0 + (a_form / radii) ** 3) ** -2
        sel = radii >= a_form
        rows.append({
            "n": n, "radii_m": radii, "peak_ratio": ratio, "f_peak_Hz": np.array(fpk),
            "a_star_m": a_star, "f_at_a_star_Hz": f_star, "a_c_formula_m": a_form,
            "a_star_over_formula": a_star / a_form,
            "peak_law_max_abs_dB_for_a_ge_ac": float(np.max(np.abs(10 * np.log10(ratio[sel] / law[sel])))),
        })
    # level-2 spot check of the n = 1 ratio near the critical radius
    spot = []
    for a in (1.5e-3, rows[0]["a_star_m"], 4e-3):
        r1 = hole_peak(a, 1, True)[1] / hole_peak(a, 1, False)[1]
        r2 = hole_peak(a, 1, True, "mm")[1] / hole_peak(a, 1, False, "mm")[1]
        spot.append({"radius_m": a, "peak_ratio_level1": r1, "peak_ratio_level2": r2})
    return {
        "statement": "critical radius of a hole a_c,n = [delta_eff d^2 / (2 n pi)]^(1/3); the viscous part is "
                     "Ingerslev and Nielsen 1944 (as given by Gomperts 1965); delta_eff adds the thermal part",
        "definition": "a_star: radius at which the resonant peak of sigma at normal incidence is 1/4 of the "
                      "lossless peak (wall loss = radiation loss), level 1 tube model",
        "depth_m": DEPTH, "modes": rows, "level2_spot_check": spot,
        "note": "C6b is tested against data set E2 (study validate_E2); this study only checks the formula "
                "against the model.",
    }


# ---------------------------------------------------------------- C6c and F8

def _row_leak_per_hole(a, pitch, f, lossy):
    return leak_area(HoleGap(a, DEPTH, pitch), f, AIR, lossy)


def row_peak(a, pitch, lossy):
    """Peak over f of the leak area per hole of an infinite row, near the first tube resonance."""
    f0 = AIR.c0 / (2.0 * (DEPTH + 2.0 * radiation.FLANGED_TUBE_END * a))
    grid = np.linspace(0.75 * f0, 1.15 * f0, 81)
    vals = np.asarray(_row_leak_per_hole(a, pitch, grid, lossy), float)
    i = int(np.argmax(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    res = optimize.minimize_scalar(lambda f: -_row_leak_per_hole(a, pitch, f, lossy), bounds=(lo, hi),
                                   method="bounded", options={"xatol": 0.5})
    return float(res.x), float(-res.fun)


def figure_F8():
    a = F8_ROW_RADIUS
    f_iso, _ = hole_peak(a, 1, False)
    lam_ref = float(AIR.wavelength(f_iso))
    pitches = np.maximum(F8_PITCH_OVER_LAMBDA * lam_ref, 2.05 * a)
    series = {}
    for lossy in (False, True):
        key = "real_air" if lossy else "lossless"
        fpk, apk, x, ch = [], [], [], []
        for p in pitches:
            f, A = row_peak(a, p, lossy)
            lam = float(AIR.wavelength(f))
            fpk.append(f)
            apk.append(A)
            x.append(p / lam)
            ch.append(A / (lam**2 / np.pi))
        series[key] = {"f_peak_Hz": fpk, "leak_per_hole_m2": apk, "pitch_over_lambda": x,
                       "channels_per_hole": ch}
    iso = {}
    for lossy in (False, True):
        f, s = hole_peak(a, 1, lossy)
        lam = float(AIR.wavelength(f))
        A = float(leak_area(HoleGap(a, DEPTH), f, AIR, lossy))
        iso["real_air" if lossy else "lossless"] = {"f_peak_Hz": f, "leak_m2": A, "channels": A / (lam**2 / np.pi)}
    # below the resonance, at 1 kHz: the dense row radiates as a line and leaks more per hole
    f_low = 1000.0
    lam_low = float(AIR.wavelength(f_low))
    p_low = np.maximum(F8_PITCH_OVER_LAMBDA * lam_low, 2.05 * a)
    below = {"f_Hz": f_low, "pitch_over_lambda": p_low / lam_low,
             "leak_per_hole_m2": [float(_row_leak_per_hole(a, p, f_low, True)) for p in p_low],
             "isolated_hole_m2": float(leak_area(HoleGap(a, DEPTH), f_low, AIR))}
    # finite rows of 100 holes at three pitches: per-hole value against the infinite row
    finite = []
    for q in (0.2, 0.5, 1.5):
        p = q * lam_ref
        f, A_inf = row_peak(a, p, False)
        row = HoleRow(a, DEPTH, p, 100)
        finite.append({"pitch_over_lambda": p / float(AIR.wavelength(f)), "f_Hz": f, "infinite_row_per_hole_m2": A_inf,
                       "finite_row_100_per_hole_m2": row_leak_area_channel(row, f, lossy=False) / 100})
    prediction = np.minimum(1.0, 2.0 * np.asarray(series["lossless"]["pitch_over_lambda"]))
    return {"radius_m": a, "depth_m": DEPTH, "lambda_ref_m": lam_ref, "pitch_m": pitches,
            "series": series, "isolated_hole": iso, "prediction_channels_per_hole": prediction,
            "prediction": "peak leak area per hole = (lambda^2/pi) min(1, 2 p / lambda) (lossless)",
            "below_resonance": below, "finite_row_check": finite}


def check_C6c(f8):
    s = f8["series"]["lossless"]
    x = np.asarray(s["pitch_over_lambda"])
    c = np.asarray(s["channels_per_hole"])
    lo = float(np.exp(np.interp(np.log(C6C_PITCHES[0]), np.log(x), np.log(c))))
    hi = float(np.exp(np.interp(np.log(C6C_PITCHES[1]), np.log(x), np.log(c))))
    pred = min(1.0, 2 * C6C_PITCHES[0]) / min(1.0, 2 * C6C_PITCHES[1])
    model_db = 10 * np.log10(lo / hi)
    pred_db = 10 * np.log10(pred)
    dev = 10 * np.log10(c / np.minimum(1.0, 2 * x))
    return {
        "statement": "the row radiates as separate holes for p > lambda/2 and as one slit for p < lambda/2; "
                     "the peak leak area per hole is (lambda^2/pi) min(1, 2p/lambda)",
        "pitch_over_lambda_ends": C6C_PITCHES, "channels_per_hole_at_ends": [lo, hi],
        "model_change_dB": float(model_db), "predicted_change_dB": float(pred_db),
        "criterion_dB": C6C_CRITERION_DB, "pass": bool(abs(model_db - pred_db) <= C6C_CRITERION_DB),
        "max_abs_dev_from_min_rule_dB": float(np.max(np.abs(dev))),
        "dev_from_min_rule_dB": dev,
    }


# ---------------------------------------------------------------- level 3 (optional)

def level3_hole(shp):
    """Normal-incidence sigma of the single hole at levels 1, 2 and 3 (axisymmetric), a few frequencies."""
    if not LEVEL3:
        return {"run": False, "reason": "STUDY_LEVEL3=0"}
    try:
        levels.solver("slns")
    except Exception as exc:  # level 3 is not importable yet
        return {"run": False, "reason": f"level 3 not available: {exc!r}"}
    hole = HoleGap(shp[0]["radius"], DEPTH)
    rows = []
    for f in (1000.0, 2000.0, 3000.0, 3600.0, 4000.0):
        rows.append({"f_Hz": f, "sigma_l1": levels.sigma(hole, f, 0.0, AIR, True, "tl"),
                     "sigma_l2": levels.sigma(hole, f, 0.0, AIR, True, "mm"),
                     "sigma_l3": levels.sigma(hole, f, 0.0, AIR, True, "slns")})
    return {"run": True, "rows": rows}


def _hole_leak(a, f, lossy=True):
    return float(leak_area(HoleGap(a, DEPTH), f, AIR, lossy))


def shape_keys(shp, f7, chans):
    """The shape story at the preferred level, from the stored band and fine series."""
    b = f7["bands"]
    fb = np.asarray(b["bands_Hz"], float)
    ser = b["series"]
    names = [s["name"] for s in shp]
    hole = names[0]
    slits = [s["name"] for s in shp if s["kind"] == "slit"]
    long_slit = max((s for s in shp if s["kind"] == "slit"), key=lambda s: s["length"])["name"]
    short_slit = min((s for s in shp if s["kind"] == "slit"), key=lambda s: s["length"])["name"]
    P = {k: np.asarray(ser[k]["preferred_m2"], float) for k in names}
    I = {k: np.asarray(ser[k]["ideal_m2"], float) for k in names}
    i = {f: int(np.argmin(np.abs(fb - f))) for f in (500.0, 1000.0, 4000.0)}
    top = [max(names, key=lambda k: P[k][j]) for j in range(fb.size)]
    # the run of bands where the hole leaks most that contains the 1 kHz band
    j0 = i[1000.0]
    lo = hi = j0
    if top[j0] == hole:
        while lo > 0 and top[lo - 1] == hole:
            lo -= 1
        while hi < fb.size - 1 and top[hi + 1] == hole:
            hi += 1
    # crossing of the hole and the short slit on the fine series (preferred level of each)
    fs = np.asarray(f7["f_Hz"], float)
    fh = np.asarray(f7["series"][hole]["level1_m2"], float)
    fsl = np.asarray(f7["series"][short_slit][f"level{PREFERRED_LEVEL['slit']}_m2"], float)
    d = np.log(fh / fsl)
    k = next((m for m in range(1, fs.size) if d[m - 1] < 0 <= d[m]), None)
    cross = None if k is None else float(np.exp(np.interp(0.0, d[k - 1:k + 1], np.log(fs[k - 1:k + 1]))))
    # the hole's own peak (diffuse leak area, level 1, real air)
    a = shp[0]["radius"]
    grid = np.geomspace(1500.0, 4000.0, 61)
    vals = [_hole_leak(a, f) for f in grid]
    m = int(np.argmax(vals))
    res = optimize.minimize_scalar(lambda f: -_hole_leak(a, f), bounds=(grid[max(m - 1, 0)], grid[min(m + 1, 60)]),
                                   method="bounded", options={"xatol": 0.5})
    f_pk = float(res.x)
    d_eff = float(AIR.c0 / (2.0 * f_pk))
    lam500 = float(AIR.wavelength(500.0))
    row100 = chans["rows"]["holes_100"]
    return {
        "level": "preferred (slits level 2, hole and rows level 1); band values are third-octave band means",
        "hole_peak_band_hz": float(fb[int(np.argmax(P[hole]))]), "hole_peak_band_m2": float(P[hole].max()),
        "hole_peak_hz": f_pk, "hole_peak_m2": -float(res.fun),
        "hole_d_eff_m": d_eff, "hole_end_correction_total_over_radius": (d_eff - DEPTH) / a,
        "d_eff_definition": "c0 / (2 f_peak) of the diffuse leak area, level 1",
        "largest_by_band": dict(zip(fb.tolist(), top)),
        "hole_leaks_most_from_hz": float(fb[lo]) if top[j0] == hole else None,
        "hole_leaks_most_to_hz": float(fb[hi]) if top[j0] == hole else None,
        "lowest_band_hz": float(fb[0]), "largest_in_lowest_band": top[0],
        "hole_over_short_slit_crossing_hz": cross, "short_slit": short_slit, "long_slit": long_slit,
        "ratio_1k_hole_over_long_slit": float(P[hole][i[1000.0]] / P[long_slit][i[1000.0]]),
        "long_slit_1k_real_m2": float(P[long_slit][i[1000.0]]), "long_slit_1k_ideal_m2": float(I[long_slit][i[1000.0]]),
        "long_slit_length_over_lambda_500": float(shp[names.index(long_slit)]["length"] / lam500),
        "ratio_500_short_over_long_slit": float(P[short_slit][i[500.0]] / P[long_slit][i[500.0]]),
        "at_4k": {k: {"real_m2": float(P[k][i[4000.0]]), "ideal_m2": float(I[k][i[4000.0]]),
                      "real_over_ideal": float(P[k][i[4000.0]] / I[k][i[4000.0]])} for k in names},
        "slits_real_over_ideal_4k": {k: float(P[k][i[4000.0]] / I[k][i[4000.0]]) for k in slits},
        "row100_T_max_real": float(np.max(row100["T_lossy"])), "row100_T_sum_real": float(np.sum(row100["T_lossy"])),
        "row100_T_max_ideal": float(np.max(row100["T_lossless"])),
        "row100_channels_above_half_ideal": int(np.sum(np.asarray(row100["T_lossless"]) > 0.5)),
        "row100_channels_above_half_real": int(np.sum(np.asarray(row100["T_lossy"]) > 0.5)),
        "row_channels_f_hz": chans["f_Hz"],
        "holes_10_peak_band_hz": float(fb[int(np.argmax(P["holes_10"]))]), "holes_10_peak_band_m2": float(P["holes_10"].max()),
    }


# ---------------------------------------------------------------- findings

def findings(shp, f7, c6a, c6b, c6c, f8):
    b = f7["bands"]
    bands_hz = np.asarray(b["bands_Hz"])
    out = []
    for fb in (1000.0, 4000.0):
        i = int(np.argmin(np.abs(bands_hz - fb)))
        vals = {k: v["preferred_m2"][i] for k, v in b["series"].items()}
        hi_k = max(vals, key=vals.get)
        lo_k = min(vals, key=vals.get)
        out.append(f"At {fb:g} Hz (third-octave band, 9 cm2 open area, real air) the largest leak area is {hi_k} "
                   f"({vals[hi_k] * 1e4:.2f} cm2) and the smallest is {lo_k} ({vals[lo_k] * 1e4:.2f} cm2): "
                   f"a factor {vals[hi_k] / vals[lo_k]:.1f}.")
    out.append(f"Channel counting matches the direct angle integral within {c6a['max_abs_diff_dB']:.3f} dB "
               f"(criterion {c6a['criterion_dB']} dB) for slits, holes and rows.")
    r1 = c6b["modes"][0]
    out.append(f"The critical radius of a 40 mm deep hole is {r1['a_star_m'] * 1e3:.2f} mm in the tube model; "
               f"the formula gives {r1['a_c_formula_m'] * 1e3:.2f} mm (ratio {r1['a_star_over_formula']:.3f}).")
    out.append(f"From pitch 0.1 lambda to 2 lambda the peak leak area per hole changes by "
               f"{c6c['model_change_dB']:.2f} dB; channel counting predicts {c6c['predicted_change_dB']:.2f} dB "
               f"({'pass' if c6c['pass'] else 'FAIL'}, criterion {c6c['criterion_dB']} dB).")
    return out


def run():
    t0 = time.perf_counter()
    shp = shapes()
    f7 = figure_F7(shp)
    print(f"  F7 done ({time.perf_counter() - t0:.0f} s)")
    c6a = check_C6a(shp)
    chans = row_channel_spectrum(shp)
    print(f"  C6a done ({time.perf_counter() - t0:.0f} s)")
    c6b = check_C6b()
    print(f"  C6b done ({time.perf_counter() - t0:.0f} s)")
    f8 = figure_F8()
    c6c = check_C6c(f8)
    print(f"  F8, C6c done ({time.perf_counter() - t0:.0f} s)")
    l3 = level3_hole(shp)
    data = {
        "shapes": shp, "F7": f7, "F8": f8, "C6a": c6a, "row_channels": chans, "C6b": c6b, "C6c": c6c,
        "level3_hole": l3, "shape_keys": shape_keys(shp, f7, chans), "findings": findings(shp, f7, c6a, c6b, c6c, f8),
        "falsification": {"C6a": c6a["pass"], "C6c": c6c["pass"]},
    }
    sk = data["shape_keys"]
    data["findings"].append(
        f"The hole peaks in the {sk['hole_peak_band_hz']:g} Hz band ({sk['hole_peak_band_m2'] * 1e4:.1f} cm2; d_eff "
        f"{sk['hole_d_eff_m'] * 1e3:.1f} mm) and leaks most from {sk['hole_leaks_most_from_hz']} to "
        f"{sk['hole_leaks_most_to_hz']} Hz; below {sk['hole_over_short_slit_crossing_hz']:.0f} Hz the {sk['short_slit']} "
        f"leaks more. Real over ideal air at 4 kHz: " + ", ".join(
            f"{k} {v:.2f}" for k, v in sk["slits_real_over_ideal_4k"].items())
        + f"; row of 100 holes {sk['at_4k']['holes_100']['real_over_ideal']:.2f}, largest real-air T "
        f"{sk['row100_T_max_real']:.3f}.")
    inputs = {"open_area_m2": OPEN_AREA, "depth_m": DEPTH, "f7_freqs_Hz": F7_FREQS,
              "f8_pitch_over_lambda": F8_PITCH_OVER_LAMBDA, "f8_radius_m": F8_ROW_RADIUS,
              "c6a_criterion_dB": C6A_CRITERION_DB, "c6c_criterion_dB": C6C_CRITERION_DB, "level3": LEVEL3}
    path = write_result(NAME, data, inputs, AIR)
    for line in data["findings"]:
        print("  " + line)
    print(f"  wrote {path} ({time.perf_counter() - t0:.0f} s)")
    return data


if __name__ == "__main__":
    run()
