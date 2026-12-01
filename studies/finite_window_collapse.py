"""Finite circular windows, piston arrays and finite arrays of slits.

Run from the project root with python -m studies.finite_window_collapse.
The boundary integral uses one constant normal velocity per mouth.
All leads and passages in the array calculation contain ideal air.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy import interpolate, optimize, special
from scipy.spatial.distance import cdist
from functools import lru_cache

from gap_acoustics import Air
from gap_acoustics.fem import axi
from gap_acoustics.mm.quad import gauss01
from gap_acoustics.mm.strip import piston_strip_closed_form
from studies import RESULTS, code_version, to_jsonable, write_result

AIR = Air()
NAME = "finite_window_collapse"
RADIUS = .015
DEPTH = .025
VOLUME = .00013
HEIGHT = VOLUME/(np.pi*RADIUS**2)
PITCH = .10
TUNING = 1700.
Q_HR = 10.
DB = 20./np.log(10.)
PREF = DB*np.pi**2/2
FIRST_MAX = optimize.minimize_scalar(lambda x: -special.struve(1, 2*x),
                                     bounds=(1., 2.5), method="bounded").x


def disc_z(ka):
    """Unscaled uniform piston impedance divided by its plane-wave impedance."""
    x = 2*np.asarray(ka)
    safe = np.where(x < .001, 1., x)
    return (np.where(x < .001, x*x/8, 1-2*special.j1(safe)/safe)
            + 1j*np.where(x < .001, 4*x/(3*np.pi), 2*special.struve(1, safe)/safe))


def shunt(f, h, tuning, quality):
    """Helmholtz admittance times the characteristic impedance of the passage."""
    return 1j*AIR.k(f)*h/(1-(f/tuning)**2+1j*f/(quality*tuning))


def piston_il(f, a, h, tuning, quality, depth):
    z = disc_z(AIR.k(f)*a)
    t = np.tan(AIR.k(f)*depth/2)
    z_half = (z+1j*t)/(1+1j*t*z)
    return DB*np.log(abs(1+shunt(f, h, tuning, quality)*z_half/2))


def payback(a, h, tuning, quality=Q_HR, depth=DEPTH):
    """Explicit estimate from inertance, the first radiation lobe and local curvature."""
    mass_time2 = h*(8*a/(3*np.pi)+depth/2)/(2*AIR.c0**2)
    omega = 1/np.sqrt((2*np.pi*tuning)**-2+mass_time2+(a/(FIRST_MAX*AIR.c0))**2)
    f0 = omega/(2*np.pi)
    def step(f):
        # Quadratic interpolation of squared inverse transmission keeps a sharp
        # pressure maximum smooth. The three frequencies are fixed by f.
        b = .01
        g = np.exp(2*piston_il(f*np.array([1-b, 1, 1+b]), a, h, tuning, quality, depth)/DB)
        curvature = g[2]-2*g[1]+g[0]
        if curvature <= 0:
            return f
        return f*(1+np.clip(b*(g[0]-g[2])/(2*curvature), -.1, .1))
    estimate = step(step(f0))
    return estimate, piston_il(estimate, a, h, tuning, quality, depth)


def check_payback():
    rows = []
    grid = np.geomspace(1., 2e5, 2201)
    for a in np.geomspace(.015, 5., 17):
        # Cache the load on the reference search grid for all tuning values.
        z = disc_z(AIR.k(grid)*a)
        t = np.tan(AIR.k(grid)*DEPTH/2)
        load = (z+1j*t)/(2*(1+1j*t*z))
        for fr in np.geomspace(500., 4000., 9):
            values = abs(1+shunt(grid, HEIGHT, fr, Q_HR)*load)
            i = np.argmin(values)
            opt = optimize.minimize_scalar(piston_il, bounds=(grid[i-1], grid[i+1]),
                                           args=(a, HEIGHT, fr, Q_HR, DEPTH), method="bounded")
            f, il = payback(a, HEIGHT, fr)
            rows.append([a, fr, opt.x, f, opt.fun, il])
    rows = np.asarray(rows)
    return {"first_radiation_lobe_ka": FIRST_MAX, "passage_depth_m": DEPTH, "effective_cavity_depth_m": HEIGHT,
            "columns": ["radius_m", "tuning_hz", "numerical_hz", "estimated_hz",
                        "numerical_min_db", "estimated_min_db"], "rows": rows,
            "max_relative_frequency_error": max(abs(rows[:, 3]/rows[:, 2]-1)),
            "max_absolute_depth_error_db": max(abs(rows[:, 5]-rows[:, 4])),
            "search_band_hz": [grid[0], grid[-1]], "quality_factor": Q_HR}


def mutual_disc(ka, separation, radial_nodes=2048):
    """Double Rayleigh integral for two equal unit discs, normalized by rho*c/S.

    Use polar coordinates about the receiver for the convolution of the disc
    with itself. Integrate the overlap area on each circle of travel distance.
    Transform the piecewise linear delay density by its Fourier transform.
    """
    if separation <= 2:
        raise ValueError("Use disjoint discs with a positive edge clearance.")
    t = np.linspace(-2., 2., radial_nodes+1)
    r = separation+t
    theta_max = 2*np.arcsin(np.sqrt((4-t*t)/(4*r*separation)))
    u, w = gauss01(48)
    theta = theta_max[:, None]*u
    v = np.sqrt(t[:, None]**2+4*r[:, None]*separation*np.sin(theta/2)**2)
    v = np.minimum(v, 2.)
    overlap = 2*np.arccos(v/2)-v*np.sqrt(1-(v/2)**2)
    density = 2*theta_max*(overlap @ w)/np.pi**2
    dt = t[1]-t[0]
    nfft = 32*radial_nodes
    k = 2*np.pi*np.fft.rfftfreq(nfft, dt)
    if np.max(ka) >= k[-1]:
        raise ValueError("Increase the radial quadrature resolution.")
    ft = np.fft.rfft(density, n=nfft)*dt*np.exp(2j*k)*np.sinc(k*dt/(2*np.pi))**2
    amplitude = interpolate.CubicSpline(k, ft)(ka)
    return .5j*ka*amplitude*np.exp(-1j*ka*separation)


def slit_z(kw, separation):
    """Hankel kernel averaged over two strips. Separation is in strip widths."""
    if separation == 0:
        small = kw < .001
        kr = np.maximum(kw, .001)
        z = piston_strip_closed_form(kr)
        z[small] = 1+2j/np.pi*(np.log(2/kw[small])+1.5-np.euler_gamma)
        return .5*kw*z
    u, w = gauss01(32)
    z = np.zeros_like(kw, dtype=complex)
    for v, weight in zip(u, w):
        z += weight*(1-v)*(special.hankel2(0, kw*(separation+v))
                           + special.hankel2(0, kw*(separation-v)))
    return .5*kw*z


@lru_cache(maxsize=32)
def slit_grid_kernel(key):
    return slit_z(AIR.k(grid())*.002, key*5.)


def grid():
    # Preserve audio edges and resolve longitudinal resonances in the tail.
    return np.unique(np.r_[np.geomspace(.001, 20000., 15001), 20., 20000.,
                           np.linspace(20000., 1000000., 49001)])


def metrics(f, il):
    def area(mask, step=1):
        x, y = f[mask][::step], il[mask][::step]
        return np.trapezoid(y[::-1], AIR.c0/x[::-1])
    audio = (f >= 20) & (f <= 20000)
    all_f = np.ones(f.size, bool)
    i = np.argmin(il)
    return {"integral_db_m": area(all_f), "audio_db_m": area(audio),
            "grid_change_db_m": area(all_f)-area(all_f, 2),
            "above_500khz_db_m": area(f >= 5e5),
            "gain_db_m": np.trapezoid(np.maximum(0., il)[::-1], AIR.c0/f[::-1]),
            "min_il_db": il[i], "f_pay_hz": f[i]}


def cluster(rings):
    return np.array([(m+n/2, np.sqrt(3)*n/2) for m in range(-rings, rings+1)
                     for n in range(-rings, rings+1) if abs(m+n) <= rings])


def array(f, family, n):
    """Solve the two-port network on symmetry orbits. Use the full power form."""
    if family == "discs":
        xy = cluster(n)
        size, pitch, depth, height, tuning, q = RADIUS, PITCH, DEPTH, HEIGHT, TUNING, Q_HR
        distance = np.rint(cdist(xy, xy)**2).astype(int)
        zfun = lambda key: (disc_z(AIR.k(f)*size) if key == 0 else
                            mutual_disc(AIR.k(f)*size, np.sqrt(key)*pitch/size))
        periodic_area = np.sqrt(3)*pitch**2/2
        periodic_budget = PREF*VOLUME/periodic_area
    else:
        size, pitch, depth, height, tuning, q = .002, .01, .04, .022, AIR.c0/(4*.022), 15.
        distance = abs(np.arange(n)[:, None]-np.arange(n))
        zfun = slit_grid_kernel if np.array_equal(f, grid()) else lambda key: slit_z(AIR.k(f)*size, key*pitch/size)
        periodic_budget = PREF*.002*.022/.01
    _, reps, group, mult = np.unique(np.sort(distance, axis=1), axis=0, return_index=True,
                                     return_inverse=True, return_counts=True)
    keys = np.unique(distance)
    z_values = np.stack([zfun(key) for key in keys], axis=1)
    # Each column adds the sources in one orbit. Validate the partition.
    counts = np.stack([np.stack([(distance[:, group == j] == key).sum(axis=1)
                                 for j in range(len(reps))], axis=1) for key in keys])
    if not np.array_equal(counts, counts[:, reps][:, group]):
        raise ValueError("The distance partition does not preserve the radiation operator.")
    ng = len(reps)
    iq, ip, ratios = [], [], []
    min_power = np.inf
    for start in range(0, len(f), 256):
        ids = slice(start, start+256)
        ff = f[ids]
        z = (z_values[ids] @ counts[:, reps].reshape(len(keys), -1)).reshape(-1, ng, ng)
        eye = np.eye(ng)
        b = (1j*np.sin(AIR.k(ff)*depth/2))[:, None, None]
        a = np.cos(AIR.k(ff)*depth/2)[:, None, None]
        if family == "slits":
            s = 2j*np.pi*ff
            drag = 2*np.pi*tuning/q
            h = (np.sqrt(s/(s+drag))*np.tanh(height/AIR.c0*np.sqrt(s*(s+drag))))[:, None, None]
        else:
            h = shunt(ff, height, tuning, q)[:, None, None]
        u, v = a*z+b*eye, b*z+a*eye
        mr = 2*u @ v
        mt = mr+h*(u @ u)
        ones = np.ones((len(ff), ng, 1))
        qr = np.linalg.solve(mr, ones)
        qt = np.linalg.solve(mt, ones)
        ratio = (mult @ qt)/(mult @ qr)
        def power(flow):
            return np.real(np.sum(mult[None, :, None]*flow.conj()*(z @ flow), axis=1))
        pr, pt = power(qr), power(qt)
        min_power = min(min_power, pt.min(), pr.min())
        if min_power <= 0.:
            raise ArithmeticError("Nonpositive radiation power.")
        ratios.extend(ratio.ravel())
        iq.extend(-DB*np.log(abs(ratio.ravel())))
        ip.extend(-.5*DB*np.log((pt/pr).ravel()))
    qstats, pstats = metrics(f, np.asarray(iq)), metrics(f, np.asarray(ip))
    phases = np.angle(np.asarray(ratios)[1:]/np.asarray(ratios)[:-1])
    return {"n": len(distance), "orbits": len(mult), "on_axis": qstats, "power": pstats,
            "periodic_dc_budget_db_m": periodic_budget,
            "audio_reduction_vs_periodic_full_pct": 100*(1-qstats["audio_db_m"]/periodic_budget),
            "positive_frequency_phase_turns": phases.sum()/(2*np.pi),
            "max_phase_step_rad": max(abs(phases)), "minimum_sampled_power_scaled": min_power}


def periodic_audio(f):
    """Uniform-disc triangular lattice at normal incidence, including diffraction orders."""
    f = f[(f >= 20.) & (f <= 20000.)]
    area = np.sqrt(3)*PITCH**2/2
    k0 = 4*np.pi/(np.sqrt(3)*PITCH)
    def calc(limit):
        ids = np.arange(-2*limit, 2*limit+1)
        shell = ids[:, None]**2 + ids[None, :]**2 - ids[:, None]*ids[None, :]
        shell, mult = np.unique(shell[shell <= limit**2], return_counts=True)
        beta = k0*np.sqrt(shell)
        x = RADIUS*beta
        shape = np.ones_like(x)
        shape[1:] = (2*special.j1(x[1:])/x[1:])**2
        weight = np.pi*RADIUS**2/area*mult*shape
        il = []
        for start in range(0, len(f), 64):
            ff = f[start:start+64]
            k = AIR.k(ff)
            kz = np.sqrt((k[:, None]**2-beta**2).astype(complex)).conj()
            z = k*((1/kz) @ weight)
            t = np.tan(k*DEPTH/2)
            load = (z+1j*t)/(2*(1+1j*z*t))
            il.extend(DB*np.log(abs(1+shunt(ff, HEIGHT, TUNING, Q_HR)*load)))
        return np.trapezoid(il[::-1], AIR.c0/f[::-1])
    v = calc(100)
    return {"audio_db_m": v, "order_cutoff_change_db_m": v-calc(60),
            "full_axis_from_dc_db_m": PREF*VOLUME/area, "grating_onset_hz": AIR.c0*k0/(2*np.pi)}


def make_window(n):
    cells = tuple(axi.Cell(0. if j == 0 else .055*j-.005, .015+.055*j,
                           .002, .002, .020, .016) for j in range(n))
    return axi.Window(DEPTH, cells)


def validation():
    from gap_acoustics import HoleGap
    from gap_acoustics.modematch import sigma_mm
    from gap_acoustics.radiation import disc_impedance
    w = make_window(1)
    piston = []
    for f in (600., 2500.):
        z = axi.piston(RADIUS, f)
        target = disc_z(AIR.k(f)*RADIUS)*AIR.Z0/(np.pi*RADIUS**2)
        piston.append({"f_hz": f, "resistance_relative_error": z.real/target.real-1,
                       "reactance_relative_error": z.imag/target.imag-1,
                       "library_scaled_reactance_ratio": disc_impedance(RADIUS, f).imag/target.imag})
    sol, y = axi.solve(w, 900., loaded=False)
    ref = sigma_mm(HoleGap(RADIUS, DEPTH), 900., lossy=False, n_modes=12)
    tube, yt = axi.solve(w, 1200., setting="duct", loaded=False)
    ref_tube = np.pi*RADIUS**2*np.exp(-1j*AIR.k(1200.)*DEPTH)/(2*AIR.Z0)
    err = max(abs(z[key]) for z in piston for key in ("resistance_relative_error", "reactance_relative_error"))
    err = max(err, abs(sol.sigma/ref-1), abs(yt/ref_tube-1))
    if err >= .01:
        raise ArithmeticError("Exterior validation exceeded one percent.")
    return {"piston": piston, "hole_power_relative_error": sol.sigma/ref-1,
            "tube_complex_flux_relative_error": abs(yt/ref_tube-1), "max_relative_error": err}


def s6():
    from gap_acoustics.mm import holes
    from scipy.integrate import quad
    cases = []
    depths = [.025, .05]
    for d in depths:
        w = axi.Window(d, make_window(1).cells)
        kvals = [axi.conductivity(w, box_radii=b, refine=r) for b, r in ((12, .7), (24, .7), (24, 1.2))]
        sample = []
        for f in (3., 10., 30.):
            k = AIR.k(f)
            ext = holes.single_disc(k*RADIUS, 20)
            _, u, _ = holes.solve(RADIUS, d, k, AIR.omega(f)*AIR.rho0, k*RADIUS,
                                   1., 0., ext, 20)
            # The downstream coefficient uses positive transmitted velocity.
            y = u[0]*np.pi*RADIUS**2/2
            kval = 1j*AIR.omega(f)*AIR.rho0*y
            sample.append({"f_hz": f, "dynamic_K_m": [kval.real, kval.imag],
                           "phase_slope_s": np.angle(kval)/AIR.omega(f)})
        cases.append({"depth_m": d, "laplace_K_m": kvals, "modal": sample})
    f = np.unique(np.r_[grid(), np.linspace(1e6, 5e6, 80001)])
    z = disc_z(AIR.k(f)*RADIUS)
    def inverse(d):
        kd = AIR.k(f)*d
        return 2*z*np.cos(kd)+1j*(1+z**2)*np.sin(kd)
    kr, kt = [np.pi*RADIUS**2/(d+16*RADIUS/(3*np.pi)) for d in depths]
    il = DB*np.log(abs(inverse(depths[1])/inverse(depths[0]))*kt/kr)
    pred = DB*(np.pi*(kr-kt)-np.pi**2*(depths[1]-depths[0]))
    def log_g(x):
        if x < .05:
            return -1/24 if x == 0 else np.log1p(-x*x/24+x**4/1152)/x**2
        return np.log(8*(1-2*special.j1(x)/x)/x**2)/x**2
    # The O(x^-7/2) oscillation beyond 1000 contributes less than 1e-7.
    lim = 1000.
    ig = quad(log_g, 0., lim, limit=500)[0]+(np.log(8/lim**2)-2)/lim
    return {"geometry_grid": [[12, .7], [24, .7], [24, 1.2]], "straight_holes": cases,
            "level1_integral_db_m": metrics(f, il)["integral_db_m"], "level1_prediction_db_m": pred,
            "full_wave_prediction_db_m": DB*(np.pi*(cases[0]["laplace_K_m"][-1]-cases[1]["laplace_K_m"][-1])
                                                -np.pi**2*(depths[1]-depths[0])),
            "piston_power_Ig": ig, "piston_power_correction_per_m_db": -.5*DB*4*np.pi*ig}


def field_pair():
    w = make_window(1)
    rows = {}
    for end in ("duct", "pressure_release"):
        rows[end] = {}
        for loaded in (False, True):
            rows[end]["loaded" if loaded else "bare"] = axi.static_fields(w, loaded=loaded, setting=end, refine=.5)
        t, b = rows[end]["loaded"], rows[end]["bare"]
        rows[end]["delta_tau_s"] = t["tau_s"]-b["tau_s"]
        rows[end]["normalized_full_axis_static_term_db_m"] = DB*np.pi**2*AIR.c0*(t["tau_s"]-b["tau_s"])
    return rows


def fem_point(n, f, setting, lossy):
    w = make_window(n)
    length = max(.025, .14*AIR.c0/f)
    opts = axi.Options(box=length, pml=length, refine=.35 if n > 1 else .5)
    ys, powers, balance, ndofs = [], [], [], []
    for l in (False, True):
        sol, y = axi.solve(w, f, setting=setting, loaded=l, lossy=lossy, opts=opts)
        ys.append(y)
        powers.append(sol.W_t)
        ndofs.append(sol.ndofs)
        balance.append(sol.balance)
    h = ys[1]/ys[0]
    return {"f_hz": f, "n": n, "setting": setting, "lossy": lossy, "on_axis_il_db": -DB*np.log(abs(h)),
            "power_il_db": -.5*DB*np.log(powers[1]/powers[0]), "phase_rad": np.angle(h),
            "y21_bare_loaded": [[y.real, y.imag] for y in ys], "ndofs": ndofs, "balance": balance}


def laplace_pair():
    w = make_window(1)
    rows = []
    for box, refine in ((12., .7), (24., .7), (24., 1.2), (32., 1.6)):
        kr, kt = [axi.conductivity(w, loaded=l, box_radii=box, refine=refine) for l in (False, True)]
        rows.append({"box_radii": box, "refine": refine, "bare_m": kr, "loaded_m": kt,
                     "static_il_db": -DB*np.log(kt/kr), "s6_static_term_db_m": DB*np.pi*(kr-kt)})
    return rows


def wideband(n, setting, ports, refine):
    w = make_window(n)
    f = np.unique(np.r_[1., 2., 3., 5., 20., 20000., 40000.,
                        np.geomspace(4., 40000., 4401), np.arange(600., 4000., 2.)])
    h = axi.modal_transfer(w, f, setting, ports=ports, refine=refine)
    phase = np.unwrap(np.angle(h))
    il = -DB*np.log(abs(h))
    # Fit the static IL of this same discretization. The compact inviscid
    # resistance starts at second order. Compare the two nested fits.
    static = (4*il[0]-il[1])/3 if setting == "wall" else 0.
    bulk = metrics(f, il-static)
    areas = {}
    for end in (5000., 10000., 20000., 40000.):
        sel = f <= end
        areas[str(int(end))] = np.trapezoid((il[sel]-static)[::-1], AIR.c0/f[sel][::-1])
    return {"n": n, "setting": setting, "ports_per_passage": ports, "mesh_refine": refine,
            "f_hz_range": [min(f), max(f)], "points": len(f), "normalized": bulk,
            "static_il_db": static, "other_static_fit_db": (9*il[0]-il[2])/8,
            "raw_audio_db_m": metrics(f, il)["audio_db_m"], "min_raw_il_db": min(il),
            "static_phase_delay_s": -phase[0]/(2*np.pi*f[0]),
            "adiabatic_volume_term_db_m": PREF*sum(c.volume for c in w.cells)/(np.pi*w.radius**2),
            "phase_turns_in_band": (phase[-1]-phase[0])/(2*np.pi),
            "max_phase_step_rad": max(abs(np.diff(phase))),
            "cutoff_integrals_db_m": areas,
            "sample_at_hz": {str(v): float(np.interp(v, f, il)) for v in (300, 750, 1200, 1800, 3000)}}


def winding(n, setting):
    """Count zeros inside a stated box, separated from real-axis zeros and poles."""
    low, high = 10., 5000.
    near, far = -2., -1200.
    def segment(a, b, count):
        return np.linspace(a, b, count, endpoint=False)
    # Counterclockwise in the frequency plane.
    a, b, c, d = low+1j*near, low+1j*far, high+1j*far, high+1j*near
    f = np.r_[segment(a, b, 180), segment(b, c, 450), segment(c, d, 180),
              segment(d, a, 5000), a]
    q = axi.modal_transfer(make_window(n), f, setting, ports=5, refine=.8, return_flux=True)
    counts = []
    for trace in q:
        step = np.angle(trace[1:]/trace[:-1])
        step2 = np.angle(trace[2::2]/trace[:-2:2])
        counts.append({"zeros": int(round(step.sum()/(2*np.pi))),
                       "turns": step.sum()/(2*np.pi), "coarse_turns": step2.sum()/(2*np.pi),
                       "max_phase_step_rad": max(abs(step)),
                       "resolved_on_grids": bool(max(abs(step)) < np.pi/2
                                                and abs(step.sum()-step2.sum()) < .01)})
    return {"n": n, "setting": setting, "re_hz": [low, high], "im_hz": [far, near],
            "bare_loaded": counts}


def reservoir(box, refine):
    w = make_window(1)
    rows = [axi.static_fields(w, (.0001, .001), setting="wall", loaded=l, refine=refine,
                              box_radii=box) for l in (False, True)]
    r, t = rows
    c = w.cells[0].volume/AIR.p_atm
    delta = t["tau_s"]-r["tau_s"]
    return {"box_radii": box, "refine": refine, "bare_loaded": rows,
            "static_il_db": DB*np.log(t["r_total_pa_s_m3"]/r["r_total_pa_s_m3"]),
            "delta_field_s": delta,
            "delta_phase_s": t["phase"][0]["phase_delay_s"]-r["phase"][0]["phase_delay_s"],
            "normalized_static_term_db_m": DB*np.pi**2*AIR.c0*delta,
            "midpoint_shunt_estimate_db_m": DB*np.pi**2*AIR.c0*t["r_total_pa_s_m3"]*c/4}


def viscous_spectrum(refine):
    """Direct integration for the bounded mixed-element model with resistive ports."""
    w = make_window(1)
    f = np.unique(np.r_[np.geomspace(.0001, 1e6, 701), np.arange(650., 3000., 12.),
                        20., 20000., 40000., 100000.])
    field = [axi.static_fields(w, f, loaded=l, refine=refine) for l in (False, True)]
    def response(row):
        q = np.array([x["y21"] for x in row["phase"]])
        return (q[:, 0]+1j*q[:, 1])*row["r_total_pa_s_m3"]
    h = response(field[1])/response(field[0])
    il = -DB*np.log(abs(h))
    integ = metrics(f, il)
    cutoff = {}
    for end in (20000., 40000., 100000., 1000000.):
        band = f <= end
        cutoff[str(int(end))] = np.trapezoid(il[band][::-1], AIR.c0/f[band][::-1])
    return {"refine": refine, "dofs": [x["dofs"] for x in field],
            "discrete_integral": integ, "cutoff_integrals_db_m": cutoff,
            "field_prediction_db_m": DB*np.pi**2*AIR.c0*(field[1]["tau_s"]-field[0]["tau_s"]),
            "scope": "The fixed meshes resolve the low-frequency thermal limit. Use the high-frequency "
                     "mesh differences to assess the spectral integral."}


def other_payback():
    rows = []
    for depth, q in ((.025, .25), (.025, 1.), (.025, 10.), (.025, 100.), (.10, 10.)):
        fn = lambda f: piston_il(f, .015, HEIGHT, TUNING, q, depth)
        f = np.geomspace(1., 2e5, 3501)
        i = np.argmin(fn(f))
        opt = optimize.minimize_scalar(fn, method="bounded", bounds=(f[i-1], f[i+1]))
        rows.append({"depth_m": depth, "quality": q, "f_pay_hz": opt.x, "min_il_db": opt.fun})
    return rows


def run():
    from importlib.metadata import version
    for name in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
        if os.environ.get(name) != "1":
            raise RuntimeError(f"Set {name}=1 before starting the study.")
    f = grid()
    inputs = {"disc_radius_m": RADIUS, "triangular_pitch_m": PITCH, "wall_depth_m": DEPTH,
              "shunt_volume_m3": VOLUME, "tuning_hz": TUNING, "quality": Q_HR,
              "slit_width_depth_pitch_m": [.002, .04, .01], "slit_groove_width_length_m": [.002, .022],
              "slit_groove_quality": 15., "grid_hz": [min(f), max(f)], "n_frequencies": len(f),
              "study_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "skfem": version("scikit-fem"), "windows": [make_window(n) for n in (1, 2, 3)]}
    stamp = hashlib.sha256(json.dumps(to_jsonable([inputs, code_version(), AIR.as_dict()]),
                                      sort_keys=True).encode()).hexdigest()
    partial = RESULTS / (NAME+".partial.jsonl")
    done = {}
    if partial.exists():
        for line in partial.read_text().splitlines():
            if line:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec["stamp"] == stamp:
                    done[rec["key"]] = rec["value"]
    def item(key, func, *args):
        if key not in done:
            data = to_jsonable(func(*args))
            with partial.open("a") as out:
                out.write("\n"+json.dumps(dict(stamp=stamp, key=key, value=data), allow_nan=False)+"\n")
                out.flush()
                os.fsync(out.fileno())
            done[key] = data
            print(key, flush=True)
        return done[key]
    data = {"validation": item("validation", validation),
            "payback": item("payback", check_payback),
            "discs": [item(f"discs{n}", array, f, "discs", n) for n in range(4)],
            "periodic": item("periodic", periodic_audio, f),
            "laplace": item("laplace", laplace_pair), "S6": item("s6", s6),
            "fields": item("fields", field_pair),
            "slits": [item(f"slits{n}", array, f, "slits", n) for n in (1, 3, 7, 15, 31)]}
    data["payback_parameter_checks"] = item("payback_other", other_payback)
    for row in data["discs"]:
        row["audio_reduction_vs_periodic_audio_pct"] = 100*(1-row["on_axis"]["audio_db_m"]/data["periodic"]["audio_db_m"])
    for row in data["slits"]:
        tail = DB*np.log(1.5)*AIR.c0/max(f)
        row["leading_tail_db_m"] = tail
        row["on_axis_plus_leading_tail_db_m"] = row["on_axis"]["integral_db_m"]+tail
    data["reservoir"] = [item(f"reservoir.{b}.{r}", reservoir, b, r) for b, r in ((4., .42), (8., .42), (8., .65))]
    data["wideband_ideal"] = [item(f"modal.{n}.{setting}.{p}.{r}", wideband, n, setting, p, r)
                              for n in (1, 2, 3) for setting in ("wall", "duct") for p, r in ((4, .65), (6, 1.))]
    data["zero_contours"] = [item(f"zeros.{n}.{end}", winding, n, end)
                             for n in (1, 2, 3) for end in ("wall", "duct")]
    data["wideband_thermoviscous_duct"] = [item(f"visc_spectrum.{r}", viscous_spectrum, r) for r in (.35, .5)]
    data["fem"] = []
    for n in (1, 2, 3):
        for setting in ("duct", "wall"):
            for lossy in (False, True):
                for hz in ((5., 300., 750., 1000., 1200., 1500., 2000., 3000.) if n == 1
                           else (300., 750., 1200., 1800.)):
                    key = f"fem.{n}.{setting}.{lossy}.{hz}"
                    data["fem"].append(item(key, fem_point, n, hz, setting, lossy))
    data["scope"] = ("The absorbing-layer field solves sample the spectrum. The ideal-air modal FEM integrates to 40 kHz. The ordinary wall integral diverges when "
                     "the finite mouth of a side chamber changes the static conductivity. The periodic "
                     "full-axis result uses the analytic static term. The array calculation prescribes "
                     "one velocity per mouth. The slit calculation uses a distributed causal resistance.")
    path = write_result(NAME, data, inputs, AIR)
    partial.unlink(missing_ok=True)
    print(path.name, flush=True)
    return data


if __name__ == "__main__":
    run()
