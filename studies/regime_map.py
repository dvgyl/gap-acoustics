"""D3: the regime map (claim C4, with row A2).

Level 1, real air, d = 40 mm, diffuse field. Grid f = 100 Hz to 10 kHz,
w = 10 um to 10 mm. Four borders and their formulas:
    (i)   f = f_1(w)           first resonance, X_1 = 1 (row A1)
    (ii)  w = w_c,1(f)         wall loss equals radiation loss
    (iii) w = 2.25 delta_v     friction equals inertia, below f_1
    (iv)  w = w_att(f)         |Im k_s| d = 1, above f_1 (row A2)
Each border is also found from the exact model, by its physical definition:
    (i)   the steepest rise of tau_d with f (the onset of resonant transmission)
    (ii)  absorbed power = 2 x transmitted power in the diffuse field. A symmetric
          resonator radiates as much to the source side as to the far side, so this
          is "wall loss = radiation loss".
    (iii) local slope d ln tau_d / d ln w = 3, midway between inertia (1) and friction (5)
    (iv)  |Im k_s| d = 1 with the exact channel function
Claim C4 fails if a numerical border lies more than 20 % from its formula.
Writes results/regime_map.json (figure F4).
"""
from __future__ import annotations

import numpy as np
from scipy import optimize

from gap_acoustics import Air, SlitGap, channel, incidence, laws, network, radiation, tau_diffuse
from studies import write_result

AIR = Air()
DEPTH = 0.04
F = np.geomspace(100.0, 10000.0, 241)          # 120 per decade
W = np.geomspace(10e-6, 10e-3, 181)            # 60 per decade
CRIT = 0.20
NARROW_KW = 0.5
WC_X_RANGE = (1.1, 1.9)        # border (ii): only mode 1 resonates, away from its onset
SUB_X_MAX = 0.5                # border (iii): below the resonance
WC_F_MIN = 3000.0              # the absorption map is computed for f >= this
WC_W_MIN = 0.1e-3              # ... and for w >= this


def tau_map():
    """tau_d[w, f] in real air."""
    return np.array([tau_diffuse(SlitGap.straight(float(w), DEPTH), F, AIR, True) for w in W])


# ---------------------------------------------------------------- border (ii): energy balance

def _powers(gap, f, s):
    """Transmission and absorption cross-sections for one plane wave (level 1)."""
    s = np.minimum(np.abs(s), incidence.S_MAX)
    T = network.gap_matrix(gap, f, AIR.k(f) * s, AIR, True)
    A, B, C, D = T[..., 0, 0], T[..., 0, 1], T[..., 1, 0], T[..., 1, 1]
    z = radiation.slit_impedance(gap.width, f, s, AIR, "mid")
    q2 = 1.0 / (A * z + B + z * (C * z + D))          # volume velocity out per blocked pressure
    p1, q1 = (A * z + B) * q2, (C * z + D) * q2       # state at the entrance of the slit
    out = z.real * np.abs(q2) ** 2
    sig = 4.0 * AIR.Z0 * out                           # equals incidence.sigma_tl
    return sig, sig * (np.real(p1 * np.conj(q1)) - out) / out


def _breakpoints(w, f):
    """Points in s at and around each predicted resonance line."""
    t = laws.diffuse_terms(w, DEPTH, f, AIR, True)
    k = float(AIR.k(f))
    ks = float(np.real(channel.k_s(w, f, AIR)))
    pts = list(np.linspace(0.0, 1.0, 9))
    for i in range(t["X"].shape[0]):
        n = i + 1
        deff = float(laws.effective_depth(w, DEPTH, f, n, AIR, True))
        kzn = n * np.pi / deff
        eta = 2.0 * w / deff * (1.0 + float(t["wc"][i] / w) ** 2)
        for m in (-10.0, -3.0, -1.0, -0.3, 0.0, 0.3, 1.0, 3.0, 10.0):
            s2 = (ks**2 - kzn**2 + m * eta * kzn**2) / k**2
            if 0.0 < s2 < 1.0:
                pts.append(np.sqrt(s2))
    return np.array(pts)


def loss_ratio(w, freqs):
    """r = (diffuse absorbed power) / (2 x diffuse transmitted power), for each frequency."""
    g = SlitGap.straight(float(w), DEPTH)

    def fun(i, s):
        sg, sa = _powers(g, freqs[i // 2], s)
        return np.where(i % 2 == 0, sg, sa)

    bps = [_breakpoints(w, f) for f in freqs for _ in range(2)]
    res = incidence.integrate_batch(fun, bps, rtol=1e-5).reshape(-1, 2)
    return res[:, 1] / (2.0 * res[:, 0])


# ---------------------------------------------------------------- crossings

def _crossing(x, y, level, falling=True):
    """First x where y crosses `level` (interpolated in ln x), or None."""
    y = np.asarray(y, float) - level
    for i in range(len(y) - 1):
        a, b = y[i], y[i + 1]
        if np.isfinite(a) and np.isfinite(b) and ((a > 0 >= b) if falling else (a < 0 <= b)):
            t = a / (a - b)
            return float(np.exp(np.log(x[i]) + t * (np.log(x[i + 1]) - np.log(x[i]))))
    return None


def border_f1(lt):
    """(i) Steepest rise of ln tau_d with ln f, in 0.5 f_1 to 1.5 f_1 of the formula."""
    sf = np.gradient(lt, np.log(F), axis=1)
    f1 = laws.resonance_frequency(W, DEPTH, 1, AIR, lossy=True)
    rows = []
    for i, w in enumerate(W):
        win = (F >= 0.5 * f1[i]) & (F <= 1.5 * f1[i])
        if win.sum() < 3:
            continue
        j = np.nonzero(win)[0][np.argmax(sf[i, win])]
        dx = 0.0
        if 0 < j < F.size - 1:                         # vertex of the parabola through three slopes
            y0, y1, y2 = sf[i, j - 1:j + 2]
            curv = y0 - 2.0 * y1 + y2
            if curv < 0.0:
                dx = float(np.clip(0.5 * (y0 - y2) / curv, -0.5, 0.5))
        fn = float(np.exp(np.log(F[j]) + dx * (np.log(F[1]) - np.log(F[0]))))
        watt = float(laws.attenuation_width(DEPTH, f1[i], AIR))
        rows.append({"width_m": float(w), "f1_formula_hz": float(f1[i]), "f_numeric_hz": fn,
                     "ratio": fn / float(f1[i]), "max_slope": float(sf[i, j]),
                     "compared": bool(w > watt and AIR.k(f1[i]) * w < NARROW_KW), "w_over_watt": float(w) / watt})
    return rows


def border_wc():
    """(ii) Width where absorbed power = 2 x transmitted power, f >= WC_F_MIN."""
    fs = F[F >= WC_F_MIN]
    ws = W[W >= WC_W_MIN]
    r = np.array([loss_ratio(w, fs) for w in ws])          # r[w, f]
    rows = []
    for j, f in enumerate(fs):
        wn = _crossing(ws, np.log(r[:, j]), 0.0, falling=True)
        if wn is None:
            continue
        X1 = float(laws.X_n(wn, DEPTH, f, 1, AIR, True))
        wc = float(laws.critical_width(DEPTH, f, 1, X1, AIR))
        rows.append({"f_hz": float(f), "w_numeric_m": wn, "wc_formula_m": wc, "ratio": wn / wc, "X1": X1,
                     "compared": bool(WC_X_RANGE[0] <= X1 <= WC_X_RANGE[1] and AIR.k(f) * wn < NARROW_KW)})
    return rows, {"f_hz": fs, "width_m": ws, "r": r}


def border_friction(lt):
    """(iii) Width where d ln tau_d / d ln w = 3, below the resonance."""
    sw = np.gradient(lt, np.log(W), axis=0)
    rows = []
    for j, f in enumerate(F):
        wn = _crossing(W, sw[:, j], 3.0, falling=True)
        if wn is None:
            continue
        X1 = float(laws.X_n(wn, DEPTH, f, 1, AIR, True))
        wf = float(laws.friction_width(f, AIR))
        rows.append({"f_hz": float(f), "w_numeric_m": wn, "formula_m": wf, "ratio": wn / wf, "X1": X1,
                     "compared": bool(X1 <= SUB_X_MAX)})
    return rows


def border_att():
    """(iv) Width where |Im k_s| d = 1 (exact channel function), above f_1."""
    rows = []
    for f in F:
        g = lambda lw: abs(float(np.imag(channel.k_s(np.exp(lw), f, AIR)))) * DEPTH - 1.0
        wn = float(np.exp(optimize.brentq(g, np.log(1e-7), np.log(1e-1), xtol=1e-10)))
        wa = float(laws.attenuation_width(DEPTH, f, AIR))
        X1 = float(laws.X_n(wa, DEPTH, f, 1, AIR, True))
        rows.append({"f_hz": float(f), "w_numeric_m": wn, "formula_m": wa, "ratio": wn / wa, "X1_at_formula": X1,
                     "compared": bool(X1 >= 1.0)})
    return rows


def verdict(name, rows, what, key, edges):
    """Verdict over all compared points, and the largest deviation in bins of key(row)."""
    sel = [r for r in rows if r["compared"]]
    dev = [abs(r["ratio"] - 1.0) for r in sel]
    worst = sel[int(np.argmax(dev))] if sel else None
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        part = [abs(r["ratio"] - 1.0) for r in sel if lo <= key(r) < hi]
        bins.append({"from": lo, "to": hi, "n_points": len(part), "max_abs_deviation": max(part) if part else None})
    return {"claim": "C4", "border": name, "test": what, "criterion": f"|numeric / formula - 1| <= {CRIT}",
            "n_points": len(sel), "max_abs_deviation": max(dev) if dev else None,
            "share_within": (sum(d <= CRIT for d in dev) / len(dev)) if dev else None,
            "worst": worst, "pass": (bool(max(dev) <= CRIT) if dev else None), "by_bin": bins}


def formula_curves():
    """The four borders from their formulas, for the figure."""
    f1 = laws.resonance_frequency(W, DEPTH, 1, AIR, lossy=True)
    watt_at_f1 = laws.attenuation_width(DEPTH, f1, AIR)
    f2 = laws.resonance_frequency(W, DEPTH, 2, AIR, lossy=True)
    wc1 = laws.critical_width_curve(DEPTH, F, 1, AIR)
    wc2 = laws.critical_width_curve(DEPTH, F, 2, AIR)
    X1 = laws.X_n(wc1, DEPTH, F, 1, AIR, True)
    X2 = laws.X_n(wc2, DEPTH, F, 2, AIR, True)
    fr = laws.friction_width(F, AIR)
    wa = laws.attenuation_width(DEPTH, F, AIR)
    return {
        "f1": {"width_m": W, "f_hz": f1, "exists": W > watt_at_f1},
        "f2": {"width_m": W, "f_hz": f2, "exists": W > laws.attenuation_width(DEPTH, f2, AIR)},
        "wc1": {"f_hz": F, "width_m": wc1, "exists": X1 > 1.0},
        "wc2": {"f_hz": F, "width_m": wc2, "exists": X2 > 1.0},
        "friction": {"f_hz": F, "width_m": fr, "exists": laws.X_n(fr, DEPTH, F, 1, AIR, True) < 1.0},
        "watt": {"f_hz": F, "width_m": wa, "exists": laws.X_n(wa, DEPTH, F, 1, AIR, True) >= 1.0},
        "narrow_channel_limit": {"f_hz": F, "width_m": NARROW_KW / AIR.k(F),
                                 "meaning": "k w = 0.5; above this line the level-1 model leaves its range"},
    }


def regimes():
    """Names of the four regimes and one point inside each, for the labels of figure F4."""
    f_lo, f_hi = 600.0, 6500.0
    return [
        {"name": "plug flow (inertia)", "below_f1": True, "f_hz": f_lo, "width_m": 2e-3},
        {"name": "viscous (friction, attenuated)", "below_f1": None, "f_hz": f_lo, "width_m": 20e-6},
        {"name": "resonant, radiation-limited", "below_f1": False, "f_hz": f_hi, "width_m": 3e-3},
        {"name": "resonant, wall-loss-limited", "below_f1": False, "f_hz": f_hi,
         "width_m": float(np.sqrt(laws.attenuation_width(DEPTH, f_hi, AIR) * laws.critical_width_curve(DEPTH, f_hi, 1, AIR)))},
    ]


def run():
    lt = np.log(tau_map())
    b1 = border_f1(lt)
    b2, rmap = border_wc()
    b3 = border_friction(lt)
    b4 = border_att()
    data = {
        "map": {"f_hz": F, "width_m": W, "R_slit_dB": np.round(-10.0 / np.log(10.0) * lt, 3),
                "meaning": "R_slit = -10 log10 tau_d, real air, diffuse field; rows are widths, columns are frequencies"},
        "formulas": formula_curves(),
        "numeric": {"f1": b1, "wc": b2, "friction": b3, "watt": b4},
        "regimes": regimes(),
        "verdicts": {
            "C4_i_f1": verdict("f_1", b1, "steepest rise of tau_d against the formula f_1 (X_1 = 1), for w > w_att and k w < 0.5",
                               lambda r: r["w_over_watt"], [1.0, 1.5, 2.0, 3.0, 5.0, 1e9]),
            "C4_ii_wc": verdict("w_c", b2, "absorbed = 2 x transmitted power against w_c,1, for 1.1 <= X_1 <= 1.9 and k w < 0.5",
                                lambda r: r["X1"], [1.1, 1.3, 1.5, 1.7, 1.8, 1.9]),
            "C4_iii_friction": verdict("2.25 delta_v", b3, "slope d ln tau_d / d ln w = 3 against 2.25 delta_v, for X_1 <= 0.5",
                                       lambda r: r["X1"], [0.0, 0.1, 0.3, 0.5]),
            "C4_iv_watt": verdict("w_att", b4, "|Im k_s| d = 1 (exact) against (k d / 2) delta_eff, above f_1",
                                  lambda r: r["f_hz"], [2000.0, 3000.0, 5000.0, 7000.0, 10001.0]),
        },
        "loss_ratio_map": {"f_hz": rmap["f_hz"], "width_m": rmap["width_m"], "r": np.round(rmap["r"], 5)},
    }
    v = data["verdicts"]
    data["verdicts"]["C4_all"] = {"claim": "C4", "test": "all four borders", "criterion": "every border passes",
                                  "pass": all(x["pass"] for x in v.values())}
    inputs = {"depth_m": DEPTH, "f_hz": [F[0], F[-1], F.size], "width_m": [W[0], W[-1], W.size], "level": "tl",
              "lossy": True, "max_angle_deg": 90.0, "criterion": CRIT, "wc_X_range": WC_X_RANGE,
              "friction_X_max": SUB_X_MAX, "narrow_kw_limit": NARROW_KW}
    write_result("regime_map", data, inputs, AIR)
    for k, x in data["verdicts"].items():
        print(f"  {k}: pass={x['pass']} n={x.get('n_points')} max={x.get('max_abs_deviation')}")


if __name__ == "__main__":
    run()
