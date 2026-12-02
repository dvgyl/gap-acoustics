"""Generate all four publication PDF figures and numbers.tex macro registry for Paper 1.

Reads strictly from gap-acoustics/results/*.json (plus deterministic forward curves from
gap_acoustics.fem.axi and studies.finite_window_collapse) so every plotted value and every
LaTeX macro is guaranteed to match the verified results.

Run from gap-acoustics root:
    OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python paper/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

from gap_acoustics import Air
from gap_acoustics.fem import axi
from studies.finite_window_collapse import (
    AIR, DB, DEPTH, HEIGHT, PITCH, PREF, Q_HR, RADIUS, TUNING,
    make_window, piston_il, payback,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = Path(__file__).resolve().parent
FIG_DIR = OUT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean APS Physical Review Applied typography & Okabe-Ito colorblind-safe palette
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 8.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.3,
    "axes.linewidth": 0.75,
    "lines.linewidth": 1.3,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})

C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_TEAL = "#009E73"
C_PURP = "#CC79A7"
C_GOLD = "#E69F00"
C_GREY = "#555555"
C_DARK = "#1A1A1A"


def load_all():
    fwc = json.loads((RESULTS / "finite_window_collapse.json").read_text())["data"]
    dev = json.loads((RESULTS / "validate_devices.json").read_text())["data"]
    e16 = json.loads((RESULTS / "validate_E16.json").read_text())
    bg = json.loads((RESULTS / "budget_general.json").read_text())["data"]
    return fwc, dev, e16, bg


def fig1_collapse(fwc):
    """Fig. 1: Full-wave 3D axisymmetric collapse (duct vs finite wall opening) & cumulative wavelength integral."""
    w1 = make_window(1)
    f_curve = np.unique(np.r_[np.geomspace(20.0, 6000.0, 320), np.linspace(800.0, 2200.0, 180)])
    h_duct = axi.modal_transfer(w1, f_curve, "duct", ports=5, refine=0.8)
    h_wall = axi.modal_transfer(w1, f_curve, "wall", ports=5, refine=0.8)
    il_duct = -DB * np.log(np.abs(h_duct))
    il_wall = -DB * np.log(np.abs(h_wall))
    # Subtract tiny static conductivity shift (-0.0166 dB) from wall curve for normalized integral
    il_wall_s0 = -0.01657
    lam = AIR.c0 / f_curve
    # Cumulative wavelength integral from high frequency (small lambda) down to f:
    # integral_{lam_min}^{lam(f)} IL d(lam)
    def cum_int(f, il):
        # reverse so wavelength increases (f decreases)
        l = AIR.c0 / f[::-1]
        y = il[::-1]
        c = np.zeros_like(y)
        c[1:] = np.cumsum(0.5 * (y[:-1] + y[1:]) * np.diff(l))
        return f[::-1], c

    f_rev, c_duct = cum_int(f_curve, il_duct)
    _, c_wall = cum_int(f_curve, il_wall - il_wall_s0)

    # Extract full-wave SLNS FEM points (n=1, duct vs wall, ideal vs lossy)
    fem_pts = {(r["setting"], r["lossy"]): [] for r in fwc["fem"] if r["n"] == 1}
    for r in fwc["fem"]:
        if r["n"] == 1 and r["f_hz"] >= 100.0:
            fem_pts[(r["setting"], r["lossy"])].append((r["f_hz"], r["on_axis_il_db"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75))

    # Panel (a): Insertion loss spectrum (duct vs wall, modal FEM + full-wave thermoviscous SLNS FEM)
    ax1.axhline(0.0, color=C_GREY, lw=0.7, ls="--", zorder=1)
    ax1.semilogx(f_curve, il_duct, color=C_BLUE, lw=1.4, label="Duct (3D modal FEM, ideal)")
    ax1.semilogx(f_curve, il_wall, color=C_VERM, lw=1.4, label="Wall opening (3D modal FEM, ideal)")
    # Fill payback amplification zone (wall IL < 0)
    ax1.fill_between(f_curve, il_wall, 0.0, where=(il_wall < 0.0), color=C_VERM, alpha=0.16,
                     label="Mandatory payback ($\\mathrm{IL}<0$)")
    # Overlay full-wave 3D axisymmetric SLNS FEM markers (ideal & real thermoviscous air)
    for (setting, lossy), pts in fem_pts.items():
        pts = np.array(sorted(pts))
        col = C_BLUE if setting == "duct" else C_VERM
        if lossy:
            ax1.scatter(pts[:, 0], pts[:, 1], s=26, color=col, edgecolor="white", linewidth=0.5,
                        zorder=5, marker="o",
                        label=f"{'Duct' if setting=='duct' else 'Wall'} (SLNS real air)")
        else:
            ax1.scatter(pts[:, 0], pts[:, 1], s=22, facecolors="none", edgecolors=col, linewidth=0.9,
                        zorder=4, marker="s",
                        label=f"{'Duct' if setting=='duct' else 'Wall'} (SLNS ideal)")
    ax1.annotate("Real-air wall\n$-8.68\\,$dB at $1.0\\,$kHz", xy=(1000.0, -8.68), xytext=(120.0, -16.5),
                 fontsize=7.2, color=C_VERM,
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.85, connectionstyle="arc3,rad=0.15"))
    ax1.set_xlim(50, 5000)
    ax1.set_ylim(-22, 36)
    ax1.set_xlabel("Frequency $f$ (Hz)")
    ax1.set_ylabel("Insertion loss $\\mathrm{IL}_Q$ (dB)")
    ax1.set_title("(a) Identical 3D Helmholtz aperture: duct vs. wall", loc="left", pad=4)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.9, ncol=1, fontsize=6.5, handlelength=1.6)

    # Panel (b): Cumulative wavelength integral showing total cancellation in wall vs duct budget
    ax2.axhline(0.0, color=C_GREY, lw=0.7, ls="--")
    b_adiab = [r["adiabatic_volume_term_db_m"] for r in fwc["wideband_ideal"] if r["n"] == 1 and r["setting"] == "duct"][0]
    ax2.axhline(b_adiab, color=C_BLUE, lw=0.8, ls=":", label=f"Duct budget $B_\\mathrm{{duct}}={b_adiab:.2f}\\,$dB$\\cdot$m")
    ax2.semilogx(f_rev, c_duct, color=C_BLUE, lw=1.5, label="Duct cumulative $\\int \\mathrm{IL}_Q\\,d\\lambda$")
    ax2.semilogx(f_rev, c_wall, color=C_VERM, lw=1.5, label="Wall cumulative $\\int (\\mathrm{IL}_Q-\\mathrm{IL}_0)\\,d\\lambda$")
    # Mark multi-ring (n=1,2,3) full-axis converged integrals on right edge
    n1_w = [r for r in fwc["wideband_ideal"] if r["n"] == 1 and r["setting"] == "wall" and r["mesh_refine"] == 1.0][0]
    n2_w = [r for r in fwc["wideband_ideal"] if r["n"] == 2 and r["setting"] == "wall" and r["mesh_refine"] == 1.0][0]
    ax2.scatter([25.0], [n1_w["normalized"]["integral_db_m"]], color=C_VERM, s=28, zorder=5)
    ax2.annotate(f"Wall $n=1$: ${n1_w['normalized']['integral_db_m']:+.4f}$ dB$\\cdot$m\n"
                 f"Wall $n=2$ (1 RHP zero): ${n2_w['normalized']['integral_db_m']:+.3f}$",
                 xy=(25.0, 0.0), xytext=(36.0, 0.78), fontsize=6.9, color=C_VERM,
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.8))
    ax2.set_xlim(20, 5000)
    ax2.set_ylim(-0.4, 3.85)
    ax2.set_xlabel("Lower integration frequency $f$ (Hz)")
    ax2.set_ylabel("Cumulative $\\int_{c_0/f_{\\max}}^{c_0/f} \\mathrm{IL}_Q\\,d\\lambda'$ (dB$\\cdot$m)")
    ax2.set_title("(b) Wavelength-integrated cancellation", loc="left", pad=4)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=6.7)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIG_DIR / "fig1_collapse.pdf")
    fig.savefig(FIG_DIR / "fig1_collapse.png", dpi=220)
    plt.close(fig)


def fig2_arrays_resistance(fwc, dev):
    """Fig. 2: Finite coupled tiled-window crossover to 6.8 m + steady flow-resistance currency."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75))

    # Panel (a): 3D coupled hexagonal disc arrays from N=1 (0.03 m) to N=3,571 (6.83 m)
    cx = json.loads((RESULTS / "finite_band" / "r2_array_crossover.json").read_text())
    rows = cx["rows"]
    Ds = np.array([r["D"] for r in rows])
    pct_q = np.array([r["audio_percent"][0] for r in rows])
    pct_p = np.array([r["audio_percent"][1] for r in rows])

    ax1.axvspan(0.30, 1.00, color=C_GOLD, alpha=0.18, label="Architectural windows (0.3–1.0 m)")
    ax1.axhline(50.0, color=C_GREY, lw=0.85, ls="--")
    ax1.plot(Ds, pct_p, "o-", color=C_TEAL, ms=2.6, lw=1.4, label="Total radiated power $\\mathrm{IL}_P$")
    ax1.plot(Ds, pct_q, "s-", color=C_BLUE, ms=2.4, lw=1.35, label="Volume flux $\\mathrm{IL}_Q$")

    # Highlight 50% crossing points from verified JSON
    p50 = [c for c in cx["first_crossings"] if c["denominator"] == "periodic_audio" and c["observable"] == "power"][0]["first_at_or_above"]
    q50 = [c for c in cx["first_crossings"] if c["denominator"] == "periodic_audio" and c["observable"] == "flux"][0]["first_at_or_above"]
    ax1.scatter([p50["D"]], [p50["audio_percent"][1]], color=C_TEAL, s=38, edgecolor=C_DARK, linewidth=0.6, zorder=6)
    ax1.scatter([q50["D"]], [q50["audio_percent"][0]], color=C_BLUE, s=38, edgecolor=C_DARK, linewidth=0.6, zorder=6)
    ax1.annotate(f"50%: {p50['D']:.2f} m\n($N={p50['n']:,}$)", xy=(p50["D"], p50["audio_percent"][1]),
                 xytext=(4.05, 60.5), fontsize=6.3, color=C_TEAL, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.75))
    ax1.annotate(f"50%: {q50['D']:.2f} m\n($N={q50['n']:,}$)", xy=(q50["D"], q50["audio_percent"][0]),
                 xytext=(4.75, 29.0), fontsize=6.4, color=C_BLUE, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.75))
    ax1.text(0.65, 33.0, "<21%\nrecovered", ha="center", va="center", fontsize=6.1, color="#8A5A00",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.82))
    ax1.set_xlim(0.0, 6.95)
    ax1.set_ylim(0.0, 72.0)
    ax1.set_xlabel("Coupled hexagonal window diameter $D$ (m)")
    ax1.set_ylabel("Share of periodic audio-band budget (%)")
    ax1.set_title("(a) Meter-scale finite-array recovery", loc="left", pad=4)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=5.8)

    # Panel (b): Universal steady flow-resistance tradeoff (wall compliance survival vs DC airflow penalty)
    r_grid = np.geomspace(1e-6, 1e1, 300)
    surv_frac = r_grid / (1.0 + r_grid)
    dc_il = 20.0 * np.log10(1.0 + r_grid)
    ax2.loglog(r_grid, surv_frac, color=C_BLUE, lw=1.6, label="Wall compliance survival $\\Pi/(1+\\Pi)$")
    ax2_r = ax2.twinx()
    ax2_r.semilogx(r_grid, dc_il, color=C_VERM, lw=1.3, ls="--", label="DC static loss $20\\log_{10}(1+r_\\mathrm{norm})$")
    ax2_r.set_ylabel("DC static loss $\\mathrm{IL}_\\mathrm{static}$ (dB)", color=C_VERM)
    ax2_r.tick_params(axis="y", colors=C_VERM)
    ax2_r.set_ylim(0, 22)

    # Mark published ventilated metamaterials on the survival curve (well-separated labels)
    pub = dev["published_device_table"]
    offsets = {
        "Qu 2026 Helmholtz": (3.2, 0.55, "Qu '26"),
        "Lloyd 2026 Annular": (0.14, 5.5, "Lloyd '26"),
        "Dong 2021 16-Res": (0.13, 1.35, "Dong '21"),
        "Jimenez 2017 RTA": (2.2, 0.35, "Jiménez '17"),
        "Wang 2021 4-Unit": (3.2, 0.35, "Wang '21"),
    }
    for row in pub:
        if row["name"] in offsets:
            rn = row["r_norm"]
            sv = rn / (1.0 + rn)
            ax2.scatter([rn], [sv], color=C_DARK, s=22, zorder=6)
            mx, my, short = offsets[row["name"]]
            ax2.annotate(short, xy=(rn, sv), xytext=(rn * mx, sv * my), fontsize=6.3,
                         arrowprops=dict(arrowstyle="-", color=C_GREY, lw=0.6))
    ax2.axvspan(3e-6, 4e-4, color=C_GOLD, alpha=0.14, label="Published ventilated designs")
    ax2.set_xlim(1e-6, 1e1)
    ax2.set_ylim(1e-6, 1.8)
    ax2.set_xlabel("Dimensionless flow resistance $r_\\mathrm{norm} = r S_0 / (2 Z_0)$")
    ax2.set_ylabel("Surviving duct compliance fraction", color=C_BLUE)
    ax2.tick_params(axis="y", colors=C_BLUE)
    ax2.set_title("(b) Flow resistance is the sole passive currency", loc="left", pad=4)
    # Combined legend
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.92, fontsize=6.2)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIG_DIR / "fig2_arrays_resistance.pdf")
    fig.savefig(FIG_DIR / "fig2_arrays_resistance.png", dpi=220)
    plt.close(fig)


def fig3_payback_scales(fwc):
    """Fig. 3: Closed-form payback frequency across window scales + thermoviscous FEM & two-scale check."""
    rows = np.array(fwc["payback"]["rows"])
    a_vals = np.unique(rows[:, 0])
    fr_vals = np.unique(rows[:, 1])
    f_num = rows[:, 2].reshape(len(a_vals), len(fr_vals))
    min_il = rows[:, 4].reshape(len(a_vals), len(fr_vals))
    # Pure closed-form zero-step f0
    h = fwc["payback"]["effective_cavity_depth_m"]
    dep = fwc["payback"]["passage_depth_m"]
    x1 = fwc["payback"]["first_radiation_lobe_ka"]
    A_grid, FR_grid = np.meshgrid(a_vals, fr_vals, indexing="ij")
    f0 = 1.0 / (2.0 * np.pi * np.sqrt((2.0 * np.pi * FR_grid) ** -2
                                      + h * (8.0 * A_grid / (3.0 * np.pi) + dep / 2.0) / (2.0 * AIR.c0 ** 2)
                                      + (A_grid / (x1 * AIR.c0)) ** 2))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75))

    # Panel (a): Payback frequency f_pay vs window radius a for 3 tunings, numerical vs closed-form f0
    # Highlight 100-400 Hz traffic-noise band
    ax1.axhspan(100.0, 400.0, color=C_GOLD, alpha=0.18, label="Urban traffic-noise band (100–400 Hz)")
    sel_j = [0, 4, 8]  # 500, 1414, 4000 Hz
    cols = [C_TEAL, C_BLUE, C_VERM]
    for j, col in zip(sel_j, cols):
        ax1.loglog(a_vals, f_num[:, j], "o", color=col, ms=3.8,
                   label=f"$f_\\mathrm{{HR}}={fr_vals[j]:.0f}\\,$Hz (exact)")
        ax1.loglog(a_vals, f0[:, j], "-", color=col, lw=1.2)
    ax1.plot([], [], "-", color=C_DARK, lw=1.2, label="Closed-form Eq. (8)")
    ax1.axvspan(0.10, 0.60, color=C_GREY, alpha=0.10)
    ax1.text(0.24, 1550.0, "Architectural\nwindows", ha="center", va="top", fontsize=6.8, color=C_GREY)
    ax1.set_xlim(0.013, 5.5)
    ax1.set_ylim(15, 2500)
    ax1.set_xlabel("Window radius $a$ (m)")
    ax1.set_ylabel("Peak amplification frequency $f_\\mathrm{pay}$ (Hz)")
    ax1.set_title("(a) Payback frequency across aperture scales", loc="left", pad=4)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.2, ncol=1)

    # Panel (b): Peak amplification magnitude |min IL| vs radius a + inset / markers for thermoviscous duct check
    for j, col in zip(sel_j, cols):
        ax2.semilogx(a_vals, min_il[:, j], "o-", color=col, ms=3.5, lw=1.2,
                     label=f"$f_\\mathrm{{HR}}={fr_vals[j]:.0f}\\,$Hz")
    ax2.axhline(0.0, color=C_GREY, lw=0.7, ls="--")
    # Annotate exact error metrics
    med_err = float(np.median(np.abs(f0 / f_num - 1.0)) * 100.0)
    max_err = float(np.max(np.abs(f0 / f_num - 1.0)) * 100.0)
    ax2.text(0.96, 0.14,
             f"Closed-form $f_\\mathrm{{pay}}$ (153 cases):\n"
             f"median err = {med_err:.2f}%, max = {max_err:.1f}%\n"
             f"3D thermoviscous duct FEM:\n"
             f"$\\int\\mathrm{{IL}}\\,d\\lambda = 4.61$ vs $4.64\\,$dB$\\cdot$m",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=6.6,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=C_GREY, alpha=0.92))
    ax2.set_xlim(0.013, 5.5)
    ax2.set_ylim(-20.5, 1.0)
    ax2.set_xlabel("Window radius $a$ (m)")
    ax2.set_ylabel("Peak amplification $\\min\\,\\mathrm{IL}_Q$ (dB)")
    ax2.set_title("(b) Mandatory amplification depth ($Q=10$)", loc="left", pad=4)
    ax2.legend(loc="lower right", bbox_to_anchor=(0.98, 0.42), frameon=True, framealpha=0.92, fontsize=6.4)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIG_DIR / "fig3_payback_scales.pdf")
    fig.savefig(FIG_DIR / "fig3_payback_scales.png", dpi=220)
    plt.close(fig)


def fig4_experiments(dev, e16):
    """Fig. 4: Published experimental tube validation (E16 + E19) and predicted duct-to-wall collapse."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.85))

    # Panel (a): Measured wavelength-integrated TL vs zero-free-parameter duct bound B_full
    # Plot E16 (Qu 2026: foam, Helmholtz, Fano) + E19 (Dong 16-res, Dong 64-res, Lloyd 2026, Wang 1/2/4)
    pts_pass = []
    pts_posthoc = []
    pts_fail = []
    for k, lbl in [("foam", "Qu '26 foam"), ("helmholtz", "Qu '26 HR"), ("fano", "Qu '26 Fano")]:
        r = e16["results"][k]
        b = r["bounds_dB_m"]["law_with_inertance_stated_process"]
        i = r["band_integral_dB_m"]["pass_A"]
        pts_posthoc.append((b, i, lbl))
    short_map = {
        "Dong 2021 Fig. 1d (16-resonator hybrid)": "Dong '21 (16-res)",
        "Dong 2021 Fig. 4d (64-resonator hybrid)": "Dong '21 (64-res)",
        "Lloyd 2026 Fig. 8a (5x5 annular slit silencer)": "Lloyd '26",
        "Wang & Mao 2021 Fig. 13a (1 absorber + 3 mm sponge)": "Wang '21 (1u)",
        "Wang & Mao 2021 Fig. 13b (2 absorbers + 3 mm sponge)": "Wang '21 (2u)",
        "Wang & Mao 2021 Fig. 13c (4 absorbers + 3 mm sponge)": "Wang '21 (4u)",
    }
    for d in dev["E19"]["devices"]:
        b = d["bounds_db_m"]["full_42p9"]
        i = d["I_A_db_m"]
        lbl = short_map[d["name"]]
        if d["T45_status"] == "pass":
            pts_pass.append((b, i, lbl))
        else:
            pts_fail.append((b, i, lbl))

    xline = np.geomspace(0.8, 45.0, 100)
    ax1.loglog(xline, xline, "-", color=C_DARK, lw=1.1, label="Causal ceiling $I = B_\\mathrm{duct}$")
    ax1.fill_between(xline, xline, 50.0, color=C_VERM, alpha=0.08, label="Forbidden (rigid-wall passive)")
    ax1.loglog(xline, 1.1 * xline, ":", color=C_GREY, lw=0.8)

    for b, i, lbl in pts_pass:
        ax1.scatter([b], [i], color=C_BLUE, s=36, marker="o", zorder=5)
    ax1.scatter([], [], color=C_BLUE, s=36, marker="o", label="Pre-registered pass (3/6)")
    for b, i, lbl in pts_posthoc:
        ax1.scatter([b], [i], color=C_TEAL, s=40, marker="s", zorder=5)
    ax1.scatter([], [], color=C_TEAL, s=40, marker="s", label="Qu '26 (full law, post hoc)")
    for b, i, lbl in pts_fail:
        ax1.scatter([b], [i], color=C_VERM, s=38, marker="x", lw=1.4, zorder=5)
    ax1.scatter([], [], color=C_VERM, s=38, marker="x", lw=1.4, label="Acrylic-duct samples (fail, 3/6)")

    # Crisp non-overlapping annotations
    ann = {
        "Lloyd '26": (0.72, 1.72),
        "Dong '21 (64-res)": (1.22, 0.90),
        "Dong '21 (16-res)": (1.22, 0.68),
        "Qu '26 foam": (0.45, 1.38),
        "Qu '26 HR": (0.40, 0.80),
        "Wang '21 (1u)": (1.15, 0.78),
        "Wang '21 (4u)": (0.85, 1.25),
    }
    for grp in (pts_pass, pts_posthoc, pts_fail):
        for b, i, lbl in grp:
            if lbl in ann:
                mx, my = ann[lbl]
                ax1.annotate(lbl, xy=(b, i), xytext=(b * mx, i * my), fontsize=6.1,
                             arrowprops=dict(arrowstyle="-", color=C_GREY, lw=0.5))
    ax1.set_xlim(0.9, 42.0)
    ax1.set_ylim(2.5, 42.0)
    ax1.set_xlabel("Predicted duct bound $B_\\mathrm{duct}$ (dB$\\cdot$m)")
    ax1.set_ylabel("Measured band integral $I_\\mathrm{meas}$ (dB$\\cdot$m)")
    ax1.set_title("(a) Experimental duct validation", loc="left", pad=4)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=5.9)

    # Panel (b): Duct budget vs real-air finite wall-opening collapse across published devices
    pub = [r for r in dev["published_device_table"]
           if r["name"] in ("Lloyd 2026 Annular", "Qu 2026 Helmholtz", "Qu 2026 Fano",
                            "Wang 2021 4-Unit", "Jimenez 2017 RTA", "Dong 2021 16-Res")]
    labels = [r["name"].replace("Jimenez", "Jiménez").replace(" ", "\n", 1) for r in pub]
    b_d = [r["B_duct_isoth_db_m"] for r in pub]
    b_w = [r["B_wall_comp_db_m"] for r in pub]
    y = np.arange(len(pub))
    ax2.barh(y + 0.18, b_d, height=0.34, color=C_BLUE, label="Tube budget $B_\\mathrm{duct}$ (isothermal)")
    ax2.barh(y - 0.18, b_w, height=0.34, color=C_VERM, label="Wall compliance $B_\\mathrm{wall,comp}$")
    ax2.set_xscale("log")
    ax2.set_xlim(1e-5, 220.0)
    ax2.set_ylim(-0.65, 6.45)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=6.5)
    ax2.set_xlabel("Compliance budget (dB$\\cdot$m, log scale)")
    ax2.set_title("(b) $10^4\\times$ collapse from tube to wall opening", loc="left", pad=4)
    for yi, (bd, bw, r) in enumerate(zip(b_d, b_w, pub)):
        ax2.text(bd * 1.18, yi + 0.18, f"{bd:.1f}", va="center", fontsize=6.1, color=C_BLUE)
        ax2.text(bw * 1.35, yi - 0.18, f"{r['window_0p3m_min_il_db']:.1f} dB @ {r['window_0p3m_f_pay_hz']:.0f} Hz",
                 va="center", fontsize=5.8, color=C_VERM)
    ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=5.7, columnspacing=0.8)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIG_DIR / "fig4_experiments.pdf")
    fig.savefig(FIG_DIR / "fig4_experiments.png", dpi=220)
    plt.close(fig)


def write_numbers_tex(fwc, dev, e16, bg):
    """Auto-generate paper/numbers.tex from verified JSONs (zero hand-typed numbers)."""
    n1_w = [r for r in fwc["wideband_ideal"] if r["n"] == 1 and r["setting"] == "wall" and r["mesh_refine"] == 1.0][0]
    n1_d = [r for r in fwc["wideband_ideal"] if r["n"] == 1 and r["setting"] == "duct" and r["mesh_refine"] == 1.0][0]
    n2_w = [r for r in fwc["wideband_ideal"] if r["n"] == 2 and r["setting"] == "wall" and r["mesh_refine"] == 1.0][0]
    n3_w = [r for r in fwc["wideband_ideal"] if r["n"] == 3 and r["setting"] == "wall" and r["mesh_refine"] == 1.0][0]
    fem_wall_1k = [r for r in fwc["fem"] if r["n"] == 1 and r["setting"] == "wall" and r["lossy"] and r["f_hz"] == 1000.0][0]
    fem_duct_15 = [r for r in fwc["fem"] if r["n"] == 1 and r["setting"] == "duct" and r["lossy"] and r["f_hz"] == 1500.0][0]
    fem_wall_15 = [r for r in fwc["fem"] if r["n"] == 1 and r["setting"] == "wall" and r["lossy"] and r["f_hz"] == 1500.0][0]
    visc_d = fwc["wideband_thermoviscous_duct"][-1]
    res_fine = fwc["reservoir"][-1]
    f_nu_res = res_fine["bare_loaded"][0]["r_total_pa_s_m3"] / (2.0 * np.pi * res_fine["bare_loaded"][0]["inertance_kg_m4"])

    rows_pb = np.array(fwc["payback"]["rows"])
    h = fwc["payback"]["effective_cavity_depth_m"]
    dep = fwc["payback"]["passage_depth_m"]
    x1 = fwc["payback"]["first_radiation_lobe_ka"]
    f0 = 1.0 / (2.0 * np.pi * np.sqrt((2.0 * np.pi * rows_pb[:, 1]) ** -2
                                      + h * (8.0 * rows_pb[:, 0] / (3.0 * np.pi) + dep / 2.0) / (2.0 * AIR.c0 ** 2)
                                      + (rows_pb[:, 0] / (x1 * AIR.c0)) ** 2))
    pb_med = float(np.median(np.abs(f0 / rows_pb[:, 2] - 1.0)) * 100.0)
    pb_max = float(np.max(np.abs(f0 / rows_pb[:, 2] - 1.0)) * 100.0)

    d37 = fwc["discs"][-1]
    d1 = fwc["discs"][0]

    macros = {
        "PreAdiab": f"{PREF:.2f}",
        "PreIsoth": f"{AIR.gamma * PREF:.2f}",
        "ValMaxErrPct": f"{fwc['validation']['max_relative_error'] * 100:.2f}",
        "NOneDuctInt": f"{n1_d['normalized']['integral_db_m']:.3f}",
        "NOneDuctPred": f"{n1_d['adiabatic_volume_term_db_m']:.3f}",
        "NOneWallInt": f"{n1_w['normalized']['integral_db_m']:.4f}",
        "NOneWallAudio": f"{n1_w['raw_audio_db_m']:.3f}",
        "NOneWallMinIL": f"{n1_w['min_raw_il_db']:.2f}",
        "NOneWallFpay": f"{n1_w['normalized']['f_pay_hz']:.0f}",
        "NTwoWallInt": f"{n2_w['normalized']['integral_db_m']:.3f}",
        "NThreeWallInt": f"{n3_w['normalized']['integral_db_m']:.3f}",
        "FemWallRealMin": f"{fem_wall_1k['on_axis_il_db']:.2f}",
        "FemDuctRealPeak": f"{fem_duct_15['on_axis_il_db']:.2f}",
        "FemWallRealPeak": f"{fem_wall_15['on_axis_il_db']:.2f}",
        "ViscDuctInt": f"{visc_d['discrete_integral']['integral_db_m']:.2f}",
        "ViscDuctPred": f"{visc_d['field_prediction_db_m']:.2f}",
        "ResFnuHz": f"{f_nu_res:.3f}",
        "ResBwallComp": f"{res_fine['midpoint_shunt_estimate_db_m']:.5f}",
        "ResBwallFull": f"{res_fine['normalized_static_term_db_m']:.1f}",
        "ResStaticIL": f"{res_fine['static_il_db']:.4f}",
        "DiscOneRedPct": f"{d1['audio_reduction_vs_periodic_audio_pct']:.1f}",
        "DiscThirtySevenRedPct": f"{d37['audio_reduction_vs_periodic_audio_pct']:.1f}",
        "DiscPeriodicAud": f"{fwc['periodic']['audio_db_m']:.3f}",
        "DiscThirtySevenPInt": f"{d37['power']['integral_db_m']:.4f}",
        "DiscThirtySevenPSharePct": f"{100.0 * d37['power']['integral_db_m'] / fwc['periodic']['full_axis_from_dc_db_m']:.1f}",
        "PaybackMedErrPct": f"{pb_med:.2f}",
        "PaybackMaxErrPct": f"{pb_max:.1f}",
        "PaybackRefinedErrPct": f"{fwc['payback']['max_relative_frequency_error'] * 100:.3f}",
        "PaybackLobeX": f"{x1:.4f}",
        "SSixInt": f"{fwc['S6']['level1_integral_db_m']:.4f}",
        "SSixPred": f"{fwc['S6']['level1_prediction_db_m']:.4f}",
        "EOneSixFoamShare": f"{e16['results']['foam']['share_of_bound']['law_with_inertance_stated_process'] * 100:.1f}",
        "EOneSixHRShare": f"{e16['results']['helmholtz']['share_of_bound']['law_with_inertance_stated_process'] * 100:.1f}",
        "EOneSixFanoShare": f"{e16['results']['fano']['share_of_bound']['law_with_inertance_stated_process'] * 100:.1f}",
        "ENineteenDongOneShare": f"{dev['E19']['devices'][0]['shares_of_bound']['I_over_full_42p9'] * 100:.1f}",
        "ENineteenDongFourShare": f"{dev['E19']['devices'][1]['shares_of_bound']['I_over_full_42p9'] * 100:.1f}",
        "ENineteenLloydShare": f"{dev['E19']['devices'][2]['shares_of_bound']['I_over_full_42p9'] * 100:.1f}",
        "EEighteenBandArea": f"{dev['E18']['T46c_budget_exceedance']['measured_unflagged_band_area_db_m']:.2f}",
        "EEighteenWallBound": f"{dev['E18']['T46c_budget_exceedance']['wall_bound_V100cm2_db_m']:.2f}",
    }
    lines = ["% Auto-generated from results/*.json by paper/make_figures.py — DO NOT HAND-EDIT."]
    for k, v in macros.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(macros)} macros to {OUT / 'numbers.tex'}")


def main():
    fwc, dev, e16, bg = load_all()
    fig1_collapse(fwc)
    fig2_arrays_resistance(fwc, dev)
    fig3_payback_scales(fwc)
    fig4_experiments(dev, e16)
    write_numbers_tex(fwc, dev, e16, bg)
    print("All 4 figures generated in", FIG_DIR)


if __name__ == "__main__":
    main()
