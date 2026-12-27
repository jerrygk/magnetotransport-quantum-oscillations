"""The NdAlGe numbers: published values with their sources, and readers of the digitised figures in data/.

All figure data come from the arXiv version of Kikugawa, Uji and Terashima, Phys. Rev. B 109, 035143
(2024), arXiv:2312.00222v2, released under CC0 1.0. They were read by tools/digitise_ndalge.py.
"""
from pathlib import Path

import numpy as np

from .demagnetisation import detect_jumps, fit_branch

DATA = Path(__file__).resolve().parent.parent / "data"

# Published numbers, each with where it is printed.
PUBLISHED = {
    "bar_mm": ((3.4, 0.5, 0.4), "PRB 109, 035143, Sec. II: typical size along [100], [010], [001]; H || [001], current || [100]"),
    "a_nm": (0.42245, "Inorganics 11, 20 (2023), Sec. 3.1: a = 0.42245(13) nm (CC BY 4.0)"),
    "c_nm": (1.4576, "Inorganics 11, 20 (2023), Sec. 3.1: c = 1.4576(6) nm, space group I4_1md"),
    "nd_per_cell": (4, "I4_1md (LaPtSi type) cell with Nd on the 4a site; checked below against the PRB's 0.043 T"),
    "jumps_40mK_T": ((0.07, 0.22, 0.36), "PRB Sec. III: jumps on the up sweep at 40 mK"),
    "plateaus_40mK_uohm_cm": ((1.1, 1.8, 2.5, 2.7), "PRB Sec. III: plateaus at 40 mK, and 2.7 above 0.5 T"),
    "R0_cm3_per_C": (1.28e-3, "PRB Fig. 1 caption: slope of rho_yx above 1 T"),
    "M_first_plateau_T": (0.043, "PRB Sec. IV: 'For the first plateau, where M = 0.043 T'"),
}


def read_csv(name):
    """Read one of the digitised files in data/ (comment lines start with #) as a structured array."""
    lines = (DATA / name).read_text().splitlines()
    skip = next(i for i, line in enumerate(lines) if not line.startswith("#"))
    return np.genfromtxt(DATA / name, delimiter=",", names=True, dtype=None, encoding="utf-8", skip_header=skip)


def torque_branches(table=None):
    """Up-sweep reversing branches of Fig. 6, one per temperature and sweep direction.

    The down sweep is mirrored (B -> -B, tau -> -tau) to look like an up sweep. Each branch runs from
    just above zero field (the spike at B = 0, where tau/H is undefined, is dropped) out to 1 T, and
    tau/(mu0 H) is divided by its mean modulus above 0.6 T, so that it reads as m = M/Ms.

    Returns {(T, sign): (B, m, saturation)}.
    """
    t = read_csv("ndalge_fig6_torque.csv") if table is None else table
    out = {}
    for T in np.unique(t["T_K"]):
        sel = t[t["T_K"] == T]
        paths = [sel[sel["path"] == p] for p in np.unique(sel["path"])]
        sat = np.mean(np.abs(sel["tau_over_B"][np.abs(sel["B_T"]) > 0.6]))
        for sgn in (1, -1):
            start = [p for p in paths if len(p) > 50 and abs(p["B_T"][0]) < 0.03 and sgn * p["B_T"][-1] > 0.3]
            B, y = sgn * start[0]["B_T"], sgn * start[0]["tau_over_B"]
            nxt = [p for p in paths if len(p) > 50 and abs(sgn * p["B_T"][0] - B[-1]) < 0.002 and sgn * p["B_T"][-1] > 0.9]
            if nxt:
                B, y = np.r_[B, sgn * nxt[0]["B_T"]], np.r_[y, sgn * nxt[0]["tau_over_B"]]
            keep = B > 0.012
            out[(float(T), sgn)] = (B[keep], y[keep] / sat, sat)
    return out


def torque_steps(B, m, min_jump=0.3):
    """The two large jumps and the final step of one low-temperature torque branch.

    Returns dict with the onset fields b1, b2 of the two large jumps, the field b3 where the final
    approach to saturation starts (m first exceeds the second plateau by 0.02), and the plateau values
    m0 (before the first jump), m1 and m2.
    """
    big = [j for j in detect_jumps(B, m) if j[3] - j[1] > min_jump]
    if len(big) < 2:
        raise ValueError("fewer than two large jumps on this branch")
    (b1, _, e1, _), (b2, _, e2, _) = big[:2]
    m0 = np.median(m[(B > 0.015) & (B < b1 - 0.005)])
    m1 = np.median(m[(B > e1 + 0.005) & (B < b2 - 0.005)])
    m2 = np.median(m[(B > e2 + 0.005) & (B < e2 + 0.06)])
    b3 = B[np.flatnonzero((B > e2 + 0.02) & (m > m2 + 0.02))[0]]
    return dict(b1=b1, b2=b2, b3=b3, m0=m0, m1=m1, m2=m2)


def hall_branches(table=None):
    """Reversing branches of the Hall loops of Fig. 2, as reduced anomalous Hall resistivity r = rho_A / rho_s.

    rho_A = rho_yx - R0 mu0 H removes the ordinary Hall term with the published R0. The saturation
    rho_s is the median of the high-field points (|B| between 0.6 and 0.98 T) after the same subtraction,
    taken separately on each side and averaged. The down branch is mirrored onto the up branch.

    Returns {T: dict(up=(B, r), down=(B, r), rho_s=...)}.
    """
    t = read_csv("ndalge_fig2_hall.csv") if table is None else table
    r0 = PUBLISHED["R0_cm3_per_C"][0] * 1e2               # cm^3/C -> microohm cm per T (1e-9 ohm m/T = 0.1 microohm cm/T)
    out = {}
    for T in np.unique(t["T_K"]):
        sel = t[t["T_K"] == T]
        hi = sel[sel["branch"] == "high"]
        levels = []
        for sgn in (1, -1):
            y = sgn * (hi["rho_uohm_cm"] - r0 * hi["B_T"])[sgn * hi["B_T"] > 0]
            y = y[y > 1.2]
            y = y[np.abs(y - np.median(y)) < 0.4]
            levels.append(np.median(y))
        rho_s = float(np.mean(levels))
        res = dict(rho_s=rho_s)
        for name, sgn in (("up", 1), ("down", -1)):
            b = sel[sel["branch"] == name]
            res[name] = (sgn * b["B_T"], sgn * (b["rho_uohm_cm"] - r0 * b["B_T"]) / rho_s)
        out[float(T)] = res
    return out


def field_at_level(B, r, level, half=0.06):
    """Median field of the branch points whose r lies within +-half of level (NaN if fewer than 3)."""
    s = np.abs(np.asarray(r) - level) < half
    return float(np.median(np.asarray(B)[s])) if s.sum() >= 3 else np.nan


def level_width(B, r, level, half=0.06):
    """Reversal width estimated between the levels -level and +level: [B(+l) - B(-l)] / l.

    B at each level is the median of the branch points within +-half of it, which keeps a stray point
    from a crossing curve from moving the answer. For a straight branch this equals the full width
    2 dB/dr at any level.
    """
    return (field_at_level(B, r, level, half) - field_at_level(B, r, -level, half)) / level


def magnetisation_up(table=None):
    """Fig. 5(a) up sweep at 0.39 K: (B, M in muB), the saturated moment and the first-plateau moment."""
    t = read_csv("ndalge_fig5a_magnetisation.csv") if table is None else table
    B, M = t["B_T"], t["M_muB"]
    ms = 0.5 * (np.median(M[B > 0.35]) - np.median(M[B < 0.02]))
    plateau = np.median(M[(B > 0.06) & (B < 0.17)])
    return B, M, float(ms), float(plateau)


def slope_estimate(B, m, window=0.6):
    """N mu0 Ms (the field per unit of m) from a straight-line fit of a smooth branch, with its error."""
    f = fit_branch(B, m, window)
    return f["slope"], f["slope_err"]
