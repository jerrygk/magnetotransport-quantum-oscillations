"""Demagnetising fields of rectangular crystals and the magnetisation staircase they shape.

A uniformly magnetised body carries a magnetic surface charge sigma_m = M . n on its faces.
Inside the body that charge produces the demagnetising field H_d, and for a field applied
along a principal axis its volume average is H_d = -N M, where N is the (magnetometric)
demagnetising factor. The field that the moments feel is the internal field

    mu0 H_int = B_a - N mu0 M,

where B_a = mu0 H_a is the applied field. Every function here takes its parameters
explicitly and returns plain numbers or NumPy arrays.
"""
import numpy as np

MU0 = 4e-7 * np.pi          # vacuum permeability, T m / A
MU_B = 9.2740100783e-24     # Bohr magneton, J / T (CODATA 2018)


def prism_demag_factor(a, b, c):
    """Magnetometric demagnetising factor of a rectangular prism, field along c.

    Closed form of A. Aharoni, J. Appl. Phys. 83, 3432 (1998), Eq. (1).

    Parameters
    ----------
    a, b, c : float
        Full edge lengths of the prism (any common unit). The field and the
        magnetisation point along the edge of length c.

    Returns
    -------
    float
        N_c, between 0 and 1. The three factors of one prism add up to 1.
    """
    # Aharoni writes the formula in half-edges, the prism occupying |x|<a, |y|<b, |z|<c.
    a, b, c = 0.5 * float(a), 0.5 * float(b), 0.5 * float(c)
    if min(a, b, c) <= 0:
        raise ValueError("edge lengths must be positive")
    r = np.sqrt(a * a + b * b + c * c)
    ab, bc, ac = np.hypot(a, b), np.hypot(b, c), np.hypot(a, c)
    s = (b * b - c * c) / (2 * b * c) * np.log((r - a) / (r + a))
    s += (a * a - c * c) / (2 * a * c) * np.log((r - b) / (r + b))
    s += b / (2 * c) * np.log((ab + a) / (ab - a))
    s += a / (2 * c) * np.log((ab + b) / (ab - b))
    s += c / (2 * a) * np.log((bc - b) / (bc + b))
    s += c / (2 * b) * np.log((ac - a) / (ac + a))
    s += 2 * np.arctan(a * b / (c * r))
    s += (a ** 3 + b ** 3 - 2 * c ** 3) / (3 * a * b * c)
    s += (a * a + b * b - 2 * c * c) / (3 * a * b * c) * r
    s += c / (a * b) * (ac + bc)
    s -= (ab ** 3 + bc ** 3 + ac ** 3) / (3 * a * b * c)
    return float(s / np.pi)


def prism_demag_factors(a, b, c):
    """The three demagnetising factors (N_a, N_b, N_c) of a prism with full edges a, b, c."""
    return (prism_demag_factor(b, c, a), prism_demag_factor(c, a, b), prism_demag_factor(a, b, c))


def _face_solid_angle(x, y, h, a, b):
    """Solid angle of the rectangle |x'|<a/2, |y'|<b/2 seen from a point at (x, y), height h above it.

    Uses the corner sum Omega = sum over corners of +-atan(X Y / (h R)), valid for h != 0.
    """
    om = 0.0
    for sx in (1, -1):
        for sy in (1, -1):
            X, Y = sx * a / 2 - x, sy * b / 2 - y
            R = np.sqrt(X * X + Y * Y + h * h)
            om = om + sx * sy * np.arctan(X * Y / (h * R))
    return om


def local_demag_factor(x, y, z, a, b, c):
    """Local demagnetising factor -H_z / M at a point inside a uniformly magnetised prism.

    The faces z = +c/2 and z = -c/2 carry surface charge +M and -M. A uniformly charged
    sheet gives a field component normal to it equal to (charge / 4 pi) times its solid angle,
    and both faces push H_z the same way inside, opposite to M. Therefore
    N_local = (Omega_top + Omega_bottom) / (4 pi).
    """
    top = _face_solid_angle(x, y, c / 2 - z, a, b)
    bot = _face_solid_angle(x, y, c / 2 + z, a, b)
    return (np.abs(top) + np.abs(bot)) / (4 * np.pi)


def volume_average_demag_factor(a, b, c, n=24):
    """Volume average of the local factor by Gauss-Legendre quadrature (an independent check of Aharoni)."""
    t, w = np.polynomial.legendre.leggauss(n)
    X, Y, Z = np.meshgrid(t * a / 2, t * b / 2, t * c / 2, indexing="ij")
    W = w[:, None, None] * w[None, :, None] * w[None, None, :]
    return float((W * local_demag_factor(X, Y, Z, a, b, c)).sum() / 8.0)


def number_density(a_nm, c_nm, z_per_cell):
    """Number of magnetic ions per m^3 in a tetragonal cell a x a x c (nm) holding z_per_cell ions."""
    return z_per_cell / ((a_nm * 1e-9) ** 2 * (c_nm * 1e-9))


def mu0_magnetisation(moment_muB, a_nm, c_nm, z_per_cell):
    """mu0 M in tesla for a moment (Bohr magnetons per ion) on a tetragonal lattice."""
    return MU0 * number_density(a_nm, c_nm, z_per_cell) * moment_muB * MU_B


def internal_field(b_applied, m, n_factor, mu0_ms):
    """Internal field mu0 H_int = B_a - N mu0 Ms m, with m = M / Ms the reduced magnetisation."""
    return np.asarray(b_applied) - n_factor * mu0_ms * np.asarray(m)


def sheared_width(n_factor, mu0_ms):
    """Applied-field width 2 N mu0 Ms over which a branch reverses when the internal field is pinned.

    If the moments reverse at one internal field H*, the branch follows B_a = H* + N mu0 Ms m
    from m = -1 to m = +1, a width of 2 N mu0 Ms. Any spread of the internal switching field
    adds to this, so it is the smallest width the shape allows.
    """
    return 2.0 * n_factor * mu0_ms


def fit_branch(b, m, m_window=0.75, sigma_b=None):
    """Weighted least-squares straight line B = B0 + s m through the reversing part of one branch.

    Parameters
    ----------
    b, m : arrays
        Applied field (T) and reduced magnetisation (or reduced anomalous Hall resistivity).
    m_window : float
        Only points with |m| < m_window enter, which keeps the rounded ends out.
    sigma_b : float or None
        Field error of each point (T). If None, it is estimated from the scatter.

    Returns
    -------
    dict with b0, slope, slope_err, b0_err, chi2_red, n, and width = 2 slope.
    """
    b, m = np.asarray(b, float), np.asarray(m, float)
    s = np.abs(m) < m_window
    x, y = m[s], b[s]
    if len(x) < 5:
        raise ValueError("too few points in the reversing window")
    A = np.c_[np.ones_like(x), x]
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    sig = np.std(res, ddof=2) if sigma_b is None else float(sigma_b)
    cov = sig ** 2 * np.linalg.inv(A.T @ A)
    chi2 = float((res ** 2).sum() / sig ** 2 / (len(x) - 2))
    return dict(b0=coef[0], slope=coef[1], b0_err=np.sqrt(cov[0, 0]), slope_err=np.sqrt(cov[1, 1]),
                width=2 * coef[1], width_err=2 * np.sqrt(cov[1, 1]), chi2_red=chi2, n=len(x))


def simulate_staircase(n_factor, mu0_ms, h_start, h_stop, m0=-1.0, max_jumps=20):
    """Staircase of an up sweep when avalanches start at one internal field and stop at another.

    A jump starts when the internal field B_a - k m reaches h_start (k = N mu0 Ms). During the
    jump B_a is fixed and the growing m lowers the internal field, and the jump stops when the
    internal field has fallen to h_stop. Each jump therefore adds dm = (h_start - h_stop) / k,
    capped at m = 1.

    Returns
    -------
    list of (b_jump, m_before, m_after)
    """
    k = n_factor * mu0_ms
    if h_start <= h_stop:
        raise ValueError("h_start must exceed h_stop")
    m, out = float(m0), []
    while m < 1.0 and len(out) < max_jumps:
        b = h_start + k * m
        m_new = min(1.0, (b - h_stop) / k)
        out.append((b, m, m_new))
        m = m_new
    return out


def onset_internal_fields(b_jumps, m_before, k):
    """Internal field at the onset of each jump, H_j = B_j - k m_before_j."""
    return np.asarray(b_jumps) - k * np.asarray(m_before)


def plateau_m_from_jump_fields(b_jumps, k, m0=-1.0):
    """Reduced magnetisation on each plateau if every jump starts at the same internal field.

    Equal onset fields B_j - k m_{j-1} = B_{j+1} - k m_j give m_j = m_{j-1} + (B_{j+1} - B_j) / k.
    The list returned has one value per gap between consecutive jumps.
    """
    b = np.asarray(b_jumps, float)
    return m0 + np.cumsum(np.diff(b)) / k


def detect_jumps(b, m, min_step=0.04, min_slope=15.0, merge_gap=3):
    """Find near-vertical jumps on a monotonic up-sweep branch.

    A jump is a run of consecutive segments rising faster than min_slope (1/T) by more than
    min_step in total. Returns a list of (b_onset, m_before, b_end, m_after).
    """
    b, m = np.asarray(b, float), np.asarray(m, float)
    db, dm = np.diff(b), np.diff(m)
    steep = (dm > 0.004) & (dm / np.maximum(db, 1e-6) > min_slope)
    idx = np.flatnonzero(steep)
    if len(idx) == 0:
        return []
    out = []
    for run in np.split(idx, np.flatnonzero(np.diff(idx) > merge_gap) + 1):
        i0, i1 = run[0], run[-1] + 1
        if m[i1] - m[i0] >= min_step:
            out.append((b[i0], m[i0], b[i1], m[i1]))
    return out
