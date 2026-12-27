"""Exact cross-sections of a warped Fermi cylinder cut by a tilted plane, and the first-order Bessel formula."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import jv

from .sr2ruo4 import C_SRO

# %% beta
K_BETA = dict(k00=623e7, k01=3.9e7, k41=-1.9e7)       # m^-1, Bergemann et al. (2000), Table I

# %% slice
MAX_TILT = np.radians(80)   # beyond this the orbit runs through hundreds of layer periods and the slicing is not trusted
AREA_RTOL = 1e-5            # largest relative change of the area allowed when every other azimuth is dropped


def k_fermi(phi, kz, w, c=C_SRO):
    kappa = c * kz / 2
    return w["k00"] + w.get("k40", 0.0) * np.cos(4 * phi) + (w["k01"] + w["k41"] * np.cos(4 * phi)) * np.cos(kappa)


def slice_area(theta, phi_b, kappa0, w, n=4000, c=C_SRO):
    # exact area of the orbit in the plane through kz0 = 2 kappa0 / c perpendicular to the field direction
    if not 0 <= theta < np.pi / 2:
        raise ValueError("the tilt from c must lie between 0 and 90 degrees, where the orbit is closed")
    if theta > MAX_TILT:
        raise ValueError(f"tilt beyond the stated limit of {np.degrees(MAX_TILT):.0f} degrees of the slicing integral")
    nhat = np.array([np.sin(theta) * np.cos(phi_b), np.sin(theta) * np.sin(phi_b), np.cos(theta)])
    kz0 = 2 * kappa0 / c
    phi = np.linspace(0, 2 * np.pi, n, endpoint=False)
    proj = np.cos(phi) * nhat[0] + np.sin(phi) * nhat[1]
    kz = np.full(n, kz0)
    for _ in range(50):                                # Newton for the height where each azimuth meets the plane
        g = k_fermi(phi, kz, w, c) * proj + (kz - kz0) * nhat[2]
        dg = -(w["k01"] + w["k41"] * np.cos(4 * phi)) * np.sin(c * kz / 2) * c / 2 * proj + nhat[2]
        step = g / dg
        kz -= step
        if np.abs(step).max() < 1e-6:
            break
    if not np.abs(step).max() < 1e-3:                  # m^-1; the 1e-6 above is at the rounding level of kz
        raise ValueError("Newton iteration for the orbit did not converge")
    r = k_fermi(phi, kz, w, c)
    pts = np.stack([r * np.cos(phi), r * np.sin(phi), kz - kz0], axis=1)
    area, half = (0.5 * abs((np.cross(p, np.roll(p, -1, axis=0)) @ nhat).sum()) for p in (pts, pts[::2]))
    if not abs(half / area - 1) < AREA_RTOL:
        raise ValueError(f"slicing integral not converged with n = {n} azimuths")
    return area


def bessel_areas(theta, phi_b, w, c=C_SRO):
    x = c * w["k00"] / 2 * np.tan(theta)
    warp = w["k01"] * jv(0, x) + w["k41"] * np.cos(4 * phi_b) * jv(4, x)
    return [2 * np.pi * w["k00"] / np.cos(theta) * (w["k00"] / 2 + s * warp) for s in (1, -1)]

# %% orbits
def yamaji_angle(w, phi_b, lo=np.radians(20), hi=np.radians(40), c=C_SRO):
    """Tilt (rad) between lo and hi at which the two extremal orbits (kappa = 0 and pi) have equal area."""
    split = lambda th: slice_area(th, phi_b, 0.0, w, c=c) - slice_area(th, phi_b, np.pi, w, c=c)
    return brentq(split, lo, hi)


def extremal_phase(theta, phi_b, kappa0, w, dk=0.05):
    # stationary-phase offset of the orbit through kappa0: -pi/4 if its area is a maximum along the cylinder, +pi/4 if a minimum
    curvature = slice_area(theta, phi_b, kappa0 + dk, w) + slice_area(theta, phi_b, kappa0 - dk, w) - 2 * slice_area(theta, phi_b, kappa0, w)
    return np.pi / 4 if curvature > 0 else -np.pi / 4


def two_orbits(inv_b, f_a, phase_a, f_b, phase_b):
    # complex oscillation of two orbits of equal amplitude against 1/B, its imaginary part is the signal
    return np.exp(1j * (2 * np.pi * f_a * inv_b + phase_a)) + np.exp(1j * (2 * np.pi * f_b * inv_b + phase_b))


def cylinder_sum(inv_b, freqs):
    # equal-weight sum over slices at equally spaced heights kappa, with frequencies freqs (T)
    return np.exp(2j * np.pi * np.asarray(freqs)[:, None] * inv_b).mean(axis=0)


def nodes(x, z):
    # the points of x where |z| has a local minimum, the beat nodes
    a = np.abs(z)
    return x[np.flatnonzero((a[1:-1] < a[:-2]) & (a[1:-1] < a[2:])) + 1]
