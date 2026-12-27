"""Synthetic Hall and magnetoresistance sweeps of a hysteretic magnet, with NdAlGe-like parameters."""
import numpy as np

# %% model
R0_TRUE = 1.28e-3            # cm^3/C
RHO_AH_TRUE = 2.7            # microohm cm
RHO0, BETA, BUTTERFLY = 91.0, 4e-4, 0.004
BC, WIDTH = 0.07, 0.03       # tesla
ALPHA, OFFSET, NOISE = 0.04, 0.8, 0.01


def m_branch(B, sweep, bc=BC, width=WIDTH):
    # normalised magnetisation on the up (+1) or down (-1) sweep: the loop is shifted by the coercive field
    if sweep not in (1, -1):
        raise ValueError("sweep must be +1 (up) or -1 (down)")
    return np.tanh((B - sweep * bc) / width)


def rho_true(B, sweep, r0=R0_TRUE, rho_ah=RHO_AH_TRUE, rho0=RHO0, beta=BETA, butterfly=BUTTERFLY):
    m = m_branch(B, sweep)
    rho_yx = r0 * 1e-6 * B * 1e8 + rho_ah * m                    # R0 [cm^3/C] * B [T]: 1e-6 m^3 * 1e8 -> microohm cm
    walls = 1 - m**2                                              # domain walls only while the moment reverses
    rho_xx = rho0 * (1 + beta * B**2 + butterfly * walls)
    return rho_xx, rho_yx


def measure(B, sweep, rng, alpha=ALPHA, offset=OFFSET, noise=NOISE):
    rho_xx, rho_yx = rho_true(B, sweep)
    meas_xx = rho_xx + rng.normal(0, noise, B.size)
    meas_yx = rho_yx + alpha * rho_xx + offset + rng.normal(0, noise, B.size)
    return meas_xx, meas_yx

# %% grid
def on_grid(B_sweep, values, grid):
    # interpolate a sweep onto a common, increasing field grid
    order = np.argsort(B_sweep)
    return np.interp(grid, B_sweep[order], values[order])

def pair_branches(B_up, xx_up, yx_up, B_down, xx_down, yx_down, grid):
    """Symmetrise a hysteretic pair of sweeps across branches on a grid symmetric about zero field.

    Returns a dict with rho_yx_up, rho_xx_up, rho_yx_down (up sweep at +B paired with down sweep at -B) and
    naive_up, the antisymmetrisation of the up sweep on its own. Raises if the grid is not symmetric.
    """
    if not np.allclose(grid, -grid[::-1], rtol=0, atol=1e-9):
        raise ValueError("the field grid must be symmetric about zero")
    up_yx, dn_yx = on_grid(B_up, yx_up, grid), on_grid(B_down, yx_down, grid)
    up_xx, dn_xx = on_grid(B_up, xx_up, grid), on_grid(B_down, xx_down, grid)
    return dict(rho_yx_up=0.5 * (up_yx - dn_yx[::-1]), rho_xx_up=0.5 * (up_xx + dn_xx[::-1]),
                rho_yx_down=0.5 * (dn_yx - up_yx[::-1]), naive_up=0.5 * (up_yx - up_yx[::-1]))


def ohe_fit(grid, rho_yx, b_min=2.0):
    """Straight-line fit of rho_yx (microohm cm) above b_min (T), where the magnetisation is saturated.

    Returns (slope, intercept, cov): slope in microohm cm / T, intercept rho_AH in microohm cm, and the
    covariance matrix of the two from np.polyfit.
    """
    high = grid > b_min
    (slope, intercept), cov = np.polyfit(grid[high], rho_yx[high], 1, cov=True)
    return slope, intercept, cov
