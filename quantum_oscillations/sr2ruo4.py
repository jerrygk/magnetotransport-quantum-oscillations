"""Published Fermi-surface and lattice numbers of Sr2RuO4, and the relations that turn them into carrier counts,
a Sommerfeld coefficient and a residual resistivity."""
import numpy as np

from .constants import E, H_PLANCK, HBAR, KB, ME

# %% lattice
N_A = 6.02214076e23
A_SRO, C_SRO = 3.86358e-10, 12.7155e-10           # m, Huang et al. (1994), COD entry 1008660
K00 = {"alpha": 304.7e7, "beta": 623e7, "gamma": 754e7}   # m^-1, Bergemann et al. (2000), Table I


def onsager_frequency(k):
    # dHvA frequency (T) of a circular cross-section of radius k (m^-1)
    return HBAR * k**2 / (2 * E)


def carriers_per_ru(k, a):
    # carriers per Ru, spin included, in a circle of radius k in the square zone of a layer of lattice parameter a
    if a <= 0:
        raise ValueError("the lattice parameter must be positive")
    return 2 * np.pi * k**2 / (2 * np.pi / a) ** 2

# %% sommerfeld
def sommerfeld_per_me(a):
    # Sommerfeld coefficient, mJ/(mol K^2), of one two-dimensional sheet of mass m_e per layer of lattice parameter a
    if a <= 0:
        raise ValueError("the lattice parameter must be positive")
    return np.pi * N_A * KB**2 * a**2 * ME / (3 * HBAR**2) * 1e3

# %% resistivity
def isotropic_rho0(ell, k_sum, c):
    # residual resistivity (microohm cm) with the same mean free path ell on every sheet and layers c/2 apart
    if ell <= 0:
        raise ValueError("the mean free path must be positive")
    return H_PLANCK / E**2 * (c / 2) / (ell * k_sum) * 1e8
