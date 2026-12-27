"""Abrikosov-Gor'kov suppression of the superconducting transition temperature by pair-breaking scattering."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import digamma

# %% ag
RHO_C = 1.1                     # microohm cm, Kikugawa et al. (2004)


def ag_residual(t, rho0, tc0, rho_c=RHO_C):
    # ln(Tc0/T) - [psi(1/2 + rate/(2 pi T)) - psi(1/2)], which vanishes at T = Tc
    rate = np.pi / 2 * np.exp(-np.euler_gamma) * tc0 * rho0 / rho_c   # hbar / (2 tau k_B), in kelvin
    return np.log(tc0 / t) - (digamma(0.5 + rate / (2 * np.pi * t)) - digamma(0.5))


def tc_ag(rho0, tc0, rho_c=RHO_C):
    # Abrikosov-Gor'kov T_c (K) for a residual resistivity rho0, calibrated so that T_c = 0 at rho_c
    if tc0 <= 0 or rho_c <= 0:
        raise ValueError("tc0 and rho_c must be positive")
    if rho0 >= rho_c:
        return 0.0
    if rho0 <= 0:
        return tc0
    return brentq(ag_residual, 1e-9 * tc0, tc0, args=(rho0, tc0, rho_c))
