"""Tests of the package behind 02_transport_and_oscillation_methods.ipynb.

Each main result has a known-answer, limit or planted-value test and a failure case. The synthetic data
replay the notebook's single random generator (seed 13) in the notebook's order of draws.
"""
import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import j0, jn_zeros

from quantum_oscillations import hall, oscillations, pair_breaking, sr2ruo4, warping
from quantum_oscillations.constants import E, HBAR, KB, ME
from quantum_oscillations.oscillations import (LK, dingle_fit, dominant_frequency, fft_amplitude_at, lk_amplitude, lk_sweep,
                                             mass_fit, oscillatory_part, spectrum, to_inverse_field)
from quantum_oscillations.ppms import read_ppms
from quantum_oscillations.sr2ruo4 import A_SRO, C_SRO, K00, N_A
from quantum_oscillations.warping import K_BETA, bessel_areas, cylinder_sum, extremal_phase, nodes, slice_area, two_orbits, yamaji_angle

PHI_B = np.pi / 4                        # the [001] -> [110] rotation
TO_F = HBAR / (2 * np.pi * E)            # Onsager: F = hbar A / (2 pi e)
INV_B = np.linspace(0.0700, 0.0765, 6000)


# ---------------------------------------------------------------- replay of the notebook's synthetic data

def notebook_sweeps():
    """Sections 2, 4 and 5 of the notebook, with one generator drawn in the same order."""
    rng = np.random.default_rng(seed=13)
    B_up = np.linspace(-9, 9, 1801)
    B_down = B_up[::-1].copy()
    xx_up, yx_up = hall.measure(B_up, +1, rng)
    xx_dn, yx_dn = hall.measure(B_down, -1, rng)
    rng.normal(0, 0.01, 11)                                  # section 4 noise, eleven temperatures
    B_qo = np.linspace(3, 17.5, 6000)
    temps = [0.3, 1.5, 3, 4.5, 6, 8, 10, 12]
    sweeps = {Tk: lk_sweep(B_qo, Tk, rng, 150.0, 0.25, 2.0, hall.RHO0) for Tk in temps}
    return dict(B_up=B_up, B_down=B_down, xx_up=xx_up, yx_up=yx_up, xx_dn=xx_dn, yx_dn=yx_dn,
                B_qo=B_qo, temps=temps, sweeps=sweeps)


@pytest.fixture(scope="module")
def data():
    return notebook_sweeps()


# ---------------------------------------------------------------- 1. Hall symmetrisation of a hysteretic magnet

def test_hall_known_answer_noise_free():
    # with no noise the cross-branch pairs remove misalignment and offset exactly, and the single-sweep
    # formula is wrong at zero field by rho_AH tanh(B_c / w)
    rng = np.random.default_rng(0)
    grid = np.linspace(-9, 9, 3601)
    up_xx, up_yx = hall.measure(grid, +1, rng, noise=0.0)
    dn_xx, dn_yx = hall.measure(grid, -1, rng, noise=0.0)
    true_xx, true_yx = hall.rho_true(grid, +1)
    assert np.abs(0.5 * (up_yx - dn_yx[::-1]) - true_yx).max() < 1e-12
    assert np.abs(0.5 * (up_xx + dn_xx[::-1]) - true_xx).max() < 1e-12
    naive_at_zero = 0.5 * (up_yx - up_yx[::-1])[1800] - true_yx[1800]
    assert naive_at_zero == pytest.approx(hall.RHO_AH_TRUE * np.tanh(hall.BC / hall.WIDTH), rel=1e-12)


def test_hall_rejects_unknown_sweep():
    with pytest.raises(ValueError):
        hall.m_branch(np.zeros(3), 0)


def test_hall_planted_values_recovered(data):
    grid = np.linspace(-9, 9, 3601)
    pairs = hall.pair_branches(data["B_up"], data["xx_up"], data["yx_up"], data["B_down"], data["xx_dn"], data["yx_dn"], grid)
    true_xx, true_yx = hall.rho_true(grid, +1)
    assert np.abs(pairs["rho_yx_up"] - true_yx).max() < 5 * hall.NOISE          # interpolation and noise only
    assert np.abs(pairs["rho_xx_up"] - true_xx).max() < 5 * hall.NOISE
    assert np.abs(pairs["naive_up"] - true_yx).max() > 0.9 * hall.RHO_AH_TRUE   # the one-sweep formula loses the loop
    slope, intercept, _ = hall.ohe_fit(grid, pairs["rho_yx_up"])
    assert slope * 1e-2 == pytest.approx(hall.R0_TRUE, rel=2e-3)
    assert intercept == pytest.approx(hall.RHO_AH_TRUE, rel=1e-3)


def test_hall_pairing_symmetries():
    # exchanging the two branches and reversing the field leaves the symmetrised loop odd; lopsided grids are refused
    rng = np.random.default_rng(1)
    B = np.linspace(-9, 9, 901)
    xx_u, yx_u = hall.measure(B, +1, rng, noise=0.0)
    xx_d, yx_d = hall.measure(B, -1, rng, noise=0.0)
    p = hall.pair_branches(B, xx_u, yx_u, B, xx_d, yx_d, B)
    assert np.allclose(p["rho_yx_down"], -p["rho_yx_up"][::-1], atol=1e-12)
    with pytest.raises(ValueError):
        hall.pair_branches(B, xx_u, yx_u, B, xx_d, yx_d, np.linspace(-8, 9, 11))


# ---------------------------------------------------------------- 2. quantum oscillations: frequency and mass

def test_oscillations_known_answer():
    assert LK == pytest.approx(14.69, abs=0.005)
    B = np.linspace(3, 17.5, 500)
    X = LK * 0.25 * 4.0 / B
    assert np.allclose(lk_amplitude(B, 4.0, 0.25, 0.0) / np.sqrt(B), X / np.sinh(X), rtol=1e-14)
    assert np.allclose(lk_amplitude(B, 1e-9, 0.25, 0.0), np.sqrt(B), rtol=1e-12)
    # a noise-free sweep returns its frequency to within one bin of the padded transform, about 0.45 T
    B_qo = np.linspace(3, 17.5, 6000)
    rho = lk_sweep(B_qo, 0.3, np.random.default_rng(0), 150.0, 0.25, 2.0, 1.0, noise=0.0)
    freq, amp = spectrum(*to_inverse_field(B_qo, oscillatory_part(B_qo, rho)))
    mask = freq > 20
    assert freq[mask][np.argmax(amp[mask])] == pytest.approx(150.0, abs=0.5)


def test_oscillations_reject_non_positive_field():
    B = np.linspace(-1, 17.5, 100)
    with pytest.raises(ValueError):
        to_inverse_field(B, np.ones_like(B))


def test_frequency_mass_and_dingle_planted_values(data):
    B = data["B_qo"]
    F, *_ = dominant_frequency(B, data["sweeps"][0.3])
    assert F == pytest.approx(150.0, abs=0.5)
    fit = mass_fit(B, data["sweeps"], data["temps"], F)
    assert fit["mstar"] == pytest.approx(0.25, rel=0.05)
    assert fit["mstar"] < 0.25                                  # large amplitudes sit above the mean inverse field
    d = dingle_fit(B, data["sweeps"][0.3], 0.3, fit["mstar"])
    assert d["mTD"] == pytest.approx(0.25 * 2.0, rel=0.02)
    assert d["TD"] == pytest.approx(d["mTD"] / fit["mstar"], rel=1e-12)


def test_narrower_field_window_reduces_the_mass_bias(data):
    wide = mass_fit(data["B_qo"], data["sweeps"], data["temps"], 150.0, 8.0, 17.5)["mstar"]
    narrow = mass_fit(data["B_qo"], data["sweeps"], data["temps"], 150.0, 11.0, 17.5)["mstar"]
    assert abs(narrow - 0.25) < abs(wide - 0.25)


@pytest.mark.parametrize("F_true", [80.0, 150.0, 400.0])
def test_up_and_down_sweeps_give_the_same_results(F_true):
    B = np.linspace(3, 17.5, 6000)
    rng = np.random.default_rng(3)
    temps = [0.3, 3, 6]
    up = {T: lk_sweep(B, T, rng, F_true, 0.25, 2.0, 1.0) for T in temps}
    down = {T: rho[::-1] for T, rho in up.items()}
    F_up, F_down = (dominant_frequency(b, s[0.3])[0] for b, s in ((B, up), (B[::-1], down)))
    assert F_down == pytest.approx(F_up, rel=1e-9) and F_up == pytest.approx(F_true, abs=0.6)
    m_up, m_down = (mass_fit(b, s, temps, F_true)["mstar"] for b, s in ((B, up), (B[::-1], down)))
    assert m_down == pytest.approx(m_up, rel=1e-6)
    assert dingle_fit(B[::-1], down[0.3], 0.3, m_up)["mTD"] == pytest.approx(dingle_fit(B, up[0.3], 0.3, m_up)["mTD"], rel=1e-6)


def test_frequency_window_is_a_parameter():
    B = np.linspace(3, 17.5, 6000)
    rho = lk_sweep(B, 0.3, np.random.default_rng(0), 150.0, 0.25, 2.0, 1.0, noise=0.0)
    on_peak = fft_amplitude_at(B, rho, 150.0, 8.0, 17.5)
    assert fft_amplitude_at(B, rho, 190.0, 8.0, 17.5, half_width=60.0) == pytest.approx(on_peak, rel=1e-12)
    assert fft_amplitude_at(B, rho, 190.0, 8.0, 17.5) < 0.5 * on_peak
    with pytest.raises(ValueError):
        fft_amplitude_at(B, rho, 150.3, 8.0, 17.5, half_width=1e-6)


def test_ppms_reader(tmp_path):
    path = tmp_path / "run.dat"
    path.write_text("[Header]\nTITLE, synthetic\nINFO,a,b\n[Data]\n"
                    "Comment,Magnetic Field (Oe),Temperature (K),Bridge 1 Resistance (Ohms),Bridge 2 Resistance (Ohms)\n"
                    ",-90000,2.0,1.5e-3,4.0e-4\n,0,2.0,,5.0e-4\n,90000,2.5,1.7e-3,6.0e-4\n")
    cols = ("Bridge 1 Resistance (Ohms)", "Bridge 2 Resistance (Ohms)")
    B, T, R = read_ppms(path, resistance_columns=cols)
    assert np.allclose(B, [-9, 0, 9]) and np.allclose(T, [2.0, 2.0, 2.5])
    assert np.isnan(R[cols[0]][1]) and np.allclose(R[cols[1]], [4e-4, 5e-4, 6e-4])
    with pytest.raises(KeyError):
        read_ppms(path, resistance_columns=("Bridge 3 Resistance (Ohms)",))
    path.write_text("[Header]\nno data section\n")
    with pytest.raises(ValueError):
        read_ppms(path)


# ---------------------------------------------------------------- 3. Sr2RuO4: Luttinger count, Sommerfeld coefficient, residual resistivity

def test_sr2ruo4_known_answers():
    assert sr2ruo4.onsager_frequency(np.sqrt(2 * E * 1000.0 / HBAR)) == pytest.approx(1000.0, rel=1e-14)
    k_half = np.sqrt((2 * np.pi / A_SRO) ** 2 / (2 * np.pi))       # a circle holding half the zone, two spins
    assert sr2ruo4.carriers_per_ru(k_half, A_SRO) == pytest.approx(1.0, rel=1e-14)
    textbook = (np.pi**2 / 3) * KB**2 * ME / (np.pi * HBAR**2) * N_A * A_SRO**2 * 1e3
    assert sr2ruo4.sommerfeld_per_me(A_SRO) == pytest.approx(textbook, rel=1e-12)


def test_sr2ruo4_rejects_bad_input():
    with pytest.raises(ValueError):
        sr2ruo4.carriers_per_ru(1e9, -A_SRO)
    with pytest.raises(ValueError):
        sr2ruo4.sommerfeld_per_me(0.0)
    with pytest.raises(ValueError):
        sr2ruo4.isotropic_rho0(0.0, sum(K00.values()), C_SRO)


def test_sr2ruo4_against_measurements():
    n = {s: sr2ruo4.carriers_per_ru(k, A_SRO) for s, k in K00.items()}
    assert (2 - n["alpha"]) + n["beta"] + n["gamma"] == pytest.approx(4.0, abs=0.1)        # Luttinger, Ru4+
    F = [sr2ruo4.onsager_frequency(K00[s]) / 1e3 for s in ("alpha", "beta", "gamma")]
    assert F == pytest.approx([3.05, 12.7, 18.5], rel=0.02)                                # dHvA frequencies, kT
    assert sr2ruo4.sommerfeld_per_me(A_SRO) * (3.4 + 7.5 + 14.6) == pytest.approx(37.4, rel=0.01)   # specific heat
    k_sum = sum(K00.values())
    assert sr2ruo4.isotropic_rho0(76e-9, k_sum, C_SRO) * 76 == pytest.approx(sr2ruo4.isotropic_rho0(990e-9, k_sum, C_SRO) * 990, rel=1e-12)


# ---------------------------------------------------------------- 4. Abrikosov-Gor'kov pair breaking

def test_pair_breaking_known_answers():
    tc0, h = 1.50, 1e-4
    slope = (pair_breaking.tc_ag(h, tc0) - tc0) / h
    assert slope == pytest.approx(-np.pi**2 * np.exp(-np.euler_gamma) / 8 * tc0 / pair_breaking.RHO_C, rel=1e-3)
    assert pair_breaking.tc_ag(0.0, tc0) == tc0 and pair_breaking.tc_ag(pair_breaking.RHO_C, tc0) == 0.0
    tc = pair_breaking.tc_ag(0.5, tc0)
    assert abs(pair_breaking.ag_residual(tc, 0.5, tc0)) < 1e-9
    # the square-root approach to rho_c
    near = [pair_breaking.tc_ag(f * pair_breaking.RHO_C, tc0) for f in (0.99, 0.999)]
    assert near[0] / near[1] == pytest.approx(np.sqrt(10), rel=0.03)


def test_pair_breaking_rejects_bad_input():
    with pytest.raises(ValueError):
        pair_breaking.tc_ag(0.5, 0.0)
    with pytest.raises(ValueError):
        pair_breaking.tc_ag(0.5, 1.5, rho_c=-1.0)


def test_pair_breaking_limits():
    tc = [pair_breaking.tc_ag(r, 1.50) for r in np.linspace(0, 1.099, 12)]
    assert np.all(np.diff(tc) < 0)
    # T_c / T_c0 depends on the scattering only through rho0 / rho_c
    assert pair_breaking.tc_ag(1.4, 3.0, rho_c=2.2) / 3.0 == pytest.approx(pair_breaking.tc_ag(0.7, 1.50) / 1.50, rel=1e-9)
    rho_144 = brentq(lambda r: pair_breaking.tc_ag(r, 1.50) - 1.44, 1e-6, pair_breaking.RHO_C)
    assert 0 < rho_144 < 0.1                                    # an almost clean crystal


# ---------------------------------------------------------------- 5. the warped beta sheet: Yamaji angle and beats

def split(theta, w, phi_b=PHI_B):
    return slice_area(theta, phi_b, 0.0, w) - slice_area(theta, phi_b, np.pi, w)


def yamaji_deg(w, phi_b=PHI_B):
    return np.degrees(yamaji_angle(w, phi_b))


def test_warping_known_answers():
    circle = dict(k00=K_BETA["k00"], k01=0.0, k41=0.0)
    for th in np.radians([0, 30, 60]):
        assert slice_area(th, PHI_B, 0.0, circle) * np.cos(th) / (np.pi * K_BETA["k00"] ** 2) == pytest.approx(1, abs=1e-5)
    assert TO_F * split(0.0, K_BETA) == pytest.approx(2 * HBAR * K_BETA["k00"] * K_BETA["k01"] / E, rel=1e-4)
    for deg in (0, 10, 20, 30, 40, 50):
        b_p, b_m = bessel_areas(np.radians(deg), PHI_B, K_BETA)
        assert TO_F * split(np.radians(deg), K_BETA) == pytest.approx(TO_F * (b_p - b_m), abs=0.1)
    # with k01 alone the Yamaji angle is the first zero of J0
    kappa_f = C_SRO * K_BETA["k00"] / 2
    assert yamaji_deg(dict(K_BETA, k41=0.0)) == pytest.approx(np.degrees(np.arctan(jn_zeros(0, 1)[0] / kappa_f)), abs=0.01)


def test_beats_known_answers():
    # the equal-weight sum over a cosine warping is a Bessel function, and the two-orbit sum with phases of
    # -pi/4 (maximum) and +pi/4 (minimum) puts its nodes at (n + 3/4) / dF, a quarter period after (n + 1/2) / dF
    dF, Fbar = 320.0, 12774.0
    kappa = np.linspace(0, 2 * np.pi, 128, endpoint=False)
    z = cylinder_sum(INV_B, Fbar + dF / 2 * np.cos(kappa))
    assert np.allclose(np.abs(z), np.abs(j0(np.pi * dF * INV_B)), atol=1e-12)
    with_phases = nodes(INV_B, two_orbits(INV_B, Fbar + dF / 2, -np.pi / 4, Fbar - dF / 2, np.pi / 4))
    without = nodes(INV_B, two_orbits(INV_B, Fbar + dF / 2, 0.0, Fbar - dF / 2, 0.0))
    n = np.floor(dF * INV_B[0])
    assert with_phases == pytest.approx((n + np.array([0.75, 1.75])) / dF, abs=2e-6)
    assert without == pytest.approx((n + np.array([0.5, 1.5])) / dF, abs=2e-6)
    assert extremal_phase(0.0, PHI_B, 0.0, K_BETA) == -np.pi / 4
    assert extremal_phase(0.0, PHI_B, np.pi, K_BETA) == np.pi / 4


def test_warping_rejects_open_orbit():
    with pytest.raises(ValueError):
        slice_area(np.pi / 2, PHI_B, 0.0, K_BETA)
    with pytest.raises(ValueError):
        slice_area(-0.1, PHI_B, 0.0, K_BETA)


def test_yamaji_angle_and_symmetries():
    th = yamaji_angle(K_BETA, PHI_B)
    assert abs(split(th, K_BETA)) * TO_F < 1e-6
    assert np.degrees(th) == pytest.approx(32.0, abs=0.5)        # Bergemann et al. (2000), measured
    # the fourfold term: rotating the field azimuth by 90 degrees changes nothing
    assert slice_area(th, PHI_B + np.pi / 2, 0.0, K_BETA) == pytest.approx(slice_area(th, PHI_B, 0.0, K_BETA), rel=1e-9)
    orbits = [(TO_F * slice_area(0.0, PHI_B, k, K_BETA), extremal_phase(0.0, PHI_B, k, K_BETA)) for k in (0.0, np.pi)]
    f_c = [TO_F * slice_area(0.0, PHI_B, k, K_BETA) for k in np.linspace(0, 2 * np.pi, 128, endpoint=False)]
    assert nodes(INV_B, two_orbits(INV_B, *orbits[0], *orbits[1])) == pytest.approx(nodes(INV_B, cylinder_sum(INV_B, f_c)), abs=1e-5)


@pytest.mark.parametrize("theta_deg", [81.0, 89.0])
def test_warping_refuses_steep_tilts(theta_deg):
    with pytest.raises(ValueError, match="limit"):
        slice_area(np.radians(theta_deg), PHI_B, 0.0, K_BETA)


def test_warping_convergence_guard_fires():
    # planted failure: below the tilt limit but with far too few azimuths for the orbit
    with pytest.raises(ValueError, match="converge"):
        slice_area(np.radians(75), PHI_B, 0.0, K_BETA, n=64)
