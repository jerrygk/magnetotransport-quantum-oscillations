"""Tests of the demagnetisation and staircase code behind 01_demagnetisation_and_hall_staircase.ipynb.

Known answers (cube, trace, long rod, thin plate), an independent quadrature of the closed form,
planted values recovered from synthetic loops and staircases, a mirror symmetry, and failure cases.
"""
import numpy as np
import pytest

from quantum_oscillations.demagnetisation import (detect_jumps, fit_branch, internal_field, local_demag_factor, mu0_magnetisation,
                                                  onset_internal_fields, plateau_m_from_jump_fields, prism_demag_factor,
                                                  prism_demag_factors, sheared_width, simulate_staircase,
                                                  volume_average_demag_factor)
from quantum_oscillations.ndalge import (PUBLISHED, hall_branches, level_width, magnetisation_up, slope_estimate,
                                        torque_branches, torque_steps)


def test_cube_is_one_third_and_factors_sum_to_one():
    assert prism_demag_factor(1, 1, 1) == pytest.approx(1 / 3, abs=1e-12)
    for dims in [(3.4, 0.5, 0.4), (1, 2, 3), (10, 0.1, 1)]:
        assert sum(prism_demag_factors(*dims)) == pytest.approx(1, abs=1e-10)


def test_limits_rod_and_plate():
    assert prism_demag_factor(1, 1, 1e4) < 1e-3          # field along a long rod
    assert prism_demag_factor(1e4, 1, 1) == pytest.approx(0.5, abs=1e-3)   # across a long square rod
    assert prism_demag_factor(1e4, 1e4, 1) == pytest.approx(1, abs=1e-3)   # normal to a thin plate


def test_closed_form_matches_solid_angle_quadrature():
    for dims in [(3.4, 0.5, 0.4), (1, 1, 1), (2, 1, 0.5)]:
        assert volume_average_demag_factor(*dims, n=32) == pytest.approx(prism_demag_factor(*dims), abs=1e-5)
    assert local_demag_factor(0, 0, 0, 1, 1, 1) == pytest.approx(1 / 3, abs=1e-12)   # centre of a cube


def test_bad_dimensions_raise():
    with pytest.raises(ValueError):
        prism_demag_factor(1, 0, 1)


def test_hall_bar_and_magnetisation_scale():
    a, c = PUBLISHED["a_nm"][0], PUBLISHED["c_nm"][0]
    assert prism_demag_factor(*PUBLISHED["bar_mm"][0]) == pytest.approx(0.5177, abs=1e-4)
    # the paper's 0.043 T on the first plateau of Fig. 5(a) is recovered from the digitised moment
    _, _, ms, plateau = magnetisation_up()
    assert mu0_magnetisation(abs(plateau), a, c, 4) == pytest.approx(PUBLISHED["M_first_plateau_T"][0], abs=0.002)
    assert 2.55 < ms < 2.70


def test_planted_demagnetising_factor_recovered_from_a_noisy_loop():
    rng = np.random.default_rng(1)
    n_true, ms, h_c = 0.42, 0.47, 0.12
    m = np.linspace(-1, 1, 400)
    b = h_c + n_true * ms * m + rng.normal(0, 0.004, m.size)
    f = fit_branch(b, m, 0.75, sigma_b=0.004)
    assert f["slope"] / ms == pytest.approx(n_true, abs=3 * f["slope_err"] / ms)
    assert abs(f["slope"] / ms - n_true) < 0.01
    assert f["width"] == pytest.approx(sheared_width(n_true, ms), rel=0.02)
    assert level_width(b, m, 0.8) == pytest.approx(sheared_width(n_true, ms), rel=0.03)


def test_planted_staircase_threshold_and_plateaus_recovered():
    n, ms, h_start, h_stop = 0.52, 0.47, 0.31, 0.165
    steps = simulate_staircase(n, ms, h_start, h_stop)
    b = np.array([s[0] for s in steps])
    m_before = np.array([s[1] for s in steps])
    k = n * ms
    assert np.allclose(onset_internal_fields(b, m_before, k), h_start)
    assert np.allclose(np.diff(b), h_start - h_stop)                     # equal spacing in applied field
    m_plateaus = plateau_m_from_jump_fields(b, k)
    assert np.allclose(m_plateaus, [s[2] for s in steps[:-1]])
    # synthetic branch drawn from the staircase, then read back by the jump finder
    B = np.linspace(0.0, 0.8, 4001)
    m = np.full_like(B, -1.0)
    for bj, _, after in steps:
        m[B >= bj] = after
    found = detect_jumps(B, m)
    assert len(found) == len(steps)
    assert np.allclose([j[0] for j in found], b, atol=2e-4)


def test_staircase_mirror_and_bad_parameters():
    up = simulate_staircase(0.34, 0.47, 0.25, 0.07, m0=-1.0)
    assert up[-1][2] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        simulate_staircase(0.34, 0.47, 0.07, 0.25)


def test_torque_branches_mirror_each_other():
    tb = torque_branches()
    for T in (0.15, 0.23, 0.40):
        up, down = torque_steps(*tb[(T, 1)][:2]), torque_steps(*tb[(T, -1)][:2])
        assert abs(up["b1"] - down["b1"]) < 0.005 and abs(up["b2"] - down["b2"]) < 0.02


def test_internal_field_sign_and_onsets():
    # a positive magnetisation lowers the internal field: 0.3 T - 0.5 * 0.4 T * 0.5 = 0.2 T
    assert internal_field(0.3, 0.5, 0.5, 0.4) == pytest.approx(0.2, abs=1e-12)
    assert internal_field(0.3, -1.0, 0.5, 0.4) == pytest.approx(0.5, abs=1e-12)
    b, m, k = np.array([0.08, 0.25]), np.array([-1.0, 0.1]), 0.16
    assert np.allclose(onset_internal_fields(b, m, k), internal_field(b, m, k / 0.47, 0.47))


def test_shape_prediction_matches_the_1p5K_loop_within_its_error():
    """Headline number: measured / predicted width at 1.5 K is 1.02 +- 0.06."""
    a, c = PUBLISHED["a_nm"][0], PUBLISHED["c_nm"][0]
    _, _, ms, _ = magnetisation_up()
    w_pred = sheared_width(prism_demag_factor(*PUBLISHED["bar_mm"][0]), mu0_magnetisation(ms, a, c, 4))
    assert w_pred == pytest.approx(0.487, abs=0.003)
    hb = hall_branches()
    w = np.nanmedian([[level_width(*hb[1.5][side], l) for l in (0.6, 0.7, 0.8, 0.9)] for side in ("up", "down")])
    assert w == pytest.approx(0.495, abs=0.005)
    assert abs(w / w_pred - 1.02) < 0.06


def test_torque_onsets_and_internal_thresholds():
    """Onsets of the digitised Fig. 6 branches and their internal fields, against the printed results."""
    _, _, ms, _ = magnetisation_up()
    mu0ms = mu0_magnetisation(ms, PUBLISHED["a_nm"][0], PUBLISHED["c_nm"][0], 4)
    tb = torque_branches()
    k = np.mean([slope_estimate(*tb[(0.73, s)][:2])[0] for s in (1, -1)])
    assert k / mu0ms == pytest.approx(0.340, abs=0.005)
    st = torque_steps(*tb[(0.15, 1)][:2])
    assert (st["b1"], st["b2"], st["b3"]) == pytest.approx((0.079, 0.254, 0.478), abs=0.003)
    H = np.array([onset_internal_fields([s["b1"], s["b2"], s["b3"]], [s["m0"], s["m1"], s["m2"]], k)
                  for s in (torque_steps(*tb[(T, sg)][:2]) for T in (0.15, 0.23, 0.40) for sg in (1, -1))])
    assert H.mean(0) == pytest.approx((0.252, 0.250, 0.314), abs=0.005)
