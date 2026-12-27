"""Lifshitz-Kosevich oscillations and their Fourier analysis in inverse field."""
import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import hilbert

from .constants import E, HBAR, KB, ME

# %% lk
LK = 2 * np.pi**2 * KB * ME / (HBAR * E)           # 14.69 T/K


def lk_amplitude(B, T, mstar, TD):
    X = LK * mstar * T / B
    return np.sqrt(B) * (X / np.sinh(X)) * np.exp(-LK * mstar * TD / B)


def lk_sweep(B, T, rng, F, mstar, TD, rho0, phase=0.3, prefactor=0.02, curvature=0.0004, noise=2e-5):
    # one synthetic sweep: a smooth background times (1 + oscillation), with multiplicative noise
    osc = prefactor * lk_amplitude(B, T, mstar, TD) * np.cos(2 * np.pi * F / B + phase)
    return rho0 * (1 + curvature * B**2) * (1 + osc) * (1 + rng.normal(0, noise, B.size))

# %% fourier
def oscillatory_part(B, rho, deg=4):
    background = np.polyval(np.polyfit(B, rho, deg), B)
    return rho / background - 1


def to_inverse_field(B, y, n=8192):
    if np.any(B <= 0):
        raise ValueError("the fields must be positive to be inverted")
    inv = np.linspace(1 / B.max(), 1 / B.min(), n)
    order = np.argsort(1 / B)                      # np.interp needs increasing abscissae: any sweep direction
    return inv, np.interp(inv, (1 / B)[order], y[order])


def spectrum(inv, y, pad=8):
    w = np.hanning(inv.size)
    amp = np.abs(np.fft.rfft(y * w, n=pad * inv.size))
    freq = np.fft.rfftfreq(pad * inv.size, d=inv[1] - inv[0])
    return freq, amp

# %% window
def fft_amplitude_at(B, rho, F, B1, B2, half_width=15.0):
    # largest FFT amplitude within half_width (T) of F, over the field window B1 to B2
    sel = (B >= B1) & (B <= B2)
    inv, y = to_inverse_field(B[sel], oscillatory_part(B[sel], rho[sel], deg=3), n=2048)
    f, a = spectrum(inv, y)
    near = np.abs(f - F) < half_width
    if not near.any():
        raise ValueError("no Fourier bin inside the frequency window")
    return a[near].max()


def dominant_frequency(B, rho, f_min=20.0):
    """Return (F, inv, y, freq, amp): the strongest frequency (T) above f_min and the transform behind it."""
    inv, y = to_inverse_field(B, oscillatory_part(B, rho))
    freq, amp = spectrum(inv, y)
    mask = freq > f_min                            # ignore what is left of the background at low frequency
    return freq[mask][np.argmax(amp[mask])], inv, y, freq, amp


def lk_temperature(T, A0, mstar, B_eff):
    """Lifshitz-Kosevich temperature factor A0 X / sinh X at the effective field B_eff (T)."""
    X = LK * mstar * T / B_eff
    return A0 * X / np.sinh(X)


def mass_fit(B, sweeps, temps, F, B1=8.0, B2=17.5, half_width=15.0):
    """Fit the effective mass to the FFT amplitudes at F of sweeps[T], T in temps, over B1 to B2.

    Returns a dict with mstar, its statistical error, A0, the amplitudes and B_eff, the field of the mean
    inverse field of the window.
    """
    B_eff = 2 / (1 / B1 + 1 / B2)
    amps = np.array([fft_amplitude_at(B, sweeps[T], F, B1, B2, half_width) for T in temps])
    (A0, mstar), cov = curve_fit(lambda T, A0, m: lk_temperature(T, A0, m, B_eff),
                                 np.array(temps), amps, p0=(amps[0], 0.5))
    return dict(mstar=mstar, mstar_err=np.sqrt(cov[1, 1]), A0=A0, amps=amps, B_eff=B_eff)


def dingle_fit(B, rho, T, mstar, B_lo=4.0, B_hi=15.0):
    """Dingle plot of one sweep: ln[envelope / (sqrt(B) R_T)] against 1/B, fitted between B_lo and B_hi (T).

    The envelope is the Hilbert transform of a single-frequency oscillation. Returns a dict with TD (K),
    mTD = mstar * TD (K m_e), the slope and intercept of the line, and the points (inv_b, y).
    """
    inv, y = to_inverse_field(B, oscillatory_part(B, rho))
    envelope = np.abs(hilbert(y))
    B_env = 1 / inv
    keep = (B_env > B_lo) & (B_env < B_hi)         # drop the ends, where the transform is distorted
    X = LK * mstar * T / B_env[keep]
    points = np.log(envelope[keep] / (np.sqrt(B_env[keep]) * X / np.sinh(X)))
    slope, intercept = np.polyfit(1 / B_env[keep], points, 1)
    return dict(TD=-slope / (LK * mstar), mTD=-slope / LK, slope=slope, intercept=intercept,
                inv_b=1 / B_env[keep], y=points)
