"""Build 02_transport_and_oscillation_methods.ipynb (cells only, no outputs).

Usage, from the repository root:  python tools/build_02.py [output.ipynb]
To build and execute in one command:  python tools/rebuild.py
"""
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))
from nbbuild import build


cells = []
md = lambda s: cells.append(("md", s))
code = lambda s: cells.append(("code", s))


def functions(text):
    # name the package functions of the next code cell at the end of the last explanation
    i = max(j for j, (kind, _) in enumerate(cells) if kind == "md")
    cells[i] = ("md", cells[i][1].rstrip() + "\n\n**Code.** " + text + "\n")

md(f"""
# Magnetotransport of a magnetic Weyl semimetal: Hall symmetrisation, the anomalous Hall effect and quantum oscillations, with a check on Sr$_2$RuO$_4$

**Context.** A recent example of a crystal that needs this analysis is the magnetic Weyl semimetal candidate NdAlGe. It was grown in a laser floating-zone furnace (five 400 W diode lasers; feed and seed both at 5 mm/h, counter-rotated at 10 rpm, in Ar + 4 % H$_2$ at 0.4 MPa), and its anomalous Hall effect shows plateaus at low temperature (Phys. Rev. B **109**, 035143, 2024).

This notebook works through the analysis such a measurement needs, on synthetic data with NdAlGe-like numbers, so that every step can be checked against a known answer:

1. **symmetrisation done properly for a magnet**, where hysteresis means the up and down field sweeps must be combined, not each sweep on its own;
2. **separating the ordinary and anomalous Hall effects**, giving the carrier density and the anomalous Hall conductivity;
3. **the scaling of the anomalous Hall effect** with the longitudinal resistivity, which tells intrinsic (Berry curvature) from extrinsic mechanisms;
4. **quantum oscillations** (Shubnikov–de Haas): frequency, effective mass and Dingle temperature, which link crystal growth to electronic quality;
5. **a check on real numbers**, in which the same relations are applied to Sr$_2$RuO$_4$, using published Fermi-surface sizes and masses together with the mean free paths, residual resistivities and superconducting transition temperatures measured on La-doped crystals by Kikugawa *et al.* (2004). The same section ends by showing how tilting the field reveals the warping of a Fermi-surface cylinder.


The NdAlGe numbers used below come from two papers. From Inorganics **11**, 20 (2023): the growth conditions above, $a = 0.42245$ nm and $c = 1.4576$ nm, magnetic order at 13.5 K, and a coercive field of 0.07 T for $H \\parallel c$. From Phys. Rev. B **109**, 035143 (2024): $R_0 = +1.28\\times10^{{-3}}$ cm$^3$/C above 1 T (holes, $4.9\\times10^{{21}}$ cm$^{{-3}}$ for one band), an anomalous Hall resistivity of 2.7 μΩ cm and $\\sigma_{{xy}} \\approx 320$ Ω$^{{-1}}$cm$^{{-1}}$ at 40 mK, fields up to 17.5 T, and plateaus of about 1.1, 1.8 and 2.5 μΩ cm at 0.07, 0.22 and 0.36 T below about 0.5 K. The PRB numbers are those of its arXiv version, arXiv:2312.00222, which may differ in small details from the published article. The Inorganics paper is open access under CC BY 4.0. The arXiv text of the PRB states a longitudinal conductivity $\\sigma_{{xx}} \\approx 1.1\\times10^4$ Ω$^{{-1}}$cm$^{{-1}}$ at 40 mK. It gives carrier densities of $4.88\\times10^{{21}}$ to $4.99\\times10^{{21}}$ cm$^{{-3}}$ for two samples, and $4.9\\times10^{{21}}$ cm$^{{-3}}$ is the rounded value that corresponds to $R_0 = 1.28\\times10^{{-3}}$ cm$^3$/C. The space group is $I4_1md$, which is body-centred tetragonal.
""")

code(r"""

import numpy as np
import matplotlib.pyplot as plt

from quantum_oscillations.constants import E, HBAR, H_PLANCK, KB, ME

plt.rcParams.update({"figure.dpi": 110, "font.size": 10})
rng = np.random.default_rng(seed=13)
""")

md(r"""
## 1. Why the raw voltages must be symmetrised

**Mechanism.** In a Hall bar the voltage contacts are never exactly opposite each other. The "Hall" voltage therefore picks up a fraction $\alpha$ of the longitudinal voltage, plus an offset. In resistivity units,

$$\rho_{yx}^\text{meas}(B) = \rho_{yx}(B) + \alpha\,\rho_{xx}(B) + \rho_\text{offset}.$$

Onsager reciprocity gives $\rho_{ij}(\mathbf{B}, \mathbf{M}) = \rho_{ji}(-\mathbf{B}, -\mathbf{M})$. For a field along the $c$ axis of a tetragonal crystal, symmetry also gives $\rho_{xx} = \rho_{yy}$ and $\rho_{xy} = -\rho_{yx}$. Together these make $\rho_{xx}$ even and $\rho_{yx}$ odd under reversal of field and magnetisation together. Reversing *everything* that breaks time-reversal symmetry, field and magnetisation together, separates the two. For a non-magnetic sample $\mathbf{M}$ follows $\mathbf{B}$, and one sweep suffices:

$$\rho_{xx} = \tfrac{1}{2}[\rho^\text{meas}_{xx}(B) + \rho^\text{meas}_{xx}(-B)], \qquad \rho_{yx} = \tfrac{1}{2}[\rho^\text{meas}_{yx}(B) - \rho^\text{meas}_{yx}(-B)].$$

**With hysteresis.** Below the ordering temperature, $\mathbf{M}$ at a given field depends on the sweep direction. Sweeping up through $+B$ leaves the magnetisation in the time-reversed state of sweeping down through $-B$. The correct pairs are therefore taken *across* the two branches:

$$\rho_{yx}^\uparrow(B) = \tfrac{1}{2}\left[\rho^{\text{meas},\uparrow}_{yx}(B) - \rho^{\text{meas},\downarrow}_{yx}(-B)\right], \qquad \rho_{xx}^\uparrow(B) = \tfrac{1}{2}\left[\rho^{\text{meas},\uparrow}_{xx}(B) + \rho^{\text{meas},\downarrow}_{xx}(-B)\right].$$

Applying the single-sweep formula to one branch of a hysteretic magnet mixes the two magnetisation states and gives the wrong loop.
""" + "\n" + ("Assumption behind the cross-branch pairing: the loop is symmetric (no exchange bias or training effect), the moment saturates on both sides, and both sweeps are at the same temperature.") + r"""

## 2. Synthetic data: an NdAlGe-like ferromagnet at 2 K

The model is

$$\rho_{yx} = R_0 B + \rho_\text{AH}\,m(B), \qquad \rho_{xx} = \rho_0\left[1 + \beta B^2 + \gamma\,(1 - m^2)\right],$$

where $m = M/M_s$ follows a hysteresis loop of coercive field $B_c$. The longitudinal resistivity has a small orbital (positive, $B^2$) part and a small hysteretic "butterfly" part, $\gamma(1 - m^2)$, which is largest while the moment reverses because domain walls scatter electrons.
""" + "\n" + ("Assumptions (invented numbers chosen to resemble NdAlGe): R0 = +1.28e-3 cm^3/C, rho_AH = 2.7 microohm cm, rho0 = 91 microohm cm (which makes sigma_xx about 1.1e4 per ohm per cm), coercive field 0.07 T and loop width 0.03 T, contact misalignment alpha = 4 %, offset 0.8 microohm cm, noise 0.01 microohm cm, and a field swept between -9 and +9 T in both directions.") + r"""
""")

functions("`m_branch`, `rho_true` and `measure` in `quantum_oscillations/hall.py` make the synthetic sweeps.")
code(r"""
from quantum_oscillations.hall import R0_TRUE, RHO_AH_TRUE, RHO0, measure, rho_true, pair_branches, ohe_fit

B_up = np.linspace(-9, 9, 1801)            # up sweep: -9 T to +9 T
B_down = B_up[::-1].copy()                  # down sweep: +9 T to -9 T
xx_up, yx_up = measure(B_up, +1, rng)
xx_dn, yx_dn = measure(B_down, -1, rng)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(B_up, yx_up, label="up sweep"); ax[0].plot(B_down, yx_dn, label="down sweep")
ax[0].set(xlabel="B (T)", ylabel=r"raw $\rho_{yx}$ ($\mu\Omega$ cm)"); ax[0].legend()
ax[1].plot(B_up, xx_up); ax[1].plot(B_down, xx_dn)
ax[1].set(xlabel="B (T)", ylabel=r"raw $\rho_{xx}$ ($\mu\Omega$ cm)")
plt.tight_layout(); plt.show()
""")

md(r"""
The raw Hall signal is offset by several μΩ cm, because a few per cent of $\rho_{xx}$ leaks into it. Now the two ways of symmetrising:
""")

functions("`pair_branches` in `quantum_oscillations/hall.py` does the symmetrisation.")
code(r"""
grid = np.linspace(-9, 9, 3601)
pairs = pair_branches(B_up, xx_up, yx_up, B_down, xx_dn, yx_dn, grid)
rho_yx_up, rho_xx_up = pairs["rho_yx_up"], pairs["rho_xx_up"]      # up sweep at +B with down sweep at -B
rho_yx_dn, naive_up = pairs["rho_yx_down"], pairs["naive_up"]      # naive: one sweep antisymmetrised on its own
true_xx, true_yx = rho_true(grid, +1)
print(f"max error of the correct method: rho_yx {np.abs(rho_yx_up - true_yx).max():.3f}, "
      f"rho_xx {np.abs(rho_xx_up - true_xx).max():.3f} microohm cm")
print(f"max error of the naive method:   rho_yx {np.abs(naive_up - true_yx).max():.3f} microohm cm")
assert np.abs(rho_yx_up - true_yx).max() < 0.1

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for a in ax:
    a.plot(grid, rho_yx_up, "C0", label="correct, up branch")
    a.plot(grid, rho_yx_dn, "C1", label="correct, down branch")
    a.plot(grid, naive_up, "k--", lw=1, label="naive (one sweep)")
    a.set(xlabel="B (T)", ylabel=r"$\rho_{yx}$ ($\mu\Omega$ cm)")
ax[1].set(xlim=(-0.4, 0.4), ylim=(-3.5, 3.5), title="near zero field")
ax[0].legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

md(r"""
The cross-branch method recovers the true loop to within the noise, offset and leakage removed. The single-sweep method collapses the hysteresis: at small fields it averages the two magnetisation states. It also creates a false intermediate step at $\rho_{yx} \approx 0$, confined to fields below the coercive field. For a smooth loop that step sits at zero and is easy to recognise. For a staircase it is not. The cell below applies the single-sweep formula to an up sweep built from the published NdAlGe plateaus (jumps at 0.07, 0.22, 0.36 and about 0.5 T to 1.1, 1.8, 2.5 and 2.7 μΩ cm, from −2.7 μΩ cm), and it produces false plateaus at non-zero values that look like real ones, out to 0.5 T. How the branches were combined is therefore worth stating in any analysis of hysteretic Hall data. The paper's Fig. 2 shows the full hysteresis, which means its branches were kept apart.
""")

code(r"""
# Single-sweep antisymmetrisation of a staircase up sweep with the published NdAlGe plateaus
steps_nd = [(0.07, 1.1), (0.22, 1.8), (0.36, 2.5), (0.50, 2.7)]
def stair_up(B):
    r = np.full_like(B, -2.7)
    for b, v in steps_nd:
        r[B >= b] = v
    return r
Bs = np.linspace(0, 0.8, 801)
single = (stair_up(Bs) - stair_up(-Bs)) / 2
for b in (0.15, 0.30, 0.45):
    i = np.argmin(abs(Bs - b))
    print(f"B = {b:.2f} T: true up sweep {stair_up(Bs[i:i+1])[0]:+.2f}, single-sweep result {single[i]:+.2f} microohm cm")
fig, ax = plt.subplots(figsize=(5.5, 3.2))
ax.plot(Bs, stair_up(Bs), "-", label="up sweep (published plateaus)")
ax.plot(Bs, single, "--", label="single-sweep antisymmetrisation")
ax.set(xlabel="B (T)", ylabel=r"$\rho_{yx}$ ($\mu\Omega$ cm)"); ax.legend(fontsize=8); plt.show()
""")

md(r"""
The single-sweep result climbs through 1.90, 2.25 and 2.60 μΩ cm, values that a reader could take for plateaus of the material.

## 3. Ordinary and anomalous Hall effects

**Mechanism.** In a magnetic conductor,

$$\rho_{yx} = R_0 B + \rho_\text{AH}(M).$$

The first term is the Lorentz force on the carriers. For one band, $R_0 = 1/(ne)$, with a positive sign for holes. The second term is proportional to the magnetisation and comes from the Berry curvature of the bands (intrinsic) or from spin-dependent scattering (skew scattering, side jump). Once $M$ saturates at high field, $\rho_{yx}$ is a straight line: its slope is $R_0$, and its intercept at $B = 0$ is $\rho_\text{AH}$. The anomalous Hall conductivity follows from inverting the resistivity tensor:

$$\sigma_{xy} = \frac{\rho_{yx}}{\rho_{xx}^2 + \rho_{yx}^2}.$$
""")

functions("`ohe_fit` in `quantum_oscillations/hall.py` fits the high-field line.")
code(r"""
slope, intercept, cov = ohe_fit(grid, rho_yx_up, b_min=2.0)     # magnetisation saturated (B >> coercive field)
R0_fit = slope * 1e-2                                 # (microohm cm / T) -> cm^3/C: 1e-8 ohm m/T = 1e-2 cm^3/C
n_fit = 1 / (E * R0_fit) if R0_fit > 0 else np.nan    # carriers per cm^3 (R0 in cm^3/C)
rho_xx0 = np.interp(0.0, grid, rho_xx_up)
sigma_AH = intercept / (rho_xx0**2 + intercept**2) * 1e6   # per ohm per cm
print(f"R0 = {R0_fit:.4e} +/- {np.sqrt(cov[0, 0]) * 1e-2:.1e} cm^3/C   (true {R0_TRUE:.4e})")
print(f"hole density (one band) n = 1/(e R0) = {n_fit:.3e} cm^-3")
print(f"rho_AH = {intercept:.4f} +/- {np.sqrt(cov[1, 1]):.1e} microohm cm   (true {RHO_AH_TRUE})")
print(f"sigma_xy^AH = rho_AH / (rho_xx^2 + rho_AH^2) = {sigma_AH:.0f} per ohm per cm")
assert abs(R0_fit / R0_TRUE - 1) < 0.01 and abs(intercept - RHO_AH_TRUE) < 0.02
""")

md(r"""
**A scale worth knowing.** A natural order-of-magnitude scale for the intrinsic anomalous Hall conductivity of a layered three-dimensional crystal is one conductance quantum per layer, $e^2/(hd)$, where $d$ is the spacing between layers. With the $c$-axis lattice parameter $d = c = 1.4576$ nm this is about 266 Ω$^{-1}$cm$^{-1}$, the same order as the value above. An anomalous Hall conductivity of this order, roughly independent of how dirty the sample is, is the usual sign of a Berry-curvature (intrinsic) mechanism. The next section shows how to test that.
""" + "\n" + ("The choice of the layer spacing d is not settled. NdAlGe is reported as body-centred tetragonal, for which equivalent layers repeat every c/2, and that spacing would double the scale to about 530 per ohm per cm. Only the order of magnitude matters here.") + r"""
""")

code(r"""
c_lattice = 1.4576e-7         # cm
print(f"e^2/(h c) = {E**2 / H_PLANCK / c_lattice:.0f} per ohm per cm;  e^2/(h c/2) = {2 * E**2 / H_PLANCK / c_lattice:.0f}")
""")

md(r"""
## 4. Scaling: intrinsic or extrinsic?

**Mechanism.** Different mechanisms scale differently with the longitudinal resistivity. Skew scattering gives $\rho_\text{AH} \propto \rho_{xx}$. Side jump and the intrinsic Berry-curvature term give $\rho_\text{AH} \propto \rho_{xx}^2$, that is, a constant $\sigma_\text{AH}$. Changing the temperature changes $\rho_{xx}$ through inelastic scattering (phonons, magnons or electron–electron collisions), which is the basis of the Tian–Ye–Jin analysis:

$$\rho_\text{AH} = a\,\rho_{xx0} + b\,\rho_{xx}^2,$$

where $\rho_{xx0}$ is the residual resistivity and $b$ (in Ω$^{-1}$cm$^{-1}$) is the intrinsic anomalous Hall conductivity. In the full Tian–Ye–Jin form the side-jump term is $\beta\rho_{xx0}^2$, which is a constant for one sample, so within one sample the intercept $a\rho_{xx0}$ collects skew scattering and side jump together. Because $M$ also changes with temperature, $\rho_\text{AH}$ is first normalised by $M_s(T)/M_s(0)$.
""" + "\n" + ("Assumptions for the synthetic temperature series, which is a separate example from section 2: an empirical M_s(T) = M_s(0) [1 - (T/T_M)^2]^(1/2) with T_M = 13.5 K, rho_xx(T) = rho0 + A T^2 with A = 0.25 microohm cm / K^2, intrinsic sigma = 300 per ohm per cm, skew coefficient a = 0.005, 1 % noise.") + r"""
""")

code(r"""
T_M, SIG_INT, A_SKEW = 13.5, 300.0, 0.005
T = np.array([0.04, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
ms = np.sqrt(1 - (T / T_M) ** 2)
rho_xx_T = RHO0 + 0.25 * T**2
rho_AH_T = ms * (A_SKEW * RHO0 + SIG_INT * 1e-6 * rho_xx_T**2) * (1 + rng.normal(0, 0.01, T.size))

y = rho_AH_T / ms                                   # normalise by the magnetisation
X = np.column_stack([np.full(T.size, RHO0), rho_xx_T**2])
(a_fit, b_fit), *_ = np.linalg.lstsq(X, y, rcond=None)
print(f"skew coefficient a = {a_fit:.4f} (true {A_SKEW}); intrinsic sigma = b = {b_fit * 1e6:.0f} per ohm per cm (true {SIG_INT})")

fig, ax = plt.subplots(figsize=(5.5, 3.8))
ax.plot(rho_xx_T**2, y, "o", label="synthetic data")
xx = np.linspace(0, rho_xx_T.max()**2, 10)                    # extend to zero to show the extrapolation
ax.plot(xx, a_fit * RHO0 + b_fit * xx, "-", label="fit: $a\\rho_{xx0} + b\\rho_{xx}^2$")
ax.set(xlabel=r"$\rho_{xx}^2$ ($\mu\Omega^2$ cm$^2$)", ylabel=r"$\rho_\mathrm{AH} M_s(0)/M_s(T)$ ($\mu\Omega$ cm)")
ax.legend(); plt.show()
assert abs(b_fit * 1e6 / SIG_INT - 1) < 0.1
""")

md(r"""
The slope gives the intrinsic conductivity to a few per cent, but the intercept, and with it the skew-scattering coefficient $a$, is poorly determined: it comes out about 20 % off here. The reason is visible in the plot, which now extends to $\rho_{xx}^2 = 0$: the intercept is a long extrapolation from data that start near $\rho_{xx}^2 \approx 8000$. The method only works if $\rho_{xx}$ changes enough with temperature, and a very clean crystal with little inelastic scattering below $T_M$ gives a short lever arm. One can then vary the residual resistivity instead, through samples of different purity, which is exactly where a crystal grower's control of quality becomes a measurement tool.

## 5. Quantum oscillations: from a field sweep to Fermi-surface size, mass and crystal quality

**Mechanism.** In a field $B$ the electron orbits are quantised (Landau levels), and every time a Landau tube passes through the Fermi surface the density of states at $E_F$ oscillates. Magnetotransport therefore oscillates periodically in $1/B$ (Shubnikov–de Haas). The frequency is fixed by the extremal cross-section $A_k$ of the Fermi surface perpendicular to $B$ (the Onsager relation):

$$F = \frac{\hbar}{2\pi e}A_k.$$

The amplitude follows the Lifshitz–Kosevich (LK) form

$$\frac{\Delta\rho}{\rho} \propto \sqrt{B}\;R_T\,R_D\,\cos\!\left(\frac{2\pi F}{B} + \phi\right), \qquad R_T = \frac{X}{\sinh X}, \quad X = \frac{2\pi^2 k_B T m^*}{\hbar e B}, \qquad R_D = \exp\!\left(-\frac{2\pi^2 k_B T_D m^*}{\hbar e B}\right).$$

Thermal smearing of the Fermi edge ($R_T$) gives the effective mass $m^*$ from the temperature dependence. Impurity scattering broadens the Landau levels by $\hbar/2\tau$, which acts like an extra temperature, the Dingle temperature $T_D = \hbar/(2\pi k_B\tau)$. $R_D$ gives $T_D$ from the field dependence. A clean crystal has a small $T_D$ and a long mean free path $\ell = v_F\tau$. This is how high-field measurements grade a crystal grower's work. The constant $2\pi^2 k_B m_e/(\hbar e)$ is 14.69 T/K.
""" + "\n" + ("Assumptions (invented, not NdAlGe values): one pocket with F = 150 T, m* = 0.25 m_e and T_D = 2 K, relative amplitude prefactor 0.02, smooth background rho0 (1 + 0.0004 B^2), fields 3 to 17.5 T, temperatures 0.3 to 12 K, noise 2e-5 of rho.") + "\n\n" + ("Neither NdAlGe paper reports Shubnikov-de Haas or de Haas-van Alphen oscillations, although the PRB cites unusual quantum oscillations in the related compound NdAlSi. This section is therefore a proposed method, not a claim about NdAlGe.") + r"""
""")

functions("`lk_amplitude` and `lk_sweep` in `quantum_oscillations/oscillations.py`.")
code(r"""
from quantum_oscillations.oscillations import LK, lk_sweep, dominant_frequency, mass_fit, lk_temperature, dingle_fit

F_TRUE, MSTAR_TRUE, TD_TRUE = 150.0, 0.25, 2.0
print(f"2 pi^2 k_B m_e / (hbar e) = {LK:.3f} T/K")
B_qo = np.linspace(3, 17.5, 6000)
temps = [0.3, 1.5, 3, 4.5, 6, 8, 10, 12]
sweeps = {}
for Tk in temps:
    sweeps[Tk] = lk_sweep(B_qo, Tk, rng, F_TRUE, MSTAR_TRUE, TD_TRUE, RHO0)

fig, ax = plt.subplots(figsize=(8, 3.6))
for Tk in temps[::2]:
    ax.plot(B_qo, sweeps[Tk], lw=0.8, label=f"{Tk} K")
ax.set(xlabel="B (T)", ylabel=r"$\rho_{xx}$ ($\mu\Omega$ cm)"); ax.legend(); plt.show()
""")

md(r"""
**Step 1: background and the 1/B grid.** Fit and divide out a smooth polynomial in $B$, then interpolate onto points equally spaced in $1/B$, because the oscillation is periodic in $1/B$, not in $B$.

**Step 2: Fourier transform.** A Hann window reduces leakage. The peak of the spectrum gives $F$, which the Onsager relation turns into an area, here for a circular cross-section $A_k = \pi k_F^2$.
""")

functions("`dominant_frequency` in `quantum_oscillations/oscillations.py` (`oscillatory_part`, `to_inverse_field`, `spectrum`).")
code(r"""
F_fit, inv, y0, freq, amp = dominant_frequency(B_qo, sweeps[0.3])
A_k = 2 * np.pi * E * F_fit / HBAR                 # m^-2
k_F = np.sqrt(A_k / np.pi)
print(f"F = {F_fit:.1f} T (true {F_TRUE});  A_k = {A_k:.3e} m^-2;  k_F = {k_F * 1e-10:.4f} per angstrom")
assert abs(F_fit / F_TRUE - 1) < 0.01

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].plot(inv, y0, lw=0.7); ax[0].set(xlabel=r"$1/B$ (T$^{-1}$)", ylabel=r"$\Delta\rho/\rho$")
ax[1].plot(freq, amp); ax[1].set(xlim=(0, 600), xlabel="frequency (T)", ylabel="FFT amplitude")
plt.tight_layout(); plt.show()
""")

md(r"""
**Step 3: effective mass from the temperature dependence.** Take the FFT amplitude at $F$ over a fixed field window for each temperature. Over that window, $X$ is evaluated at the mean inverse field, $1/B_\text{eff} = \frac{1}{2}(1/B_1 + 1/B_2)$, and the amplitudes are fitted with $A_0\,X/\sinh X$ with $m^*$ free.
""")

functions("`mass_fit` in `quantum_oscillations/oscillations.py`.")
code(r"""
fit = mass_fit(B_qo, sweeps, temps, F_fit, B1=8.0, B2=17.5)
amps, B_eff, A0_fit, m_fit = fit["amps"], fit["B_eff"], fit["A0"], fit["mstar"]
print(f"m* = {m_fit:.3f} +/- {fit["mstar_err"]:.3f} (statistical) m_e  (true {MSTAR_TRUE})  at B_eff = {B_eff:.1f} T")
print(f"the fitted mass {m_fit:.4f} m_e is {100 * (1 - m_fit / MSTAR_TRUE):.1f} % below the input {MSTAR_TRUE:.4f} m_e")
assert abs(m_fit / MSTAR_TRUE - 1) < 0.05

fig, ax = plt.subplots(figsize=(5.5, 3.6))
Tf = np.linspace(0.05, 13, 100)
ax.plot(temps, amps, "o", label="FFT amplitude")
ax.plot(Tf, lk_temperature(Tf, A0_fit, m_fit, B_eff), "-", label=f"LK fit, m* = {m_fit:.3f} m$_e$")
ax.set(xlabel="T (K)", ylabel="amplitude (arb.)"); ax.legend(); plt.show()
""")

md(r"""
The mass comes out a few per cent low, and the cell below accounts for the whole bias. The FFT over 8 to 17.5 T weights the high-field end more, where the amplitude is largest, and the amplitude-weighted field is higher than the mean inverse field. That shift alone explains only part of the bias. The rest comes from the weighting itself changing with temperature, because the thermal damping is stronger at low field and moves the weight further towards high field as the temperature rises. Fitting the LK form to the window integral of the noise-free amplitude, which keeps both effects, reproduces the bias found above. Narrowing the window, or fitting the full LK expression to the oscillations themselves, reduces it. It is worth knowing about, because published masses are often quoted to two decimal places.
""")

code(r"""
from scipy.optimize import curve_fit
from quantum_oscillations.oscillations import lk_amplitude
x_inv = np.linspace(1 / 17.5, 1 / 8.0, 4001); w_h = np.hanning(x_inv.size)
A_cold = lk_amplitude(1 / x_inv, 1e-6, MSTAR_TRUE, TD_TRUE)
B_w = 1 / (np.trapezoid(w_h * x_inv * A_cold, x_inv) / np.trapezoid(w_h * A_cold, x_inv))
print(f"mean inverse field B_eff = {B_eff:.2f} T, amplitude-weighted field = {B_w:.2f} T, "
      f"shift alone predicts {100 * (B_eff / B_w - 1):.1f} %")
A_win = np.array([np.trapezoid(w_h * lk_amplitude(1 / x_inv, Tk, MSTAR_TRUE, TD_TRUE), x_inv) for Tk in temps])
(_, m_win), _ = curve_fit(lambda T, A0, m: lk_temperature(T, A0, m, B_eff), np.array(temps), A_win, p0=(A_win[0], 0.3))
print(f"window integral predicts {100 * (m_win / MSTAR_TRUE - 1):.1f} %, the fit to the synthetic data gave {100 * (m_fit / MSTAR_TRUE - 1):.1f} %")
""")

md(r"""
The numbers printed above close the account. The fixed-window bias is a property of the method, not of the noise.

**Step 4: Dingle temperature from the field dependence.** For a single frequency, the envelope of the oscillation is the modulus of the *analytic signal*: add to $y$ an imaginary part equal to its Hilbert transform (every Fourier component shifted by 90°), so that $y = A\cos\varphi$ becomes $A e^{i\varphi}$ and $|{\cdot}|$ gives $A$. Remove the known $\sqrt{B}$ and $R_T$ factors, and a Dingle plot of $\ln[\Delta\rho/(\rho\sqrt{B}R_T)]$ against $1/B$ is a straight line with slope $-14.69\,(m^*/m_e)\,T_D$. The ends of the record are dropped, because the Hilbert transform of a finite record is distorted there.

Note that the slope fixes the product $m^*T_D$. Any bias in $m^*$ from step 3 therefore passes straight into $T_D$, which is why the product is also printed.

**From the Dingle temperature to crystal quality.** The quantum lifetime is $\tau = \hbar/(2\pi k_BT_D)$, the Fermi velocity is $v_F = \hbar k_F/m^*$, and the quantum mean free path is $\ell = v_F\tau$. It is shorter than the transport mean free path, because the Dingle temperature counts every scattering event while transport is hardly affected by small-angle scattering.
""")

functions("`dingle_fit` in `quantum_oscillations/oscillations.py`.")
code(r"""
Tk = 0.3
dingle_line = dingle_fit(B_qo, sweeps[Tk], Tk, m_fit, B_lo=4, B_hi=15)
slope, intercept, TD_fit = dingle_line["slope"], dingle_line["intercept"], dingle_line["TD"]
tau = HBAR / (2 * np.pi * KB * TD_fit)
v_F = HBAR * k_F / (m_fit * ME)
print(f"m* T_D = {-slope / LK:.3f} K m_e (true {MSTAR_TRUE * TD_TRUE:.3f});  T_D = {TD_fit:.2f} K with the fitted m* (true {TD_TRUE})")
print(f"tau = {tau * 1e12:.2f} ps;  v_F = {v_F:.3e} m/s;  quantum mean free path = {v_F * tau * 1e9:.0f} nm")

fig, ax = plt.subplots(figsize=(5.5, 3.6))
ax.plot(dingle_line["inv_b"][::40], dingle_line["y"][::40], "o", ms=3, label="Hilbert envelope (every 40th point)")
ax.plot(dingle_line["inv_b"], slope * dingle_line["inv_b"] + intercept, "-", label=f"slope gives T$_D$ = {TD_fit:.2f} K")
ax.set(xlabel=r"$1/B$ (T$^{-1}$)", ylabel=r"$\ln[\Delta\rho/(\rho\sqrt{B}R_T)]$"); ax.legend(); plt.show()
assert abs(-slope / LK / (MSTAR_TRUE * TD_TRUE) - 1) < 0.02
assert abs(TD_fit / TD_TRUE - 1) < 0.1
""")

md(r"""
All three Fermi-surface quantities come back: the frequency, the mass and the product $m^*T_D$ (to better than 1 %); $T_D$ itself inherits the few-per-cent bias of $m^*$. A Dingle temperature of 2 K corresponds, for this light pocket, to a quantum mean free path of about 200 nm.

**The pocket is a test signal, not a model of NdAlGe.** The cell below estimates the transport mean free path of the crystal whose numbers sections 1 to 3 borrow. One band with the published $R_0$ and $\rho_0 = 91$ μΩ cm gives a few nanometres, about forty times shorter than the pocket's 190 nm. At that mean free path the Dingle factor at 17.5 T would be far too small to see. In line with this, Yang *et al.*, Phys. Rev. Materials **7**, 034202 (2023), arXiv:2301.04893, observe no quantum oscillations in flux-grown NdAlGe at the temperatures and fields where NdAlSi shows them, and they relate this to a shorter mean free path.
""" + "\n" + ("One band with an isotropic mean free path. A small pocket can have a longer mean free path than the average, which this estimate cannot exclude.") + r"""
""")

code(r"""
n_h = 1 / (R0_TRUE * 1e-6 * E)                       # m^-3, one band, from R0 in cm^3/C
kF_band = (3 * np.pi**2 * n_h) ** (1 / 3)
l_tr = HBAR * kF_band / (n_h * E**2 * RHO0 * 1e-8)  # RHO0 in microohm cm -> ohm m
kF_pocket = np.sqrt(2 * E * F_TRUE / HBAR)
v_pocket = HBAR * kF_pocket / (MSTAR_TRUE * ME)
TD_short = HBAR * v_pocket / (2 * np.pi * KB * l_tr)
print(f"one-band transport mean free path {l_tr * 1e9:.1f} nm;  the pocket at that path: T_D = {TD_short:.0f} K, "
      f"Dingle factor at 17.5 T = {np.exp(-LK * MSTAR_TRUE * TD_short / 17.5):.0e} (against {np.exp(-LK * MSTAR_TRUE * TD_TRUE / 17.5):.2f} at T_D = 2 K)")
""")

md(r"""
The test of the method therefore stands, but section 5 gives no Dingle temperature that NdAlGe floating-zone crystals could show at these fields.

The 200 nm of the test pocket can still be set against Sr$_2$RuO$_4$. For comparison, Bobowski *et al.* (2019) write that a superconducting transition close to the intrinsic 1.50 K in Sr$_2$RuO$_4$ corresponds to "the mean free path exceeding 1 µm" (Bobowski *et al.*, Condens. Matter **4**, 6, 2019, arXiv:1811.02634), a transport mean free path. Section 6 puts numbers on that statement with the de Haas–van Alphen mean free paths of Kikugawa *et al.* (2004).

The Fermi-surface areas from quantum oscillations also have to account for every carrier in the crystal, which is Luttinger's theorem. With one invented pocket that test cannot be made honestly here, and section 6 makes it on the three measured Fermi-surface sheets of Sr$_2$RuO$_4$ instead.
""")

md(r"""
## 6. Checking these methods on Sr$_2$RuO$_4$, with the numbers of a La-doping study

Sections 1 to 5 test each method on synthetic data, where the answer is known by construction. A stronger test uses a material whose answers have been measured and published, and Sr$_2$RuO$_4$ is the natural choice. It is a layered metal with three almost cylindrical Fermi-surface sheets, one hole-like (α) and two electron-like (β and γ), all mapped by de Haas–van Alphen (dHvA) measurements on floating-zone crystals. Kikugawa *et al.*, Phys. Rev. B **70**, 060508 (2004), arXiv:cond-mat/0403337, doped it with La. For one series of crystals it reports the superconducting $T_c$, the residual resistivity $\rho_{ab0}$ and the dHvA mean free paths. This section feeds those numbers, with published Fermi-surface sizes and masses, through the relations of section 5 and asks whether they agree with one another.
""" + "\n" + ("Sources. Kikugawa et al. (2004) is cited from arXiv:cond-mat/0403337v1, with the journal reference of its DOI record. The Fermi wavevectors are from Table I of Bergemann et al., Phys. Rev. Lett. 84, 2662 (2000), arXiv:cond-mat/9909027. The cyclotron masses 3.4, 7.5 and 14.6 m_e and the measured Sommerfeld coefficient of 37.4 mJ/(K^2 mol) are as quoted in the text of Merino and McKenzie, Phys. Rev. B 62, 2416 (2000), arXiv:cond-mat/0003197, who take them from Mackenzie et al., J. Phys. Soc. Jpn. 67, 385 (1998). The masses 7 and 16 m_e are the dHvA values quoted by Tamai et al., Phys. Rev. X 9, 021048 (2019), arXiv:1812.06531, next to their own photoemission values of 6.1 and 17.3 m_e. The lattice parameters a = 3.86358 A and c = 12.7155 A are from entry 1008660 of the Crystallography Open Database, which records the neutron study of Huang et al., J. Solid State Chem. 112, 355 (1994), and places its entries in the public domain. The entry does not state its temperature, and it is taken here to be the 10 K cell of that study because it is the smaller of its two cells. Values described as read off a graph are taken by eye from the figures of the arXiv version.") + r"""

### 6a. Fermi-surface areas and Luttinger's theorem

**Mechanism.** Each sheet is a cylinder along $k_z$ whose cross-section is almost a circle of mean radius $k_{00}$. Its dHvA frequency then follows from the Onsager relation of section 5,

$$F = \frac{\hbar}{2\pi e}\,\pi k_{00}^2 = \frac{\hbar k_{00}^2}{2e}.$$

Each RuO$_2$ layer holds one Ru ion per square of side $a$, which makes its two-dimensional Brillouin zone a square of area $(2\pi/a)^2$. A sheet enclosing an area $A$ therefore holds $n = 2A/(2\pi/a)^2$ carriers per Ru, where the factor 2 counts the two spin directions. Luttinger's theorem states that interactions do not change the volume enclosed by the Fermi surface, however strong they are. The three sheets must therefore account for the four 4d electrons of Ru$^{4+}$. Because the α sheet is hole-like, its band holds $2 - n_\alpha$ electrons, and the test is

$$(2 - n_\alpha) + n_\beta + n_\gamma = 4.$$
""" + "\n" + ("The cross-sections are assumed to be circles of radius k00. The warping terms in Table I of Bergemann et al. are at most about 0.6 % of k00, and the area averaged along the cylinder, which is what Luttinger's theorem counts, differs from pi k00^2 only in second order in them.") + r"""
""")

functions("`onsager_frequency` and `carriers_per_ru` in `quantum_oscillations/sr2ruo4.py`.")
code(r"""
from scipy.special import digamma
from scipy.optimize import brentq


from quantum_oscillations.sr2ruo4 import (A_SRO, C_SRO, K00, onsager_frequency, carriers_per_ru,
                                          sommerfeld_per_me, isotropic_rho0)

F_sro = {s: onsager_frequency(k) for s, k in K00.items()}
n_sro = {s: carriers_per_ru(k, A_SRO) for s, k in K00.items()}
electrons = (2 - n_sro["alpha"]) + n_sro["beta"] + n_sro["gamma"]
read_off = {"alpha": 0.216, "beta": 0.900}         # Kikugawa et al. (2004), Fig. 3(a) at y = 0, read off the graph
for s in K00:
    kind = "holes" if s == "alpha" else "electrons"
    line = f"{s:5s}: F = {F_sro[s] / 1e3:6.2f} kT, {n_sro[s]:.3f} {kind} per Ru"
    if s in read_off:
        line += f"  (Fig. 3(a): about {read_off[s]:.3f}, ratio {read_off[s] / n_sro[s]:.3f})"
    print(line)
print(f"Luttinger count: (2 - n_alpha) + n_beta + n_gamma = {electrons:.3f} electrons per Ru (Ru4+ has 4)")
sig_count = np.sqrt(sum((2 * 0.01 * n_sro[s]) ** 2 for s in K00))   # n scales as k^2, 1 % on each k00
print(f"with 1 % on each k00, independently: {electrons:.2f} +- {sig_count:.2f}, which is {(electrons - 4) / sig_count:.1f} sigma from 4")
assert abs(electrons - 4) < 0.1
""")

md(r"""
The three frequencies come out at 3.06, 12.8 and 18.7 kT, and the sheets hold 0.221 holes, 0.922 electrons and 1.351 electrons per Ru. Together they make 4.05 electrons, which satisfies Luttinger's theorem to about 1 %. With an uncertainty of 1 % on each $k_{00}$, about half the 2 % offset discussed below, the count is $4.05 \pm 0.03$, within two standard deviations of 4. That is a strong statement for a metal whose quasiparticles are several times heavier than free electrons, because it means the correlations reshape the bands without changing the number of states they enclose. The values in Fig. 3(a) of the 2004 paper for the undoped crystal lie about 2 % below these for both sheets. The paper's Fig. 2 shows where the offset comes from, at least for the α sheet. Its α peak for the undoped crystal sits at about 2.98 kT, read off the graph, which is 2.4 % below the 3.06 kT that $k_{00}$ gives, and that frequency alone gives 0.215 holes per Ru. The offset therefore lies in the measured areas, or in the field scale of the measurement, and not in the lattice parameter, which would have to be 1 % smaller than the measured one to explain it. The same figure shows the α sheet shrinking and the β sheet growing as La is added, which is what one extra electron per La ion predicts, and the paper's tight-binding calculation for a rigid shift of the Fermi level reproduces it without free parameters.
""" + "\n" + ("The 2 % offset and the 2.98 kT peak position rest on values read off graphs, and the lattice parameter used in the paper is not stated in its text.") + r"""

### 6b. The Sommerfeld coefficient from the cyclotron masses

**Mechanism.** A two-dimensional band with effective mass $m^*$ has a constant density of states $m^*/(\pi\hbar^2)$ per unit area, spin included, however large its Fermi surface is. The electronic specific heat is $C = \gamma T$ with $\gamma = (\pi^2/3)k_B^2\,g(E_F)$. Per mole of formula units each RuO$_2$ layer contributes an area $N_A a^2$, and the three sheets add up to

$$\gamma = \frac{\pi N_A k_B^2 a^2}{3\hbar^2}\,\left(m^*_\alpha + m^*_\beta + m^*_\gamma\right),$$

which is about 1.47 mJ mol$^{-1}$ K$^{-2}$ per electron mass. The cyclotron masses, found from the temperature dependence of the oscillation amplitude as in step 3 of section 5, therefore predict a thermodynamic quantity that is measured in an entirely different experiment.
""" + "\n" + ("The c-axis dispersion of each sheet is neglected, which gives a density of states m*/(pi hbar^2) per sheet and layer with m* the cyclotron mass, whatever the in-plane shape of the sheet. Merino and McKenzie justify this relation between the cyclotron mass and the density of states for layered metals.") + "\n\n" + ("The published masses differ between sources. The dHvA values for the beta and gamma sheets differ by up to about 10 % (7.5 and 14.6 m_e as quoted by Merino and McKenzie, 7 and 16 m_e as quoted by Tamai et al.), and the photoemission values of 6.1 +/- 1.0 and 17.3 +/- 2.0 m_e lie up to about 20 % from the first set. The code shows all three sets. For the alpha sheet the value used is 3.4 m_e, as given by Bergemann et al. (2000) and Merino and McKenzie.") + r"""
""")

functions("`sommerfeld_per_me` in `quantum_oscillations/sr2ruo4.py`.")
code(r"""
gamma_per_me = sommerfeld_per_me(A_SRO)             # mJ/(mol K^2) per electron mass
print(f"2D Sommerfeld coefficient: {gamma_per_me:.3f} mJ/(mol K^2) per m_e")
mass_sets = {"dHvA, as quoted by Merino and McKenzie": (3.4, 7.5, 14.6),
             "dHvA, beta and gamma as quoted by Tamai et al.": (3.4, 7.0, 16.0),
             "photoemission (Tamai et al.), alpha from dHvA": (3.4, 6.1, 17.3)}
for label, m in mass_sets.items():
    parts = ", ".join(f"{gamma_per_me * x:.1f}" for x in m)
    print(f"{label:48s}: gamma = {gamma_per_me * sum(m):.1f} mJ/(mol K^2)  (alpha, beta, gamma sheets: {parts})")
print("measured: 37.4 (quoted by Merino and McKenzie); about 38.5 for y = 0 in Fig. 3(c) of Kikugawa et al., read off the graph")
assert abs(gamma_per_me * 25.5 / 37.4 - 1) < 0.05
""")

md(r"""
With the masses 3.4, 7.5 and 14.6 $m_e$ the prediction is 37.5 mJ mol$^{-1}$ K$^{-2}$, against 37.4 measured, and the other two sets give 38.8 and 39.4. The γ sheet alone supplies more than half of the total, and the 2004 paper notes that this largest mass enhancement, together with its low-q susceptibility, is why the γ sheet is usually assumed to dominate the superconductivity. The paper's Fig. 3(c) gives its own sheet contributions for the undoped crystal, about 4.6, 9.5 and 24.7 mJ mol$^{-1}$ K$^{-2}$ read off the graph, which favour the 7 and 16 $m_e$ set. Merino and McKenzie obtain 36.7 from the same masses, 2 % below the value found here, which corresponds to a 1 % smaller lattice parameter. Within the spread of the published masses, the dHvA masses and the specific heat agree, a test that the synthetic pocket of section 5 could not provide.

### 6c. What the Dingle damping says about the La-doped crystals

**Mechanism.** Section 5 wrote the Dingle factor with a temperature, $R_D = \exp[-2\pi^2 k_B T_D m^*/(\hbar e B)]$. The 2004 paper writes the same factor geometrically, $R_D = \exp(-\pi r_c/\ell)$, where $r_c = \hbar k_F/eB$ is the cyclotron radius and $\ell$ the mean free path. The two forms are identical when

$$T_D = \frac{\hbar v_F}{2\pi k_B\,\ell}, \qquad v_F = \frac{\hbar k_F}{m^*},$$

because $\ell = v_F\tau$ and $T_D = \hbar/(2\pi k_B\tau)$. For the α sheet the paper finds $\ell = 990 \pm 100$ nm in pure Sr$_2$RuO$_4$ and $76 \pm 9$ nm at $y = 0.06$. Both are evaluated at 15 T, the field of the oscillations shown in the paper's Fig. 2.

The mean free path can also be turned into a residual resistivity. If every sheet had the same $\ell$, each cylinder would add a sheet conductance $(e^2/h)\,k_F\ell$ to every RuO$_2$ layer, and with the layers $d = c/2$ apart

$$\rho_0 = \frac{h}{e^2}\,\frac{d}{\ell\,\sum_i k_{F,i}}.$$
""" + "\n" + ("The alpha-sheet mass is taken as 3.4 m_e and its Fermi wavevector as k00. The resistivity estimate assumes the same mean free path on all three sheets and a free-electron sheet conductance for each.") + r"""
""")

functions("`isotropic_rho0` in `quantum_oscillations/sr2ruo4.py`.")
code(r"""
B_DINGLE, M_ALPHA = 15.0, 3.4
k_a = K00["alpha"]
r_c = HBAR * k_a / (E * B_DINGLE)
v_Fa = HBAR * k_a / (M_ALPHA * ME)
dingle = {}
for y_la, ell in [(0.0, 990e-9), (0.06, 76e-9)]:
    R_geom = np.exp(-np.pi * r_c / ell)
    T_D = HBAR * v_Fa / (2 * np.pi * KB * ell)
    R_temp = np.exp(-LK * M_ALPHA * T_D / B_DINGLE)           # the form used in section 5
    rho_iso = isotropic_rho0(ell, sum(K00.values()), C_SRO)                     # microohm cm
    dingle[y_la] = (ell, T_D, rho_iso)
    print(f"y = {y_la:.2f}: l = {ell * 1e9:4.0f} nm, r_c = {r_c * 1e9:.0f} nm at {B_DINGLE:.0f} T, "
          f"R_D = {R_geom:.2e} (temperature form {R_temp:.2e}), T_D = {T_D:.2f} K, isotropic rho_0 = {rho_iso:.2f} microohm cm")
    assert np.isclose(R_geom, R_temp, rtol=1e-6)
print(f"loss of amplitude between y = 0 and 0.06 at {B_DINGLE:.0f} T: a factor {np.exp(-np.pi * r_c / 990e-9) / np.exp(-np.pi * r_c / 76e-9):.0f}")
print(f"gamma sheet: k_F / k_F(alpha) = {K00['gamma'] / k_a:.2f}, so its cyclotron radius is {K00['gamma'] / k_a:.2f} times larger at the same field")
rho_fig = {0.0: 0.10, 0.06: 1.39}   # Kikugawa et al. (2004), Fig. 1 and right inset of Fig. 2, read off the graphs
rho_l = lambda l: isotropic_rho0(l, sum(K00.values()), C_SRO)
for y_la, ell, err in [(0.0, 990e-9, 100e-9), (0.06, 76e-9, 9e-9)]:
    lo, hi = rho_l(ell + err), rho_l(ell - err)
    print(f"y = {y_la:.2f}: isotropic rho_0 = {rho_l(ell):.2f} ({lo:.2f} to {hi:.2f}) microohm cm, "
          f"against about {rho_fig[y_la]:.2f} read off the paper's figures")
    assert lo - 0.03 < rho_fig[y_la] < hi + 0.03
""")

md(r"""
At 15 T the α orbit has a cyclotron radius of 134 nm. The Dingle factor is 0.65 for the pure crystal and $4\times10^{-3}$ at $y = 0.06$, which alone costs a factor of 160 in signal and is why the doped crystals need the highest fields and the lowest temperatures. The right inset of the paper's Fig. 2 shows a larger loss, about a factor of 2000 read off the graph, which would correspond to the same Dingle factor at an effective field of about 10 T, and the paper does not state its field window. In temperature units the pure crystal has $T_D \approx 0.13$ K and the doped one 1.7 K, close to the 2 K chosen for the synthetic pocket of section 5. The γ sheet has 2.5 times the Fermi wavevector of the α sheet and therefore 2.5 times its cyclotron radius at the same field. With a comparable mean free path its damping exponent is 2.5 times larger, which is one reason its signal is the first to vanish, already at $y = 0.02$ in the paper.

The isotropic estimate gives $\rho_0 \approx 0.10$ μΩ cm for the pure crystal and 1.3 μΩ cm at $y = 0.06$, or 1.15 to 1.46 μΩ cm within the quoted error of the mean free path. The paper does not list these residual resistivities in its text, but its Fig. 1 and the right inset of its Fig. 2 put them at about 0.1 and 1.4 μΩ cm, read off the graphs. The simple estimate therefore reproduces the paper's statement that the Dingle and resistive mean free paths agree within error. The rate $d\rho_{ab0}/dy \approx 40$ μΩ cm per unit $y$ describes only the start of the doping series, and extrapolating it to $y = 0.06$ would give 2.4 μΩ cm, well above the 1.4 μΩ cm of the figures.
""" + "\n" + ("The residual resistivities of about 0.1 and 1.4 microohm cm at y = 0 and 0.06 are taken by eye from Fig. 1 and the right inset of Fig. 2 of the 2004 paper. The paper defers the definition of the isotropic mean-free-path approximation to its references 4 and 6, and the layer spacing d = c/2 used here reproduces both values.") + r"""

### 6d. Abrikosov–Gor'kov pair breaking, calibrated on the 2004 data

**Mechanism.** In a conventional s-wave superconductor non-magnetic impurities hardly change $T_c$ (Anderson's theorem), because scattering only mixes states that carry the same sign of the gap. In an unconventional superconductor the gap averages to zero over the Fermi surface, and every scattering event breaks pairs. The pair-breaking theory of Abrikosov and Gor'kov then gives

$$\ln\frac{T_{c0}}{T_c} = \psi\!\left(\frac{1}{2} + \frac{\hbar}{4\pi k_B T_c\,\tau}\right) - \psi\!\left(\frac{1}{2}\right),$$

where $\psi$ is the digamma function and $T_{c0}$ the transition temperature of a perfect crystal. By the Drude relation $\rho_0 = m^*/(ne^2\tau)$, and because scattering rates add (Matthiessen's rule), the impurity scattering rate is proportional to the residual resistivity, $1/\tau = (1/\tau_c)\,(\rho_0/\rho_c)$, where $\rho_c$ is the resistivity at which superconductivity disappears.

Two limits characterise the curve. As $T_c \to 0$ the argument of $\psi$ grows without bound. Using $\psi(\tfrac{1}{2} + x) \to \ln x$ and $\psi(\tfrac{1}{2}) = -\gamma_E - 2\ln 2$, the equation then gives the critical rate

$$\frac{\hbar}{2\tau_c} = \frac{\pi}{2}\,e^{-\gamma_E}\,k_B T_{c0} \approx 0.882\,k_B T_{c0}.$$

For weak scattering $\psi(\tfrac{1}{2} + x) - \psi(\tfrac{1}{2}) \approx \psi'(\tfrac{1}{2})\,x = (\pi^2/2)\,x$, and the initial suppression is

$$\Delta T_c \approx \frac{\pi\hbar}{8k_B\tau}, \qquad \frac{dT_c}{d\rho_0} = -\frac{\pi^2 e^{-\gamma_E}}{8}\,\frac{T_{c0}}{\rho_c} \approx -0.69\,\frac{T_{c0}}{\rho_c}.$$

The paper gives $\rho_c \approx 1.1$ μΩ cm, the same for La and for the other impurities and defects it compares, together with the initial rates $dT_c/dy \approx -40$ K and $d\rho_{ab0}/dy \approx 40$ μΩ cm per unit $y$. Their ratio is $-1.0$ K per μΩ cm. Once $T_{c0}$ and $\rho_c$ are chosen, the formula above fixes the initial slope with no further freedom, and the 2004 paper's inset already draws that curve. The comparison below therefore tests whether the two rounded rates are consistent with the Abrikosov–Gor'kov form through those two inputs, and nothing more. The code solves the full equation with `scipy.special.digamma`, checks both limits numerically and compares the slope with that ratio.
""" + "\n" + ("The pair-breaking rate is assumed to be proportional to the scattering rate that sets the residual resistivity, with the same constant for every sheet and every dopant. Scattering is also assumed to be isotropic, and the order parameter to average to zero over the Fermi surface.") + r"""
""")

functions("`ag_residual` and `tc_ag` in `quantum_oscillations/pair_breaking.py`.")
code(r"""
from scipy.optimize import brentq
from quantum_oscillations.pair_breaking import RHO_C, ag_residual, tc_ag

slope_measured = -40 / 40       # (dTc/dy) / (d rho_ab0 / dy), K per microohm cm
for tc0 in (1.50, 1.44):
    h = 1e-4
    slope_num = (tc_ag(h, tc0) - tc0) / h
    slope_an = -np.pi**2 * np.exp(-np.euler_gamma) / 8 * tc0 / RHO_C
    near = [tc_ag(f * RHO_C, tc0) for f in (0.99, 0.999)]
    print(f"Tc0 = {tc0:.2f} K: initial slope {slope_num:.3f} K per microohm cm (analytic {slope_an:.3f}, measured ratio {slope_measured:.1f}); "
          f"Tc at 0.99 and 0.999 rho_c = {near[0]:.3f} and {near[1]:.3f} K (ratio {near[0] / near[1]:.2f}, sqrt(10) = {np.sqrt(10):.2f})")
    assert abs(slope_num / slope_an - 1) < 1e-3 and near[1] < 0.05 * tc0
rho_144 = brentq(lambda r: tc_ag(r, 1.50) - 1.44, 1e-6, RHO_C)
print(f"with Tc0 = 1.50 K, the measured Tc = 1.44 K of the undoped crystal needs rho_0 = {rho_144:.3f} microohm cm; "
      f"the isotropic estimate {dingle[0.0][2]:.2f} microohm cm gives Tc = {tc_ag(dingle[0.0][2], 1.50):.2f} K")
print(f"at rho_0 = 0.7 microohm cm (y = 0.02, where the gamma oscillations are lost): Tc = {tc_ag(0.7, 1.50):.2f} K")
t_grid = np.logspace(-6, 0, 600) * 1.50
assert np.all(ag_residual(t_grid, 1.001 * RHO_C, 1.50) < 0)   # no superconducting solution just above rho_c
print("check: the gap equation has no solution at any temperature for rho_0 = 1.001 rho_c")
la_fig1 = np.array([(0.09, 1.49), (0.31, 1.23), (0.65, 0.71), (1.17, 0.0)])   # Fig. 1 inset, La points, read off the graph

rho = np.linspace(0, 1.2, 241)
B_d = np.linspace(5, 20, 200)
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
ax[0].plot(rho, [tc_ag(r, 1.50) for r in rho], "k-", lw=1.8, label="AG, $T_{c0}$ = 1.50 K")
ax[0].plot(rho, [tc_ag(r, 1.44) for r in rho], "k--", lw=1.2, label="AG, $T_{c0}$ = 1.44 K")
ax[0].plot(rho[rho < 0.75], 1.50 + slope_measured * rho[rho < 0.75], ":", color="0.4", lw=1.5, label="initial rate from the paper, $-$1.0 K per μΩ cm")
ax[0].plot([rho_144], [1.44], "ko", ms=6, mfc="white", label="1.44 K placed on the 1.50 K curve")
ax[0].plot(la_fig1[:, 0], la_fig1[:, 1], "kD", ms=5, label="La-doped crystals, read off Fig. 1 inset")
ax[0].plot([RHO_C], [0], "ks", ms=6, label=r"$\rho_c$ = 1.1 μΩ cm")
ax[0].axvline(0.7, color="0.6", lw=0.8, ls="-.")
ax[0].text(0.72, 1.25, "γ oscillations\nlost (y = 0.02)", fontsize=8, color="0.3")
ax[0].set(xlabel=r"residual resistivity $\rho_{ab0}$ (μΩ cm)", ylabel="$T_c$ (K)", xlim=(0, 1.2), ylim=(0, 1.6),
          title="(a) pair breaking in Sr$_2$RuO$_4$")
ax[0].legend(fontsize=7.5, loc="lower left")
for (y_la, (ell, T_D, _)), ls in zip(dingle.items(), ("-", "--")):
    ax[1].semilogy(B_d, np.exp(-np.pi * HBAR * k_a / (E * B_d) / ell), "k" + ls,
                   label=f"y = {y_la:.2f}: ℓ = {ell * 1e9:.0f} nm, $T_D$ = {T_D:.2f} K")
ax[1].set(xlabel="B (T)", ylabel=r"Dingle factor $e^{-\pi r_c/\ell}$, α sheet", ylim=(1e-5, 1.5),
          title="(b) why doped crystals need high fields")
ax[1].legend(fontsize=7.5, loc="lower right")
plt.tight_layout()
plt.show()
""")

md(r"""
The full curve reaches zero at $\rho_c$, where the gap equation stops having a solution, and approaches it as a square root, since $T_c$ falls by $\sqrt{10}$ when the distance to $\rho_c$ shrinks tenfold. The initial slope is $-0.94$ K per μΩ cm for $T_{c0} = 1.50$ K and $-0.91$ for 1.44 K, against $-1.0$ from the paper's rounded rates. That agreement to 6 to 9 % is as good as two rates quoted as "∼40" allow. It means that La behaves as an ordinary pair breaker whose effect is fixed entirely by the resistivity it adds, which is the paper's conclusion that doping leaves the pairing strength unchanged.

**Which clean-limit transition temperature?** In the Abrikosov–Gor'kov formula $T_{c0}$ is the transition temperature of a crystal with no scattering at all, and the right value is 1.50 K, which Bobowski *et al.* (2019) give as the intrinsic transition temperature. The 1.44 K of the 2004 paper is the measured $T_c$ of its undoped crystal, which still has a small residual resistivity. Inverting the curve, 1.44 K corresponds to $\rho_0 \approx 0.06$ μΩ cm, and the 990 nm mean free path gave about 0.10 μΩ cm, which on the curve means 1.41 K. Both numbers place the undoped crystal a little way down the curve from 1.50 K rather than at its start. The paper's own Abrikosov–Gor'kov line in the inset of its Fig. 1 supports this choice. Read off the graph, it starts from about 1.5 K and stays within a few hundredths of a kelvin of the 1.50 K curve computed here, clearly above the 1.44 K curve at small $\rho_{ab0}$. In the same inset the undoped crystal sits at about 0.1 μΩ cm and 1.5 K, a resistive transition slightly above the 1.44 K quoted in the text, and the La-doped points read off that inset, plotted as diamonds, scatter about the computed curve. Taking 1.44 K as $T_{c0}$ would treat that crystal as perfect, lowering the whole curve and its initial slope by 4 %. Panel (b) shows the same physics from the quantum-oscillation side, because the 13-fold shorter mean free path at $y = 0.06$ lowers the Dingle factor at 15 T by a factor of about 160.
""")

md(r"""
### 6e. Tilting the field: what the warping of a cylinder does to the oscillations

**Mechanism.** The Fermi-surface sheets of Sr$_2$RuO$_4$ are cylinders along $k_z$, but not perfect ones, because electrons can hop weakly between the RuO$_2$ layers. Bergemann *et al.* (2000) write the Fermi wavevector of a sheet as a double Fourier series in the azimuth $\phi$ and in $\kappa = ck_z/2$, with $c$ the lattice parameter along the tetragonal axis. For the β sheet the two leading terms that depend on $\kappa$ are
$$k_F(\phi, \kappa) = k_{00} + k_{01}\cos\kappa + k_{41}\cos 4\phi\,\cos\kappa.$$
With the field along $c$, the cross-section at height $\kappa$ has area $\tfrac{1}{2}\oint k_F^2\,d\phi \approx \pi(k_{00} + k_{01}\cos\kappa)^2$, which is largest at $\kappa = 0$ and smallest at $\kappa = \pi$. Two extremal orbits therefore give two close frequencies, and the oscillations beat. When the field is tilted by $\theta$ from $c$, the plane of an orbit cuts the cylinder obliquely, and along the orbit $\kappa$ itself changes by $\kappa_F\tan\theta\cos(\phi - \phi_B)$, where $\kappa_F = ck_{00}/2$ and $\phi_B$ is the azimuth of the field. Averaging the warping around the orbit then turns $\cos\kappa$ into a Bessel function. To first order in the warping, the area of the cross-section through height $\kappa$ varies as $\cos\kappa$, with each warping term weighted by a Bessel function, and the extremal areas are
$$A_\pm = \frac{2\pi k_{00}}{\cos\theta}\left[\frac{k_{00}}{2} \pm \Big(k_{01}J_0(\kappa_F\tan\theta) + k_{41}\cos 4\phi_B\,J_4(\kappa_F\tan\theta)\Big)\right],$$
the β-sheet terms of equation (2) of Bergemann *et al.*, with the constant term written as $k_{00}/2$, which matches their on-axis frequency $\hbar k_{00}^2/(2e\cos\theta)$. At angles where the bracket in the round brackets vanishes, every cross-section has the same area to first order in the warping, the beats disappear and the amplitude peaks. These are the Yamaji angles. Their positions do not depend on the size of the warping, only on $\kappa_F$, the Fermi radius in units of the inverse layer spacing, and on the ratio $k_{41}/k_{01}$, which describes how the warping varies around the cylinder. The size of the warping comes instead from the beat frequency along $c$, $\Delta F = 2\hbar k_{00}k_{01}/e$.

**Known answers.** The areas are computed exactly, by slicing the warped cylinder with the tilted plane and summing the area of the resulting polygon, without the first-order expansion. Three checks follow. With no warping the area must be $\pi k_{00}^2/\cos\theta$. With the published warping, which is under 1 % of $k_{00}$, the exact splitting $A_+ - A_-$ must agree with the Bessel formula to a small fraction of the 320 T splitting along $c$, taken here as 0.1 T. The splitting along $c$ must be $\Delta F = 2\hbar k_{00}k_{01}/e$. The test against experiment is the Yamaji angle of the β sheet in the [001]→[110] rotation ($\phi_B = 45°$), which Bergemann *et al.* report as 32°. In panel (b) each orbit contributes $\sin(2\pi F/B + \varphi)$, with $\varphi = -\pi/4$ if its area is a maximum along the cylinder and $\varphi = +\pi/4$ if it is a minimum, because the slices close to an extremal area add up in phase like a Fresnel integral, which carries that phase. The rule holds only when $2\pi\Delta F/B \gg 1$, with $\Delta F$ the difference between the extremal frequencies, which is true along $c$ but fails close to the Yamaji angle. Along $c$ the two orbits also have equal amplitudes, because the area curves by the same amount at both extrema. The code checks the rule along $c$, where the two orbits must put the beat nodes at the same places as the sum over all heights of the cylinder in equation (3) of Bergemann *et al.*
""" + "\n" + ("The warping parameters are those of Table I of Bergemann et al. (2000), and the 32 degree Yamaji angle is from their text, both in the arXiv version of the paper (cond-mat/9909027).") + " " + ("Only their dHvA parameter set is kept. The spin-splitting terms and the weak k02 and k42 terms, which they give only as small, are left out, as is the in-plane squareness k40 = 5.3 × 10^8 m^-1 that they quote from angle-dependent magnetoresistance, whose effect is tested separately below. Panel (b) draws the two extremal orbits with equal amplitudes and no damping, and uses the sum over all heights of the cylinder only as a check along c. Close to the Yamaji angle this picture fails, because the difference between the extremal frequencies is then small compared with B/(2 pi) and the cylinder has four extremal orbits, maxima at kappa = 0 and pi and minima at kappa = pi/2 and 3 pi/2, which leaves the dotted trace a sketch.") + r"""
""")

functions("`slice_area`, `bessel_areas`, `yamaji_angle`, `extremal_phase`, `two_orbits`, `cylinder_sum` and `nodes` in `quantum_oscillations/warping.py`.")
code(r"""
from scipy.special import jv


from scipy.special import jv
from quantum_oscillations.warping import (K_BETA, slice_area, bessel_areas, extremal_phase, two_orbits,
                                          cylinder_sum, nodes, yamaji_angle)


PHI_B = np.pi / 4                                       # the [001] -> [110] rotation
to_F = HBAR / (2 * np.pi * E)                           # Onsager: F = hbar A / (2 pi e)
circle = dict(k00=K_BETA["k00"], k01=0.0, k41=0.0)
worst = max(abs(slice_area(th, PHI_B, 0.0, circle) * np.cos(th) / (np.pi * K_BETA["k00"] ** 2) - 1)
            for th in np.radians([0, 30, 60]))
print(f"no warping: exact area against pi k00^2 / cos(theta), largest relative difference {worst:.1e}")
print(" theta   F+ cos(theta)   F- cos(theta)   splitting, exact and Bessel formula")
for deg in (0, 10, 20, 30, 40, 50):
    th = np.radians(deg)
    a_p, a_m = (slice_area(th, PHI_B, k, K_BETA) for k in (0.0, np.pi))
    b_p, b_m = bessel_areas(th, PHI_B, K_BETA)
    print(f"{deg:5d}   {to_F * a_p * np.cos(th):11.1f} T   {to_F * a_m * np.cos(th):11.1f} T   "
          f"{to_F * (a_p - a_m):7.1f} T and {to_F * (b_p - b_m):7.1f} T")
dF0 = to_F * (slice_area(0.0, PHI_B, 0.0, K_BETA) - slice_area(0.0, PHI_B, np.pi, K_BETA))
print(f"splitting along c: {dF0:.2f} T, against 2 hbar k00 k01 / e = {2 * HBAR * K_BETA['k00'] * K_BETA['k01'] / E:.2f} T")
split = lambda th, w, pb=PHI_B: slice_area(th, pb, 0.0, w) - slice_area(th, pb, np.pi, w)
yamaji = np.degrees(yamaji_angle(K_BETA, PHI_B))
yamaji_01 = np.degrees(yamaji_angle(dict(K_BETA, k41=0.0), PHI_B))
yamaji_100 = np.degrees(yamaji_angle(K_BETA, 0.0))
x1 = brentq(lambda x: jv(0, x), 2, 3)
print(f"first Yamaji angle: {yamaji:.1f} deg with k01 and k41 (measured 32 deg), {yamaji_01:.2f} deg with k01 alone "
      f"(J0 zero: {np.degrees(np.arctan(x1 / (C_SRO * K_BETA['k00'] / 2))):.2f} deg)")
print(f"predicted for the [001] -> [100] rotation, where cos(4 phi_B) = +1: {yamaji_100:.1f} deg")
print("adding the squareness k40 = 5.3e8 m^-1 from magnetoresistance, with either sign:")
for k40 in (5.3e8, -5.3e8):
    w40 = dict(K_BETA, k40=k40)
    y110, y100 = (np.degrees(yamaji_angle(w40, pb)) for pb in (PHI_B, 0.0))
    df0 = to_F * (slice_area(0.0, PHI_B, 0.0, w40) - slice_area(0.0, PHI_B, np.pi, w40))
    print(f"  k40 = {k40:+.1e} m^-1: [110] {y110:.2f} deg, [100] {y100:.2f} deg, splitting along c {df0:.1f} T")
assert worst < 1e-5 and abs(dF0 / (2 * HBAR * K_BETA["k00"] * K_BETA["k01"] / E) - 1) < 1e-4
assert abs(yamaji - 32) < 0.5

th_grid = np.radians(np.linspace(0, 55, 56))
areas = np.array([[slice_area(th, PHI_B, k, K_BETA) for k in (0.0, np.pi)] for th in th_grid])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(np.degrees(th_grid), to_F * areas[:, 0] * np.cos(th_grid) / 1e3, "k-", label=r"$\kappa = 0$ orbit")
ax[0].plot(np.degrees(th_grid), to_F * areas[:, 1] * np.cos(th_grid) / 1e3, "k--", label=r"$\kappa = \pi$ orbit")
ax[0].axvline(32, color="0.5", lw=0.8)
ax[0].text(33, ax[0].get_ylim()[0] + 0.02, "measured 32°", fontsize=8, color="0.3")
ax[0].set(xlabel=r"tilt $\theta$ from $c$ (deg)", ylabel=r"$F\cos\theta$ (kT)", title="(a) the two extremal orbits of the β sheet")
ax[0].legend(fontsize=8)
inv_b = np.linspace(0.0700, 0.0765, 6000)                # about two beat periods, 1/(320 T) each
z_b = {}
for th_deg in (0.0, yamaji):
    th = np.radians(th_deg)
    (f_p, ph_p), (f_m, ph_m) = ((to_F * slice_area(th, PHI_B, k, K_BETA), extremal_phase(th, PHI_B, k, K_BETA)) for k in (0.0, np.pi))
    z_b[th_deg] = two_orbits(inv_b, f_p, ph_p, f_m, ph_m)
    ax[1].plot(inv_b, z_b[th_deg].imag + (0 if th_deg == 0 else 5.0), "-", lw=0.4, color="k" if th_deg == 0 else "0.45",
               label=rf"$\theta$ = {th_deg:.0f}°")
f_c = [to_F * slice_area(0.0, PHI_B, k, K_BETA) for k in np.linspace(0, 2 * np.pi, 128, endpoint=False)]
nodes_two, nodes_all = nodes(inv_b, z_b[0.0]), nodes(inv_b, cylinder_sum(inv_b, f_c))
print(f"beat nodes along c: {nodes_two[0]:.5f} and {nodes_two[1]:.5f} 1/T from the two orbits with their phases, "
      f"{nodes_all[0]:.5f} and {nodes_all[1]:.5f} 1/T from the sum over 128 heights of the cylinder")
assert len(nodes_two) == len(nodes_all) == 2 and np.allclose(nodes_two, nodes_all, atol=1e-5)
ax[1].set(xlabel=r"$1/B$ (1/T)", ylabel="oscillation (arbitrary, offset)", title="(b) beats, and none at the Yamaji angle",
          ylim=(-2.6, 9.5))
ax[1].legend(fontsize=8, loc="upper right", ncol=2)
plt.tight_layout()
plt.show()
""")

md(r"""
All three checks pass. Without warping the sliced area equals $\pi k_{00}^2/\cos\theta$ to four parts in $10^7$, the residue of drawing the orbit as a polygon of 4000 sides. With the published warping the exact splitting follows the Bessel formula to within 0.1 T at every angle, and along $c$ it is 319.9 T, as $2\hbar k_{00}k_{01}/e$ requires. In panel (a) the two orbits cross at 32.0°, which matches the measured 32° to the precision it is quoted, and panel (b) shows the beats that vanish there. The $k_{01}$ term alone would put the crossing at 31.3°, the first zero of $J_0$. The fourfold term $k_{41}$, negative and weighted by $\cos 4\phi_B = -1$ in this rotation, moves it by 0.7°.

The agreement is a check of consistency rather than a prediction, because Bergemann *et al.* fitted $k_{01}$ and $k_{41}$ to this same angle dependence. It shows how two numbers describe the hopping between the layers, and that the Yamaji angle depends on the azimuth of the tilt. In a rotation towards [100], where $\cos 4\phi_B = +1$, the dHvA parameters alone move the crossing the other way, to 30.7°.

That number is less firm than it looks. The squareness $k_{40} = 5.3 \times 10^8$ m$^{-1}$, which Bergemann *et al.* quote from angle-dependent magnetoresistance and which is more than ten times $k_{01}$, leaves the [110] angle unchanged to 0.05° but moves the [100] angle to 31.6° or 29.8°, depending on its sign, through terms of second order in the corrugation. It also changes the splitting along $c$ by 2 %, which means that $k_{01}$ fitted without it carries an uncertainty of that size. """ + ("The sign convention of k40 relative to the azimuth used here is not established, and both signs are given for that reason.") + r""" Bergemann *et al.* also measured a second rotation towards [100], on another crystal, and for the γ sheet they used two rotation planes in exactly this way, with amplitude maxima at 13.7° and 14.6° that fix its fourfold term. They quote no β Yamaji angle for that rotation, and the range above is a number to compare with those data or with a new measurement in a rotator at high field. The code above is enough to plan such a measurement.
""")

md(r"""
### Assumptions

""" + "\n".join([
    "- " + ("All data are synthetic. The Hall model uses NdAlGe-like numbers, and the quantum-oscillation parameters (F = 150 T, m* = 0.25, T_D = 2 K) are invented."),
    "- " + ("Simple models: tanh hysteresis loop, butterfly magnetoresistance proportional to 1 - m^2, an empirical M_s(T), rho_xx = rho0 + A T^2. Cross-branch pairing assumes a symmetric loop."),
    "- " + ("The PRB numbers are those of its arXiv version, which may differ in small details from the published article."),
    "- " + ("Neither NdAlGe paper reports quantum oscillations (the PRB cites unusual oscillations in the related NdAlSi), so section 5 is a proposed method, not a result for NdAlGe."),
    "- " + ("The layer spacing that sets the e^2/(hd) scale in body-centred tetragonal NdAlGe is not settled."),
    "- " + ("In sections 6a to 6d on Sr2RuO4, circular Fermi-surface cross-sections of radius k00, no c-axis dispersion (a density of states m*/(pi hbar^2) per sheet and layer), and Dingle damping evaluated at 15 T with an alpha-sheet mass of 3.4 m_e."),
    "- " + ("The isotropic mean-free-path estimate of the residual resistivity in section 6c, with the same mean free path on all three sheets, a sheet conductance (e^2/h) k_F l for each and RuO2 layers c/2 apart."),
    "- " + ("Abrikosov-Gor'kov pair breaking with a pair-breaking rate proportional to the residual resistivity, the same for all sheets and dopants, calibrated by T_c = 0 at 1.1 microohm cm."),
    "- " + ("Published Sr2RuO4 masses differ by up to about 10 % between dHvA sources and up to about 20 % between dHvA and photoemission, and the 3.4, 7.5 and 14.6 m_e set of Mackenzie et al. (1998) is taken as quoted by Merino and McKenzie."),
    "- " + ("The Sr2RuO4 lattice parameters come from a database entry whose temperature is not stated in it. The smaller of the two Huang et al. cells is taken to be the 10 K one, a choice that changes the results by under 1 %."),
    "- " + ("Carrier numbers, the Sommerfeld coefficient and its sheet contributions for y = 0 are taken by eye from Fig. 3 of Kikugawa et al. (2004), and so are the 2.98 kT alpha frequency, the residual resistivities, the amplitude loss and the La points of its Figs. 1 and 2."),
    "- " + ("The beta-sheet warping parameters, the bound on k02 and the 32 degree Yamaji angle are taken from the arXiv text of Bergemann et al. (2000), and the agreement with 32 degrees checks consistency rather than predicts, because the parameters were fitted to the same data."),
    "- " + ("Section 6e keeps only the dHvA warping parameters, leaving out the spin-splitting terms, the weak k02 and k42 terms and the squareness k40 from magnetoresistance, and its panel (b) adds two extremal orbits with equal amplitudes and no damping, each with the phase -pi/4 for an area maximum or +pi/4 for a minimum, a rule that fails close to the Yamaji angle. Every cross-section has the same area at the Yamaji angle only to first order in the warping. The double-warping term k02, whose magnitude Bergemann et al. only bound from above by 10^7 m^-1, carries its own Bessel factor, which does not vanish at that angle, and could leave a spread of cross-sections there."),
    "- " + ("The sign convention of k40 relative to the azimuth used in section 6e is not established, which leaves the predicted Yamaji angle for the rotation towards [100] between about 29.8 and 31.6 degrees."),
    "- " + ("The 2004 paper defers the definition of the isotropic mean-free-path approximation to its references 4 and 6, and the estimate here reproduces the residual resistivities of its figures."),
]) + r"""
""")

build(cells, sys.argv[1] if len(sys.argv) > 1 else ROOT / "02_transport_and_oscillation_methods.ipynb")
