"""Build 01_demagnetisation_and_hall_staircase.ipynb (cells only, no outputs).

Usage, from the repository root:  python tools/build_01.py [output.ipynb]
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

md(r"""
# How much of the NdAlGe Hall staircase is set by the shape of the crystal?

**The question.** Below approximately 0.6 K the Hall resistivity of floating zone NdAlGe climbs to saturation in a staircase of plateaus. On the first plateau it already holds approximately half of its saturated value, while the magnetisation measured on another crystal is close to zero. A magnetised crystal lowers the field inside itself by an amount fixed by its shape, and this reduction is the demagnetising field. This notebook asks how much of the staircase that field accounts for, with nothing fitted, and what magnetisation the Hall bar itself carried on its first plateau.

**Why it is open.** Kikugawa, Uji and Terashima, Phys. Rev. B **109**, 035143 (2024), compare the Hall effect, the magnetisation and the torque of three different crystals at approximately 0.4 K. They attribute the difference in transition fields "mostly" to "the sample difference and/or demagnetization factor differences", and they give no demagnetising factor. The paper then concludes that "a multipole or spin chirality governs the AHC in the first plateau", where AHC is the anomalous Hall conductivity. That argument rests on the magnetisation of the Hall bar on its first plateau, which was measured on other crystals only. A demagnetising factor computed from the published size of the bar turns the remark into a test.
""")

code(r"""
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

from quantum_oscillations.demagnetisation import (prism_demag_factor, prism_demag_factors, local_demag_factor,
    volume_average_demag_factor, mu0_magnetisation, sheared_width, fit_branch, simulate_staircase,
    onset_internal_fields, plateau_m_from_jump_fields, detect_jumps)
from quantum_oscillations.ndalge import (PUBLISHED, torque_branches, torque_steps, hall_branches, level_width,
    field_at_level, magnetisation_up, slope_estimate)

plt.rcParams.update({"figure.dpi": 110, "font.size": 10})
""")

md(r"""
## 1. The demagnetising field of a rectangular bar

**Mechanism.** A uniform magnetisation $\mathbf M$ has no divergence inside the body, but where it ends at a surface it leaves a magnetic surface charge $\sigma_m = \mathbf M\cdot\hat{\mathbf n}$. That charge produces a field inside the body, opposite to $\mathbf M$, exactly as the surface charge of a polarised slab produces the depolarising field of electrostatics. For a bar magnetised along $z$, only the two faces normal to $z$ carry charge, $+M$ on the top and $-M$ on the bottom.

**Derivation.** A small patch $dA'$ of charge $\sigma_m$ gives $d\mathbf H = \sigma_m\,dA'\,(\mathbf r - \mathbf r')/(4\pi|\mathbf r - \mathbf r'|^3)$. The $z$ component of the field of a whole face at height $h$ above or below the point is

$$H_z = \pm\frac{\sigma_m}{4\pi}\int\frac{h\,dA'}{|\mathbf r-\mathbf r'|^3} = \pm\frac{\sigma_m}{4\pi}\,\Omega,$$

because $h\,dA'/|\mathbf r-\mathbf r'|^3$ is the solid angle that the patch subtends. Inside the bar both faces push $H_z$ against $\mathbf M$, which gives the local demagnetising factor

$$N(\mathbf r) \equiv -\frac{H_z(\mathbf r)}{M} = \frac{\Omega_\text{top}(\mathbf r)+\Omega_\text{bottom}(\mathbf r)}{4\pi}.$$

For a rectangle of sides $a\times b$ seen from height $h$ the solid angle has the closed form $\Omega = \sum_\text{corners}\pm\arctan[XY/(hR)]$, where $X, Y$ are the corner offsets and $R$ their distance. Three limits follow at once. A thin plate magnetised normal to itself has both faces filling half the sky, $\Omega = 2\pi$ each, and $N = 1$, the field $-M$ of the slab. A long rod magnetised along its length has faces that shrink to points, and $N\to 0$. At the centre of a cube each face subtends $4\pi/6$, which gives $N = 1/3$.

The field inside an ellipsoid is uniform, whereas the field inside a bar varies from point to point. The total moment and the energy of the bar depend on its volume average, the magnetometric factor $N = \langle N(\mathbf r)\rangle$. Aharoni [J. Appl. Phys. **83**, 3432 (1998)] did the volume integral in closed form. That formula is evaluated in the code, and as an independent check the solid angle expression above is averaged over the volume by Gauss–Legendre quadrature. For any shape the three factors add up to 1, because the trace of the demagnetising tensor of a body is 1 (the cube shows it by symmetry).
""" + "\n" + "**Code.** `prism_demag_factor`, `volume_average_demag_factor` and `local_demag_factor` in `quantum_oscillations/demagnetisation.py`.\n")

code(r"""
bar = PUBLISHED["bar_mm"][0]                          # 3.4 x 0.5 x 0.4 mm, field along the 0.4 mm edge
print("cube:            N = %.6f (closed form), %.6f (quadrature)" % (prism_demag_factor(1, 1, 1), volume_average_demag_factor(1, 1, 1)))
print("long rod:        N along = %.5f, across = %.4f" % (prism_demag_factor(1, 1, 1e4), prism_demag_factor(1e4, 1, 1)))
print("thin plate:      N normal = %.4f" % prism_demag_factor(1e4, 1e4, 1))
N_BAR = prism_demag_factor(*bar)
print("Hall bar:        N = %.4f (closed form), %.4f (quadrature), sum of three = %.6f"
      % (N_BAR, volume_average_demag_factor(*bar, n=40), sum(prism_demag_factors(*bar))))
N_CENTRE = local_demag_factor(0, 0, 0, *bar)
print("Hall bar centre: N = %.4f (where the Hall contacts sit)" % N_CENTRE)
# The published size is 'typical'. Moving each edge by 0.05 mm shows how much N depends on it.
dN = [prism_demag_factor(*[d + s * 0.05 * (i == j) for j, d in enumerate(bar)]) - N_BAR for i in range(3) for s in (1,)]
SIG_N = float(np.sqrt(np.sum(np.square(dN))))
print("dN for +0.05 mm on each edge:", np.round(dN, 4), " combined %.3f" % SIG_N)
""")

md(r"""
## 2. What the shape predicts, with nothing fitted

**The internal field.** The moments respond to the internal field $\mu_0H_\text{int} = B_a - N\mu_0M$, where $B_a = \mu_0H_a$ is the applied field. Suppose the moments reverse at one internal field $H^*$ and in no other way. As $B_a$ rises past $\mu_0H^*$ the first reversed domains raise $M$, which lowers $H_\text{int}$ back to $H^*$ and stops the reversal, until $B_a$ rises further. The branch therefore follows

$$B_a = \mu_0H^* + N\mu_0M_s\,m, \qquad m = M/M_s,$$

a straight line whose width from $m=-1$ to $m=+1$ is $W = 2N\mu_0M_s$. Any spread of the switching field inside the material adds to this, which makes $2N\mu_0M_s$ the smallest width that the shape allows.

**The magnetisation scale.** Fig. 5(a) of the paper gives the moment in Bohr magnetons per Nd at 0.39 K. With $a = 0.42245$ nm, $c = 1.4576$ nm and four Nd per body centred cell (Inorganics **11**, 20, 2023), it is converted to $\mu_0M_s$. The same conversion turns the first plateau moment of Fig. 5(a) into the 0.043 T that the paper prints, which checks the cell, the count of four and the reading of the figure together.
""")

code(r"""
a_nm, c_nm, z = PUBLISHED["a_nm"][0], PUBLISHED["c_nm"][0], PUBLISHED["nd_per_cell"][0]
B5, M5, MS_MUB, M_PLATEAU = magnetisation_up()
MU0MS = mu0_magnetisation(MS_MUB, a_nm, c_nm, z)
print("Fig. 5(a): saturated moment %.3f muB/Nd, first plateau %.3f muB/Nd" % (MS_MUB, M_PLATEAU))
print("mu0 Ms = %.4f T;  first plateau |mu0 M| = %.4f T (paper: 0.043 T)" % (MU0MS, mu0_magnetisation(abs(M_PLATEAU), a_nm, c_nm, z)))
W_PRED = sheared_width(N_BAR, MU0MS)
SIG_W = W_PRED * np.hypot(SIG_N / N_BAR, 0.01)
print("predicted smallest width 2 N mu0 Ms = %.3f +- %.3f T (magnetometric N),  %.3f T with the centre N"
      % (W_PRED, SIG_W, sheared_width(N_CENTRE, MU0MS)))
""")

md(r"""
**The measured width.** The Hall loops of Fig. 2 were digitised as described in section 4. The anomalous part $\rho_A = \rho_{yx} - R_0B$ is divided by its saturated value to give $r = \rho_A/\rho_s$. The paper reports that the anomalous Hall conductivity and the magnetisation are proportional except in the low temperature plateau phases, which makes $r$ a measure of $m$ on the smooth loops. The width is read as $[B(+\ell)-B(-\ell)]/\ell$, the field between the levels $\pm\ell$ scaled to the full swing, at $\ell = 0.6$ to $0.9$. For a straight branch every level gives the same answer, and the spread over levels shows how straight it is. The widths are read on the 1.5 and 10 K loops, whose reversing parts cross no other curve, since at 1.0 and 0.6 K the upper half of each branch lies under curves of other temperatures. At 10 K the loop has no hysteresis, and the prediction is scaled by the saturated Hall resistivity, $\mu_0M_s(10\,\text{K}) = \mu_0M_s\,\rho_s(10\,\text{K})/\rho_s(1.5\,\text{K})$. The inset of Fig. 4 of the paper supports the proportionality of $\rho_A$ and $M$ from 2 to 13 K, and this assumption enters only the 10 K prediction.
""")

code(r"""
hb = hall_branches()
levels = (0.6, 0.7, 0.8, 0.9)
widths = {}
for T in (1.5, 10.0):
    w = np.array([[level_width(*hb[T][side], l) for l in levels] for side in ("up", "down")])
    widths[T] = w
    scale = hb[T]["rho_s"] / hb[1.5]["rho_s"]
    print("T = %4.1f K: rho_s = %.2f, width over levels 0.6-0.9 = %.3f to %.3f T (median %.3f);  predicted %.3f T"
          % (T, hb[T]["rho_s"], np.nanmin(w), np.nanmax(w), np.nanmedian(w), W_PRED * scale))
W_15 = float(np.nanmedian(widths[1.5]))
print("1.5 K: measured / predicted = %.2f +- %.2f" % (W_15 / W_PRED, W_15 / W_PRED * SIG_W / W_PRED))
""")

md(r"""
## 3. The staircase, measured against the internal field

**Mechanism of the steps.** In a bar with $N>0$ an equilibrium transition spreads a change $\Delta m$ over $N\mu_0M_s\Delta m$ of applied field, as the internal field stays pinned while the two phases coexist. A jump that is vertical at fixed applied field is therefore an avalanche. Once reversal starts at an internal field $H_\text{start}$, the growing magnetisation lowers $H_\text{int}$, and the avalanche stops when $H_\text{int}$ has fallen to some $H_\text{stop}$. The next jump waits until the applied field has risen enough to bring $H_\text{int}$ back to $H_\text{start}$. If both fields were the same for every jump, the jump onsets $B_j$ and the plateaus would obey

$$B_j - k\,m_{j-1} = \mu_0H_\text{start}, \qquad k = N\mu_0M_s,$$

with equal steps $\Delta m = (H_\text{start} - H_\text{stop})/k$, equally spaced in applied field. This is the rule that the data test, called the one threshold rule below.

**Planted answer test.** A planted answer is a value put into synthetic data beforehand, which the analysis must recover. A staircase is generated with planted $N$, $H_\text{start}$ and $H_\text{stop}$, drawn as a branch, read back by the jump finder, and the onsets are converted to internal fields. A noisy straight loop with a planted $N$ is fitted by weighted least squares in the same way as the data.
""" + "\n" + "**Code.** `simulate_staircase`, `detect_jumps`, `onset_internal_fields`, `plateau_m_from_jump_fields` and `fit_branch` in `quantum_oscillations/demagnetisation.py`.\n")

code(r"""
N_PL, H_START, H_STOP = 0.52, 0.31, 0.165
steps = simulate_staircase(N_PL, MU0MS, H_START, H_STOP)
Bg = np.linspace(0, 0.8, 4001); mg = np.full_like(Bg, -1.0)
for bj, _, after in steps:
    mg[Bg >= bj] = after
found = detect_jumps(Bg, mg)
onsets = onset_internal_fields([j[0] for j in found], [j[1] for j in found], N_PL * MU0MS)
print("planted H_start %.3f T; recovered" % H_START, np.round(onsets, 4))
print("plateaus planted", np.round([s[2] for s in steps[:-1]], 4), " recovered",
      np.round(plateau_m_from_jump_fields([j[0] for j in found], N_PL * MU0MS), 4))
rng = np.random.default_rng(1)
mm = np.linspace(-1, 1, 400)
bb = 0.12 + 0.42 * MU0MS * mm + rng.normal(0, 0.004, mm.size)
f = fit_branch(bb, mm, 0.75, sigma_b=0.004)
print("planted N = 0.420, recovered %.4f +- %.4f (chi2/dof %.2f)" % (f["slope"] / MU0MS, f["slope_err"] / MU0MS, f["chi2_red"]))
assert np.allclose(onsets, H_START, atol=1e-3) and abs(f["slope"] / MU0MS - 0.42) < 0.01
""")

md(r"""
**The torque crystal (Fig. 6).** The torque crystal is the crystal on which the torque of Fig. 6 was measured. Fig. 6 is a vector figure, and every vertex of its curves was read. Torque divided by field, normalised to its saturated value, is taken as $m$, since the paper notes that it roughly follows $M$ for Ising moments. The $N$ of this crystal is taken from the smooth 0.73 K branch, whose slope is $k = N\mu_0M_s$ by the argument of section 2, because its dimensions are not published. At 0.15, 0.23 and 0.40 K, on both sweep directions, the code finds the two large jumps and the final step, and converts each onset to an internal field with that $k$.
""" + "\n" + ("The 0.73 K slope is an upper bound on k, because a spread of switching fields widens a branch. The torque crystal's N is therefore at most the value printed.") + "\n")

code(r"""
tb = torque_branches()
k_t = np.mean([slope_estimate(*tb[(0.73, s)][:2])[0] for s in (1, -1)])
N_T = k_t / MU0MS
print("0.73 K slope: k = %.4f T, N(torque crystal) = %.3f" % (k_t, N_T))
rows = []
for T in (0.15, 0.23, 0.40):
    for s in (1, -1):
        st = torque_steps(*tb[(T, s)][:2])
        h = onset_internal_fields([st["b1"], st["b2"], st["b3"]], [st["m0"], st["m1"], st["m2"]], k_t)
        rows.append((T, s, st, h))
        print("T = %.2f K %+d: onsets %.3f %.3f %.3f T applied, %.3f %.3f %.3f T internal;  plateaus m1 = %.2f, m2 = %.2f"
              % (T, s, st["b1"], st["b2"], st["b3"], *h, st["m1"], st["m2"]))
under = np.array([-1 - tb[(T, s)][1][tb[(T, s)][0] < st["b1"]].min() for T, s, st, _ in rows])
print("undershoot below m = -1 before the first jump (%):", np.round(100 * under, 1), " range %.0f to %.0f %%, mean %.0f %%"
      % (100 * under.min(), 100 * under.max(), 100 * under.mean()))
H = np.array([r[3] for r in rows])
gap = np.array([r[2]["b2"] - r[2]["b1"] for r in rows])
gap_pred = np.array([k_t * (r[2]["m1"] - r[2]["m0"]) for r in rows])
d = gap - gap_pred
print("internal onset, jump 1: %.3f +- %.3f T, jump 2: %.3f +- %.3f T, final step: %.3f +- %.3f T (mean +- s.d., 6 branches)"
      % (H[:, 0].mean(), H[:, 0].std(ddof=1), H[:, 1].mean(), H[:, 1].std(ddof=1), H[:, 2].mean(), H[:, 2].std(ddof=1)))
print("gap B2 - B1: observed %.3f +- %.3f T (s.d.), one-threshold prediction %.3f to %.3f T" % (gap.mean(), gap.std(ddof=1), gap_pred.min(), gap_pred.max()))
r_gap, p_gap = pearsonr(gap, gap_pred)
print("observed - predicted: mean %.4f +- %.4f T (s.e.), s.d. %.4f T;  correlation of observed with predicted r = %.2f, n = %d, p = %.2f"
      % (d.mean(), d.std(ddof=1) / np.sqrt(len(d)), d.std(ddof=1), r_gap, len(d), p_gap))
SIG_RULE = d.std(ddof=1)
""")

md(r"""
**The Hall bar.** Its first three jumps at 40 mK are printed in the paper, at 0.07, 0.22 and 0.36 T. If the one threshold rule holds within the bar, the gaps between them fix the plateau magnetisations, $m_j = m_{j-1} + (B_{j+1}-B_j)/k$ with $k = N\mu_0M_s$ of the bar. The error combines the 0.005 T rounding of each printed field, the dependence of $N$ on the typical dimensions (0.05 mm on each edge) and on the 1 % of $M_s$, and the scatter of the rule itself, taken as the standard deviation of the torque crystal residual above. The torque threshold is also carried over to the bar, as a test of whether one threshold holds across crystals.
""")

code(r"""
bj = np.array(PUBLISHED["jumps_40mK_T"][0])
rho_pl = np.array(PUBLISHED["plateaus_40mK_uohm_cm"][0])
k_h = N_BAR * MU0MS
sig_k = k_h * np.hypot(SIG_N / N_BAR, 0.01)
m_pl = plateau_m_from_jump_fields(bj, k_h)
dB = np.cumsum(np.diff(bj))
sig_m = np.sqrt((np.sqrt(2) * 0.005 / k_h) ** 2 + (dB / k_h ** 2 * sig_k) ** 2 + (np.sqrt(np.arange(1, len(dB) + 1)) * SIG_RULE / k_h) ** 2)
r_pl = rho_pl[:2] / rho_pl[-1]
for j in range(2):
    print("Hall bar plateau %d: m = %+.2f +- %.2f (rule)   rho/rho_s = %+.2f" % (j + 1, m_pl[j], sig_m[j], r_pl[j]))
print("threshold of the bar from its first jump: %.3f T internal;  torque crystal: %.3f T" % (bj[0] + k_h, H[:, 0].mean()))
moved = simulate_staircase(N_BAR, MU0MS, H[:, 0].mean(), H[:, 0].mean() - gap.mean())
print("torque threshold and gap carried over to the bar: jumps at", np.round([s[0] for s in moved], 3), "T (measured", bj, ")")
print("magnetisation sample, Fig. 5(a), first plateau m = %.2f;  torque crystal m1 = %.2f to %.2f"
      % (M_PLATEAU / MS_MUB, min(r[2]["m1"] for r in rows), max(r[2]["m1"] for r in rows)))
ramp = (B5 > 0.19) & (B5 < 0.27)
s_ramp = np.polyfit(B5[ramp], M5[ramp] / MS_MUB, 1)[0]
print("Fig. 5(a) transitional region 0.19-0.27 T: dm/dB = %.1f per T, which equals 1/(N mu0 Ms) for N = %.2f" % (s_ramp, 1 / (s_ramp * MU0MS)))
""")

md(r"""
## 4. The data and where each number comes from

| Quantity | Value | Source |
|---|---|---|
| Hall bar | 3.4 × 0.5 × 0.4 mm, $H\parallel[001]$ along 0.4 mm | PRB 109, 035143, Sec. II ("typical size") |
| Lattice | $a = 0.42245(13)$ nm, $c = 1.4576(6)$ nm, $I4_1md$ | Inorganics 11, 20 (2023), Sec. 3.1 |
| Saturated moment | read from Fig. 5(a), 0.39 K | PRB Fig. 5(a), raster |
| First plateau $M$ | 0.043 T | PRB Sec. IV |
| Hall jumps, 40 mK | 0.07, 0.22, 0.36 T to 1.1, 1.8, 2.5 μΩ cm, then 2.7 | PRB Sec. III |
| $R_0$ | $+1.28\times10^{-3}$ cm$^3$/C | PRB Fig. 1 caption |
| Hall loops | 1.5 and 10 K (and 0.04 to 1.0 K, shown only) | PRB Fig. 2(a,b), raster |
| Torque | 0.15 to 0.73 K | PRB Fig. 6, vector |

All figure data come from the arXiv version, arXiv:2312.00222v2, which is released under CC0 1.0. `tools/digitise_ndalge.py` reads the figures from the arXiv source files and writes `data/ndalge_fig2_hall.csv`, `data/ndalge_fig5a_magnetisation.csv` and `data/ndalge_fig6_torque.csv`, each with its figure, source, licence and reading error in its header. One pixel of Fig. 2 is 0.0056 T, and the vertices of Fig. 6 lie on a grid of 0.00085 T.

## 5. Result
""")

code(r"""
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.3))
# (a) Hall-bar loops against the shape prediction
for T, col in ((1.5, "C3"), (10.0, "C0")):
    for side in ("up", "down"):
        Bb, rr = hb[T][side]
        sgn = 1 if side == "up" else -1
        ax[0].plot(sgn * Bb, sgn * rr, ".", ms=2, color=col, label=f"{T:g} K, Fig. 2" if side == "up" else None)
    scale = hb[T]["rho_s"] / hb[1.5]["rho_s"]
    k_pred = N_BAR * MU0MS * scale
    for side, sgn in (("up", 1), ("down", -1)):
        b0 = 0.5 * (field_at_level(*hb[T][side], 0.8) + field_at_level(*hb[T][side], -0.8))   # centre of the branch
        mline = np.linspace(-1, 1, 2)
        ax[0].plot(sgn * (b0 + k_pred * mline), sgn * mline, "-", color="k", lw=1.2,
                   label="slope $N\\mu_0M_s$ (not fitted)" if (T == 1.5 and side == "up") else None)
ax[0].set(xlim=(-0.6, 0.6), ylim=(-1.15, 1.15), xlabel=r"$\mu_0H$ (T)", ylabel=r"$\rho_A/\rho_s$",
          title="(a) Hall bar: shape sets the loop width")
ax[0].legend(fontsize=7.5, loc="upper left")
# (b) torque jumps against applied and internal field
cols = {0.15: "C3", 0.23: "C0", 0.40: "C1"}
for (T, s, st, h) in rows:
    x = np.array([1, 2, 3]) + 0.06 * s
    ax[1].plot(x, [st["b1"], st["b2"], st["b3"]], "o", mfc="none", color=cols[T])
    ax[1].plot(x, h, "o", color=cols[T], label=f"{T:.2f} K" if s == 1 else None)
ax[1].axhline(H[:, :2].mean(), color="0.5", ls=":", lw=1)
ax[1].set(xticks=[1, 2, 3], xticklabels=["jump 1", "jump 2", "final step"], ylabel="onset field (T)",
          title="(b) torque crystal: open applied, filled internal")
ax[1].legend(fontsize=7.5, loc="upper left")
# (c) Hall bar plateaus
ax[2].plot([-1, 1], [-1, 1], ":", color="0.5", label=r"$\rho_A \propto M$")
ax[2].errorbar(m_pl[:2], r_pl, xerr=sig_m[:2], fmt="s", color="C3", capsize=3, label="Hall bar, 40 mK (rule)")
ax[2].plot([-1, 1], [-1, 1], "s", color="C3")
for j in range(2):
    ax[2].annotate(f"plateau {j + 1}", (m_pl[j], r_pl[j]), textcoords="offset points", xytext=(6, -12), fontsize=8)
ax[2].axvspan(min(r[2]["m1"] for r in rows), max(r[2]["m1"] for r in rows), color="C1", alpha=0.25, label="torque crystal, plateau 1")
ax[2].axvline(M_PLATEAU / MS_MUB, color="C2", lw=1.5, label="magnetisation sample, plateau 1")
ax[2].set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1), xlabel=r"$m = M/M_s$", ylabel=r"$\rho_A/\rho_s$",
          title="(c) Hall signal against inferred magnetisation")
ax[2].legend(fontsize=7, loc="lower right")
plt.tight_layout()
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/headline.png", dpi=150)
plt.show()
""")

md(r"""
**What the shape accounts for.** The width of the smooth Hall loop at 1.5 K is almost entirely the demagnetising field of the bar. The published bar has $N = 0.518$ and $\mu_0M_s = 0.470$ T, which predicts a smallest reversal width of $0.49 \pm 0.03$ T with nothing fitted. The 1.5 K loop measures 0.48 to 0.54 T over the four levels, median 0.495 T, or $1.02 \pm 0.06$ of the prediction. The branch is slightly curved, steeper at its foot than at its top, which produces the spread over the levels. The material's own spread of switching fields is therefore below the uncertainty that the dimensions of the bar put on the prediction.

**The loop at 10 K.** At 10 K, where the loop has no hysteresis, the measured width of 0.43 to 0.45 T exceeds the scaled prediction of 0.38 T. A finite susceptibility of the material near the ordering temperature would widen the loop in this way, and an $M_s(10\,\text{K})$ that does not follow the Hall resistivity would do the same.

**One threshold in the torque crystal.** In the torque crystal ($N = 0.340$ from its 0.73 K slope) the first two jumps start at the same internal field, $0.252 \pm 0.009$ and $0.250 \pm 0.009$ T, and their gap agrees with the one threshold prediction on average to $-0.002 \pm 0.007$ T.

**The gap test.** The test of whether the gap also follows the height of the first plateau, as the rule requires, is inconclusive. The observed gap stays at $0.180 \pm 0.006$ T while the prediction moves from 0.170 to 0.200 T, and the correlation of the two is $r = -0.36$ for $n = 6$ ($p = 0.48$). With a residual scatter of 0.017 T against a predicted range of 0.03 T, this value is consistent both with no correlation and with the expected one.

**What one threshold does not describe.** The final step starts at $0.31 \pm 0.03$ T internal, well above the threshold of the first two jumps. The threshold also does not transfer between crystals. The first jump of the bar implies 0.31 T internal against the 0.25 T of the torque crystal, and the torque threshold predicts the first jump of the Hall bar at 0.01 T, while it is observed at 0.07 T.

**The first plateau.** If the rule holds within the bar, its magnetisation on the first plateau is $m = -0.38 \pm 0.08$ while $\rho_A/\rho_s = +0.41$, and on the second plateau $m = +0.19 \pm 0.13$ against $+0.67$. The magnetisation sample of Fig. 5(a) (−0.09) and the torque crystal (0.02 to 0.21) also lie well below the Hall ratio. On every reading the Hall signal on the first plateau runs far ahead of the magnetisation, and the larger $N$ of the bar places its first plateau further below that of the other crystals. The shape of the bar therefore enlarges the imbalance between Hall signal and magnetisation that the paper reports.

**Summary.** The demagnetising field sets the width of the smooth loops and the scale of the staircase. It does not fix the position of each jump.

## 6. What would count against this, and what did

Three outcomes would count against the idea. The first is a measured loop width below $2N\mu_0M_s$, which no spread of switching fields can produce. The second is internal thresholds that differ between jumps beyond their errors. The third is plateau heights that repeat exactly between crystals of different shape, which would point to distinct magnetic phases with fixed magnetisation. The first did not occur, since the width is 1.02 ± 0.06 of the bound. The second occurred for the final step. For the first two jumps the mean thresholds agree, and the detailed gap test is inconclusive ($r = -0.36$, $n = 6$, $p = 0.48$). The third needs the magnetisation of crystals of known shape and is left open.

## 7. What measurement would settle it

1. What were the actual dimensions of the Hall bar of Fig. 2, and of the torque and magnetisation crystals of Figs. 5 and 6? With them, $N$ of every crystal is fixed and the thresholds can be compared without fitting.
2. Was the magnetisation of Fig. 5(a) measured on a plate? Its transitional region between 0.19 and 0.27 T rises by 2.9 per tesla, which would be the slope $1/(N\mu_0M_s)$ of a crystal with $N = 0.74$, if that region is the demagnetising shear rather than the heating the paper suggests.
3. Do the jump fields of the Hall bar move with the sweep rate? Avalanches with a heating stage would, and equilibrium phases would not.
4. Could torque, or a small Hall probe, be measured on the Hall bar itself, which would give its $m$ on the first plateau directly?

## 8. Notes that change a number

- """ + ("The Hall bar is assumed to have the published typical size. A change of 0.05 mm in each edge moves N by 0.033 and the predicted width by 0.03 T.") + r"""
- """ + ("Torque divided by field, normalised to saturation, is taken as M/Ms. Before the first jump the branches undershoot -1 by 2 to 9 % (mean 6 %).") + r"""
- """ + ("The magnetometric N is used for the Hall bar. The Hall contacts sense the middle of the bar, where N = 0.565, which would raise the prediction to 0.53 T and make the first plateau m more negative.") + r"""
- """ + ("The Hall ratio r is taken as m on the smooth 1.5 and 10 K loops, and every measured width rests on it. The paper reports that the two are not proportional on the low temperature plateaus.") + r"""
- """ + ("The Hall bar plateau values assume the one threshold rule, which held on average for the first two jumps of the torque crystal and whose scatter there is included in their error. Without the rule these data do not determine the two values.") + r"""
""")

out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "01_demagnetisation_and_hall_staircase.ipynb"
build(cells, out)
