# How much of the NdAlGe Hall staircase is set by the shape of the crystal?

This project tests whether the demagnetising field of the Hall bar, the field that a magnetised crystal produces inside itself against its own magnetisation, explains the plateaus that Kikugawa, Uji and Terashima found in the anomalous Hall effect of floating zone NdAlGe [Phys. Rev. B **109**, 035143 (2024)]. It also estimates the magnetisation that the bar carried on its first plateau.

![Headline figure](figures/headline.png)

The full argument, with every equation, error and alternative explanation, is in the report [`report/report.pdf`](report/report.pdf).

**Result.** The shape of the bar accounts for the width of its smooth Hall loop. For the published bar of 3.4 × 0.5 × 0.4 mm, Aharoni's prism formula gives a demagnetising factor $N = 0.518$, and with the saturated magnetisation $\mu_0M_s = 0.470$ T read from Fig. 5(a) of the paper the shape alone predicts a reversal width of $0.49 \pm 0.03$ T, with nothing fitted. The 1.5 K Hall loop measures $1.02 \pm 0.06$ of that width.

The staircase follows one threshold in the internal field $\mu_0H - N\mu_0M$ only in part. In the crystal used for the torque measurement the first two jumps start at one internal field on average (gap residual $-0.002 \pm 0.007$ T), and the test of whether their gap follows the height of the first plateau is inconclusive ($r = -0.36$, $n = 6$, $p = 0.48$). The final step of the same crystal needs $0.31 \pm 0.03$ T against 0.25 T. The threshold of the torque crystal places the first jump of the Hall bar at 0.01 T, while it is observed at 0.07 T.

If one threshold holds within the bar, its first plateau has a reduced magnetisation $m = M/M_s = -0.38 \pm 0.08$ while the reduced anomalous Hall resistivity is $\rho_A/\rho_s = +0.41$. The shape of the bar therefore enlarges the imbalance between Hall signal and magnetisation that the paper reports.

## The two notebooks

- `01_demagnetisation_and_hall_staircase.ipynb` derives the demagnetising field of a rectangular bar from its surface charge, checks Aharoni's closed form against a quadrature of the solid angle formula, the cube (1/3), a long rod and a thin plate, and then tests the shape prediction on the digitised Hall loops, torque curves and magnetisation of the paper. Every step is first run on synthetic data with a planted answer, a value put in beforehand that the analysis must recover.
- `02_transport_and_oscillation_methods.ipynb` covers the methods underneath, each tested on synthetic data with a known answer. They are Hall symmetrisation for a hysteretic magnet (including the false plateaus that single sweep antisymmetrisation makes on a staircase), the ordinary and anomalous Hall effects, their scaling, a Shubnikov–de Haas analysis with its mass bias accounted for, and a check of the same relations on published Sr$_2$RuO$_4$ numbers.

## How to run

```bash
conda env create -f environment.yml
conda activate magnetotransport-quantum-oscillations
python tools/rebuild.py
```

`tools/rebuild.py` rebuilds both notebooks from `tools/build_01.py` and `tools/build_02.py`, executes them (approximately one minute) and runs the drift check. The notebooks import all of their code from the package `quantum_oscillations/`.

## Checks

`python -m pytest -q` runs the tests in `tests/`. The tests of the demagnetisation code check the cube, the trace, the rod and plate limits, the closed form against an independent quadrature, the paper's 0.043 T from the digitised moment, a planted demagnetising factor recovered from a noisy loop, and a planted staircase whose threshold and plateaus are read back. `python tools/check_drift.py` confirms that each notebook is exactly what its builder writes.

## Files

```
01_demagnetisation_and_hall_staircase.ipynb   headline notebook, with outputs
02_transport_and_oscillation_methods.ipynb    methods notebook, with outputs
quantum_oscillations/demagnetisation.py       demagnetising factors, internal field, staircase rule
quantum_oscillations/figure_digitise.py       readers for vector and raster figures
quantum_oscillations/ndalge.py                published numbers with sources, readers of data/
quantum_oscillations/                         also constants, hall, oscillations, pair_breaking, ppms, sr2ruo4, warping
data/ndalge_fig2_hall.csv, ndalge_fig5a_magnetisation.csv, ndalge_fig6_torque.csv
tools/digitise_ndalge.py                      writes data/ from the arXiv source files
tools/build_01.py, build_02.py, rebuild.py, check_drift.py, nbbuild.py
tests/                                        known answer, planted answer and limit tests
figures/headline.png                          the figure above
report/report.pdf                             the report
pyproject.toml, environment.yml, requirements-ci.txt, .github/workflows/checks.yml
```

## Sources and licences

- N. Kikugawa, S. Uji and T. Terashima, Phys. Rev. B **109**, 035143 (2024), arXiv:2312.00222. The figure data are digitised from the arXiv source files of version 2, released under CC0 1.0. Each file in `data/` names its figure.
- N. Kikugawa *et al.*, Inorganics **11**, 20 (2023), CC BY 4.0, for the lattice parameters.
- A. Aharoni, J. Appl. Phys. **83**, 3432 (1998), for the demagnetising factor of a prism.
- H.-Y. Yang *et al.*, Phys. Rev. Materials **7**, 034202 (2023), arXiv:2301.04893, for the absence of quantum oscillations in flux grown NdAlGe.
- The Sr$_2$RuO$_4$ sources of notebook 02 are listed in that notebook.

## Notes that change a number

- The Hall bar is taken to have the published typical size. A change of 0.05 mm in each edge moves N by 0.033 and the predicted width by 0.03 T.
- Torque divided by field, normalised to saturation, is taken as M/Ms.
- The magnetometric N is used. At the centre of the bar, where the Hall contacts sit, N = 0.565, which raises the predicted width to 0.53 T.
- The Hall bar plateau magnetisations assume one threshold for every jump of the bar, a rule that held on average for the first two jumps of the torque crystal.

## About

This is the public copy of a personal side project that I worked on locally. Parts of the code were written with the help of AI tools.
