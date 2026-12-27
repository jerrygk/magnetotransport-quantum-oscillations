"""Digitise Figs. 2, 5(a) and 6 of Kikugawa, Uji and Terashima, arXiv:2312.00222v2, into data/.

Usage, from the repository root:
    python tools/digitise_ndalge.py /path/to/unpacked/arXiv/source
The source is the e-print of arXiv:2312.00222 (https://arxiv.org/e-print/2312.00222, 0.7 MB),
released under CC0 1.0 (https://creativecommons.org/publicdomain/zero/1.0/). It holds Fig2.eps and
Fig5.eps as embedded raster images and Fig6.eps as vector paths drawn by IgorPro. Ghostscript (gs)
and Poppler (pdftocairo) convert them. The CSV files written here are committed, and the notebook
reads only those files, so the source and the two programs are needed only to redo the reading.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from quantum_oscillations.figure_digitise import (branch_by_rows, column_profile, dark_mask, hue_mask,
                                                  linear_axis, svg_polylines)

HEAD = ("# {what}\n# Source: N. Kikugawa, S. Uji and T. Terashima, Phys. Rev. B 109, 035143 (2024), "
        "arXiv:2312.00222v2, file {file} of the arXiv source, {fig}.\n"
        "# Licence of the arXiv version: CC0 1.0 (public domain dedication). Digitised by tools/digitise_ndalge.py.\n"
        "# Reading error: {err}\n")


def render(eps, out, device, dpi=None):
    args = ["gs", "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-dEPSCrop", f"-sDEVICE={device}", f"-sOutputFile={out}"]
    if dpi:
        args.insert(-1, f"-r{dpi}")
    subprocess.run(args + [str(eps)], check=True)


def torque(src, tmp):
    """Fig. 6: every vertex of the five tau/(mu0 H) curves, calibrated on the axis ticks of the same file."""
    pdf, svg = tmp / "f6.pdf", tmp / "f6.svg"
    render(src / "Fig6.eps", pdf, "pdfwrite")
    subprocess.run(["pdftocairo", "-svg", str(pdf), str(svg)], check=True)
    paths = svg_polylines(svg.read_text(), "15")
    # Tick paths of the frame: x = -1, 0, +1 T at 730, 2147.5, 3565; y = -3, 0, +3 at 560, 1977.5, 3395.
    xB, yT = linear_axis(2147.5, 0.0, 3565.0, 1.0), linear_axis(1977.5, 0.0, 3395.0, 3.0)
    colours = {"rgb(100%, 0%, 0%)": 0.15, "rgb(0%, 0%, 100%)": 0.23, "rgb(80.076599%, 53.318787%, 0%)": 0.40,
               "rgb(0%, 59.959412%, 30.393982%)": 0.50, "rgb(0%, 66.796875%, 100%)": 0.73}
    rows, counter = [], {}
    for colour, p in paths:
        if colour not in colours or len(p) < 5:      # the five short legend samples have two vertices
            continue
        T = colours[colour]
        counter[T] = counter.get(T, 0) + 1
        for x, y in p:
            rows.append((T, counter[T], xB(x), yT(y)))
    out = ROOT / "data" / "ndalge_fig6_torque.csv"
    with open(out, "w") as f:
        f.write(HEAD.format(what="Magnetic torque divided by field, tau/(mu0 H) in 1e-3 arbitrary units, against mu0 H in T",
                            file="Fig6.eps", fig="Fig. 6 (vector paths, one row per vertex, path = drawing order)",
                            err="vertex grid 0.00085 T and 0.0026 units; jumps are drawn over about 0.014 T"))
        f.write("T_K,path,B_T,tau_over_B\n")
        for r in rows:
            f.write("%.2f,%d,%.5f,%.5f\n" % r)
    print("wrote", out, len(rows), "rows")


def hall(src, tmp):
    """Fig. 2(a,b): the two reversing branches of each Hall loop, one point per pixel row, and the high-field lines."""
    png = tmp / "f2.png"
    render(src / "Fig2.eps", png, "png16m", 150)          # 150 dpi reproduces the embedded 1446 x 477 image
    im = np.array(Image.open(png).convert("RGB"))
    rho = linear_axis(213.5, 0.0, 125.0, 2.0)               # y ticks 0 and 2 (1e-6 ohm cm)
    axes = {"a": (linear_axis(277.25, 0.0, 366.0, 0.5), (102, 453)), "b": (linear_axis(747.25, 0.0, 836.0, 0.5), (572, 923))}
    hues = {"red": (345, 15), "blue": (225, 255), "green": (120, 170), "lightblue": (195, 215)}
    sets = [(1.5, "a", hue_mask(im, hues["red"])), (10.0, "a", hue_mask(im, hues["blue"])),
            (0.04, "b", hue_mask(im, hues["red"])), (0.31, "b", hue_mask(im, hues["blue"])),
            (0.60, "b", hue_mask(im, hues["green"])), (1.0, "b", hue_mask(im, hues["lightblue"]))]
    rows = []
    for T, panel, mask in sets:
        xm, (c0, c1) = axes[panel]
        m = mask.copy()
        m[211:216, :] = False                               # dotted zero line
        m[37:80, c0:c0 + 120] = False                       # "NdAlGe" label
        if panel == "a":
            m[:, 275:280] = False; m[250:390, 320:453] = False; m[37:70, 260:453] = False   # dotted line, legend, rho_AHE label
        else:
            m[:, 745:750] = False; m[250:390, 790:923] = False
        for side, name in (("right", "up"), ("left", "down")):
            R, C, _ = branch_by_rows(m, range(42, 386), (c0 + 2, c1 - 2), side)
            rows += [(T, panel, name, xm(c), rho(r)) for r, c in zip(R, C)]
        for c in range(c0, c1):
            if 0.6 < abs(xm(c)) < 0.98:
                rr = np.flatnonzero(m[40:388, c]) + 40
                if len(rr):
                    rows.append((T, panel, "high", xm(c), rho(rr.mean())))
    out = ROOT / "data" / "ndalge_fig2_hall.csv"
    with open(out, "w") as f:
        f.write(HEAD.format(what="Hall resistivity rho_yx in 1e-6 ohm cm against mu0 H in T, Hall bar 3.4 x 0.5 x 0.4 mm, H || [001]",
                            file="Fig2.eps", fig="Fig. 2(a) and 2(b), raster image read at its own 150 dpi",
                            err="one pixel is 0.0056 T and 0.023e-6 ohm cm; where curves of other temperatures cross, a row can pick the wrong curve"))
        f.write("T_K,panel,branch,B_T,rho_uohm_cm\n")
        for r in rows:
            f.write("%.2f,%s,%s,%.4f,%.4f\n" % r)
    print("wrote", out, len(rows), "rows")


def magnetisation(src, tmp):
    """Fig. 5(a): the up-sweep (lower) branch of M at 0.39 K for 0 < mu0 H < 1 T, one point per pixel column."""
    png = tmp / "f5.png"
    render(src / "Fig5.eps", png, "png16m", 150)
    im = np.array(Image.open(png).convert("RGB"))
    mask = dark_mask(im, max_val=0.55, max_sat=0.4)
    mask[221:225, :] = False                                # dotted zero line
    xB = linear_axis(447.0, 0.0, 742.5, 1.0)                # frame lines: -1 T at 151.5, 0 at 447, +1 T at 742.5
    yM = linear_axis(222.5, 0.0, 100.5, 2.0)                # ticks every 1 muB: 343.5, 283.5, 222.5, 161.5, 100.5
    C, Rw = column_profile(mask, range(449, 741), (48, 396), pick="lowest")
    out = ROOT / "data" / "ndalge_fig5a_magnetisation.csv"
    with open(out, "w") as f:
        f.write(HEAD.format(what="Magnetisation M in Bohr magnetons per Nd against mu0 H in T at 0.39 K, up sweep (lowest curve in each column)",
                            file="Fig5.eps", fig="Fig. 5(a), raster image read at its own 150 dpi",
                            err="one pixel is 0.0034 T and 0.016 muB"))
        f.write("B_T,M_muB\n")
        for c, r in zip(C, Rw):
            f.write("%.4f,%.4f\n" % (xB(c), yM(r)))
    print("wrote", out, len(C), "rows")


if __name__ == "__main__":
    src = Path(sys.argv[1])
    with tempfile.TemporaryDirectory() as t:
        torque(src, Path(t)); hall(src, Path(t)); magnetisation(src, Path(t))
