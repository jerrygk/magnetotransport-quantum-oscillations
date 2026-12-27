"""Read curves out of published figures, keeping track of the reading error.

Two kinds of figure appear in arXiv sources. Vector figures (PostScript or PDF drawn by a
plotting software) store every data point as a path vertex, and converting them to SVG gives
the vertices directly. Raster figures store pixels, and a curve is found as the pixels of
its colour. The error of a raster reading is about half a pixel in each direction, plus
the line width when the curve is steep.
"""
import re
import colorsys
import numpy as np


def svg_polylines(svg_text, stroke_width):
    """Return [(colour, array of (x, y))] for every path of the given stroke width in an SVG.

    Coordinates are the raw path coordinates (before any transform), which is what an axis
    calibration made from the same file needs.
    """
    out = []
    for line in svg_text.splitlines():
        if f'stroke-width="{stroke_width}"' not in line or ' d="' not in line:
            continue
        colour = re.search(r'stroke="(rgb[^"]*)"', line).group(1)
        d = re.search(r' d="([^"]*)"', line).group(1)
        pts = np.array(re.findall(r'[ML] ([\d.\-]+) ([\d.\-]+)', d), float)
        out.append((colour, pts))
    return out


def linear_axis(pix0, val0, pix1, val1):
    """Map from pixel (or path) coordinate to data value fixed by two ticks."""
    scale = (val1 - val0) / (pix1 - pix0)
    return lambda p: val0 + (np.asarray(p, float) - pix0) * scale


def hue_mask(rgb, hue_range, min_sat=0.35, min_val=0.25):
    """Boolean mask of pixels whose hue (degrees) lies in hue_range, for an (H, W, 3) uint8 image."""
    a = np.asarray(rgb, float) / 255.0
    mx, mn = a.max(2), a.min(2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-9), 0.0)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    d = np.maximum(mx - mn, 1e-9)
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60.0
    lo, hi = hue_range
    inside = (h >= lo) & (h <= hi) if lo <= hi else (h >= lo) | (h <= hi)
    return inside & (sat >= min_sat) & (mx >= min_val)


def dark_mask(rgb, max_val=0.35, max_sat=0.35):
    """Mask of black pixels (low value and low saturation)."""
    a = np.asarray(rgb, float) / 255.0
    mx, mn = a.max(2), a.min(2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-9), 0.0)
    return (mx <= max_val) & (sat <= max_sat)


def branch_by_rows(mask, rows, col_range, side, gap=4):
    """For each pixel row, the mean column of the leftmost or rightmost cluster of masked pixels.

    A hysteresis loop drawn against field has two branches at the same height. Taking the
    rightmost cluster in each row gives the up-sweep branch in the reversing region, and the
    leftmost gives the down sweep. Returns arrays (row, column, cluster_width).
    """
    c0, c1 = col_range
    R, C, Wd = [], [], []
    for r in rows:
        cols = np.flatnonzero(mask[r, c0:c1]) + c0
        if len(cols) == 0:
            continue
        groups = np.split(cols, np.flatnonzero(np.diff(cols) > gap) + 1)
        g = groups[-1] if side == "right" else groups[0]
        R.append(r); C.append(g.mean()); Wd.append(g.max() - g.min() + 1)
    return np.array(R), np.array(C), np.array(Wd)


def column_profile(mask, cols, row_range, pick="lowest", gap=2):
    """For each column, the mean row of the lowest or highest cluster of masked pixels."""
    r0, r1 = row_range
    C, R = [], []
    for c in cols:
        rows = np.flatnonzero(mask[r0:r1, c]) + r0
        if len(rows) == 0:
            continue
        groups = np.split(rows, np.flatnonzero(np.diff(rows) > gap) + 1)
        g = groups[-1] if pick == "lowest" else groups[0]
        C.append(c); R.append(g.mean())
    return np.array(C), np.array(R)
