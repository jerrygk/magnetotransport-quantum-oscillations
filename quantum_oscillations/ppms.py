"""Reader for Quantum Design PPMS data files: a header closed by a [Data] line, then CSV with named columns."""
import csv

import numpy as np


def read_ppms(path, resistance_columns=("Bridge 1 Resistance (Ohms)",),
              field_column="Magnetic Field (Oe)", temperature_column="Temperature (K)"):
    """Return (field_T, temperature_K, {column: resistance}) from a PPMS .dat file.

    The field column is read in oersted and returned in tesla (1 T = 10^4 Oe). Resistances keep the unit
    of their column. Empty cells, which PPMS leaves for channels not measured in a row, become NaN.
    """
    with open(path, encoding="latin-1", newline="") as f:
        for line in f:
            if line.strip() == "[Data]":
                break
        else:
            raise ValueError(f"no [Data] line in {path}")
        rows = csv.DictReader(f)
        wanted = [field_column, temperature_column, *resistance_columns]
        missing = [c for c in wanted if c not in (rows.fieldnames or [])]
        if missing:
            raise KeyError(f"columns {missing} not in {path}; it has {rows.fieldnames}")
        data = {c: [] for c in wanted}
        for row in rows:
            for c in wanted:
                data[c].append(float(row[c]) if (row[c] or "").strip() else np.nan)
    arrays = {c: np.array(v) for c, v in data.items()}
    return (arrays[field_column] * 1e-4, arrays[temperature_column],
            {c: arrays[c] for c in resistance_columns})
