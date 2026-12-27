"""Check that every committed notebook is exactly what its builder and package produce.

Usage, from the repository root:  python tools/check_drift.py
The builders and notebooks are listed in pyproject.toml under [tool.notebook]. Only the cell types
and sources are compared, because outputs depend on the run. A difference means that the builder or
the package was edited without rebuilding the notebook, or that the notebook was edited by hand.
"""
import difflib
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent.parent
cfg = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["notebook"]


def compare(entry):
    """Return the differences between a committed notebook and what its builder writes now."""
    with tempfile.TemporaryDirectory() as tmp:
        fresh = Path(tmp) / "fresh.ipynb"
        subprocess.run([sys.executable, str(ROOT / entry["builder"]), str(fresh)],
                       check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
        new = nbformat.read(fresh, as_version=4).cells
    old = nbformat.read(ROOT / entry["notebook"], as_version=4).cells
    problems = []
    if len(new) != len(old):
        problems.append(f"{len(old)} cells committed against {len(new)} built")
    for i, (a, b) in enumerate(zip(old, new)):
        if a.cell_type != b.cell_type:
            problems.append(f"cell {i} is {a.cell_type} in the notebook and {b.cell_type} from the builder")
        elif a.source != b.source:
            diff = difflib.unified_diff(a.source.splitlines(), b.source.splitlines(), "notebook", "builder", n=0, lineterm="")
            problems.append(f"cell {i} differs\n" + "\n".join(list(diff)[:12]))
    return problems


failed = 0
for entry in cfg["notebooks"]:
    problems = compare(entry)
    for p in problems:
        print(p)
    print(f"{entry['notebook']}: " + ("no drift" if not problems else f"{len(problems)} difference(s) from its builder"))
    failed += bool(problems)
sys.exit(1 if failed or not cfg["notebooks"] else 0)
