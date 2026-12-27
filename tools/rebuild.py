"""Rebuild every notebook from its builder and execute it, in one command.

Usage, from the repository root:  python tools/rebuild.py
The builders and notebooks are listed in pyproject.toml under [tool.notebook]. Each notebook
runs in the Python that runs this script, through a temporary kernel definition, because a kernel
called "python3" in the user's own Jupyter settings may belong to another environment.
"""
import json
import os
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
cfg = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["notebook"]


def run(*args, env=None):
    print("+", " ".join(str(a) for a in args), flush=True)
    subprocess.run([str(a) for a in args], check=True, cwd=ROOT, env=env)


with tempfile.TemporaryDirectory() as tmp:
    spec = Path(tmp) / "kernels" / "python3"
    spec.mkdir(parents=True)
    (spec / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "Python 3 (this environment)", "language": "python"}))
    env = dict(os.environ, JUPYTER_PATH=os.pathsep.join(filter(None, [tmp, os.environ.get("JUPYTER_PATH")])))
    for entry in cfg["notebooks"]:
        run(sys.executable, ROOT / entry["builder"])
        run(sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace",
            "--ExecutePreprocessor.timeout=-1", ROOT / entry["notebook"], env=env)
run(sys.executable, ROOT / "tools" / "check_drift.py")
