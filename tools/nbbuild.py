"""Tiny helper: turn a list of ("md"|"code", text) pairs into a Jupyter notebook.

The numerical functions live in the repository's package, which the notebooks import. `blocks` copies
named blocks of a module into a code cell; it is kept for compatibility and no builder here uses it.
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

MARK = "# %% "


def _split(path):
    """Return {name: text} for the blocks of a module, in file order."""
    out, name, lines = {}, None, []
    for line in Path(path).read_text().splitlines():
        if line.startswith(MARK):
            if name is not None:
                out[name] = "\n".join(lines).strip("\n")
            name, lines = line[len(MARK):].strip(), []
            if name in out:
                raise ValueError(f"block {name!r} appears twice in {path}")
        elif name is not None:
            lines.append(line)
    if name is not None:
        out[name] = "\n".join(lines).strip("\n")
    return out


def blocks(path, *names):
    """Return the text of the named blocks of a module, joined by blank lines, in the order given.

    A block starts at a line "# %% name" and runs to the next such line or the end of the file.
    Lines before the first marker (the module docstring and its imports) are never copied.
    """
    found = _split(path)
    missing = [n for n in names if n not in found]
    if missing:
        raise KeyError(f"no block {missing} in {path}")
    return "\n\n".join(found[n] for n in names)


def build(cells, path):
    nb = new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3 (cmmp)", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    for kind, text in cells:
        text = text.strip("\n")
        nb.cells.append(new_markdown_cell(text) if kind == "md" else new_code_cell(text))
    nbformat.write(nb, str(path))
    print("wrote", path, len(nb.cells), "cells")
