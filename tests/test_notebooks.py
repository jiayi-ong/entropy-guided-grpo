"""Every top-level notebook is a valid notebook with Python that compiles."""

from pathlib import Path

import nbformat


def test_notebook_structure_and_python_syntax() -> None:
    for path in Path("notebooks").glob("*.ipynb"):
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        for cell in notebook.cells:
            if cell.cell_type == "code":
                compile(cell.source, str(path), "exec")
