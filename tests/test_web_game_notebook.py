"""The Colab notebook that records a model's replay (notebooks/08_web_replays.ipynb)."""

from pathlib import Path

import nbformat

NOTEBOOK = Path("notebooks/08_web_replays.ipynb")


def test_web_replays_notebook_cells_compile() -> None:
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            compile(cell.source, f"08 cell {index}", "exec")


def test_web_replays_notebook_has_one_inputs_cell_and_no_outputs() -> None:
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert sum("Inputs and paths" in cell.source for cell in code) == 1
    assert all(not cell.outputs for cell in code)


def test_web_replays_setup_cell_matches_the_shared_setup_code() -> None:
    # Only the pinned commit may differ from notebooks/experiments/setup_cell.py.
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    setup = next(cell.source for cell in notebook.cells if "GIT_REF = " in cell.source)
    shared = Path("notebooks/experiments/setup_cell.py").read_text(encoding="utf-8")
    strip = [line for line in shared.splitlines() if not line.startswith("GIT_REF = ")]
    assert [line for line in setup.splitlines() if not line.startswith("GIT_REF = ")] == strip
