"""Structure checks for every exploratory notebook, and an optional smoke run of each.

The structure test runs everywhere. The smoke test executes a notebook end to end on CPU
with the tiny local model and the fixture table; it runs only when RUN_NOTEBOOK_SMOKE=1
(the CI "notebooks" job), because a full pass takes minutes.
"""

import io
import os
import re
import tokenize
from pathlib import Path

import nbformat
import pytest

EXPLORE = Path(__file__).resolve().parents[1] / "notebooks" / "explore"
NOTEBOOKS = sorted(EXPLORE.glob("E*.ipynb"))
REQUIRED_MARKDOWN = (
    "How to read this",
    "Your observations",
    "Prediction check",
    "Gates",
    "Decision record",
)
MAX_CELL_LINES = 40
MAX_COMMENT_LINES = 3


def comment_lines(source: str) -> int:
    """Whole-line comments only; a "#" inside a string (such as a markdown heading) is not one."""
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    return sum(1 for t in tokens if t.type == tokenize.COMMENT and t.line.strip().startswith("#"))


def test_explore_notebooks_exist() -> None:
    assert NOTEBOOKS, "No notebooks/explore/E*.ipynb found."


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_explore_notebook_structure(path: Path) -> None:
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    setup = (EXPLORE / "setup_cell.py").read_text(encoding="utf-8")
    assert code[0].source.strip() == setup.strip(), "The first code cell must be setup_cell.py."
    for index, cell in enumerate(code):
        assert not cell.outputs and cell.execution_count is None, f"Cell {index} has outputs."
        assert not re.search(r"^\s*class\s", cell.source, re.MULTILINE), "No classes."
        if index == 0:
            continue  # The canonical setup cell is checked against setup_cell.py instead.
        lines = cell.source.splitlines()
        assert len(lines) <= MAX_CELL_LINES, f"Code cell {index} has {len(lines)} lines."
        assert comment_lines(cell.source) <= MAX_COMMENT_LINES, f"Code cell {index}: long comments."
    markdown = "\n".join(c.source for c in notebook.cells if c.cell_type == "markdown")
    for phrase in REQUIRED_MARKDOWN:
        assert phrase in markdown, f"Missing a {phrase!r} section."


@pytest.mark.skipif(os.environ.get("RUN_NOTEBOOK_SMOKE") != "1", reason="Set RUN_NOTEBOOK_SMOKE=1")
@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_explore_notebook_runs_in_smoke_mode(
    path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nbclient import NotebookClient

    monkeypatch.setenv("EXPLORE_MODE", "smoke")
    monkeypatch.setenv("EXPLORE_OUTPUT_ROOT", str(tmp_path))
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=900,
        kernel_name="python3",
        resources={"metadata": {"path": str(path.parent)}},
    )
    client.execute()
    # The export cell writes the run's zip next to its folder, so count folders only.
    runs = [p for p in (tmp_path / path.stem.split("_")[0]).iterdir() if p.is_dir()]
    assert len(runs) == 1, runs
    for name in ("summary.json", "decision.md", "environment.json"):
        assert (runs[0] / name).exists(), f"{name} was not written."
