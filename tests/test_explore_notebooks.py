"""An optional smoke run of every exploratory notebook.

The smoke test executes a notebook end to end on CPU with the tiny local model and the
fixture table; it runs only when RUN_NOTEBOOK_SMOKE=1 (the CI "notebooks" job), because a
full pass takes minutes.
"""

import os
from pathlib import Path

import nbformat
import pytest

EXPLORE = Path(__file__).resolve().parents[1] / "notebooks" / "experiments"
# E14's analysis needs a finished search: tests/test_e14_sessions.py runs both notebooks.
# E14's two reviews read a local copy of the search's Drive results and have no smoke mode.
NOT_SMOKE_RUN = {"E14_analysis.ipynb", "E14_search_review.ipynb", "E14_pairs_review.ipynb"}
NOTEBOOKS = sorted(p for p in EXPLORE.glob("E*.ipynb") if p.name not in NOT_SMOKE_RUN)


def test_explore_notebooks_exist() -> None:
    assert NOTEBOOKS, "No notebooks/experiments/E*.ipynb found."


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
