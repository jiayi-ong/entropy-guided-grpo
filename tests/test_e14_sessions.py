"""E14's two notebooks together: two sessions share one search.

It runs only when RUN_NOTEBOOK_SMOKE=1, like the other notebook smoke runs.
"""

import hashlib
import os
import zipfile
from pathlib import Path
from typing import Any

import nbformat
import pytest

from integration.artifacts import load_json

EXPLORE = Path(__file__).resolve().parents[1] / "notebooks" / "explore"
pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_NOTEBOOK_SMOKE") != "1", reason="Set RUN_NOTEBOOK_SMOKE=1"
)


def run_notebook(name: str, output_root: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Run a notebook in smoke mode and return everything it printed."""
    from nbclient import NotebookClient

    monkeypatch.setenv("EXPLORE_MODE", "smoke")
    monkeypatch.setenv("EXPLORE_OUTPUT_ROOT", str(output_root))
    notebook = nbformat.read(EXPLORE / name, as_version=4)
    NotebookClient(
        notebook,
        timeout=900,
        kernel_name="python3",
        resources={"metadata": {"path": str(EXPLORE)}},
    ).execute()
    outputs = [output for cell in notebook.cells for output in cell.get("outputs", [])]
    return "\n".join(output.get("text", "") for output in outputs)


def results_of(store: Path) -> list[dict[str, Any]]:
    return [load_json(path) for path in sorted((store / "results").glob("*.json"))]


def test_two_sessions_share_one_search(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXPLORE_MAX_JOBS", "2")
    first = run_notebook("E14_automatic_search.ipynb", tmp_path, monkeypatch)
    assert "recovery check passed" in first
    monkeypatch.delenv("EXPLORE_MAX_JOBS")
    second = run_notebook("E14_automatic_search.ipynb", tmp_path, monkeypatch)
    assert "already passed" in second

    (store,) = (tmp_path / "search_store").iterdir()
    results = results_of(store)
    assert len({row["session"] for row in results}) == 2
    assert len({row["run_id"] for row in results}) == len(results) == 10
    assert all(row["status"] in ("finished", "stopped") for row in results)
    assert [row["slot"] for row in results if row["phase"] == "search"] == [
        "search-01",
        "search-02",
        "search-03",
    ]
    tested = {row["slot"] for row in results if row["phase"] == "test"}
    assert {"test-start", "test-B-p01", "test-I-p01"} <= tested
    assert len(list((store / "choice").glob("*.json"))) == 1
    for row in results:
        path = store / "results" / row["zip"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
        if row["arm"] != "start":
            assert "adapter/adapter_model.safetensors" in zipfile.ZipFile(path).namelist()
    # The I-vs-B part shows training health, but no reward and no score.
    after_choice = second.split("Chosen for the H1 test")[1]
    assert "reward hidden" in after_choice and "scores hidden" in after_choice
    assert "episode_reward" not in second and "rollout/success" not in second
