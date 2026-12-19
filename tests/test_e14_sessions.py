"""E14's two notebooks together: two sessions share one search.

It runs only when RUN_NOTEBOOK_SMOKE=1, like the other notebook smoke runs.
"""

import hashlib
import os
import shutil
import zipfile
from pathlib import Path
from typing import Any

import nbformat
import pytest

from integration.artifacts import load_json

EXPLORE = Path(__file__).resolve().parents[1] / "notebooks" / "experiments"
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


@pytest.fixture(scope="module")
def finished_search(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str, str]:
    """Two sessions, one after the other: the output folder, and what each one printed."""
    root = tmp_path_factory.mktemp("e14")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("EXPLORE_MAX_JOBS", "2")
        first = run_notebook("E14_automatic_search.ipynb", root, patch)
        patch.delenv("EXPLORE_MAX_JOBS")
        patch.setenv("EXPLORE_GPU", "L4")  # the second session stands in for one on an L4
        return root, first, run_notebook("E14_automatic_search.ipynb", root, patch)


def test_two_sessions_share_one_search(finished_search: tuple[Path, str, str]) -> None:
    root, first, second = finished_search
    assert "recovery check passed" in first and "already passed" in second
    (store,) = (root / "search_store").iterdir()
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
    assert {"test-start", "test-B-p51", "test-I-p51"} <= tested
    assert [row["gpu"] for row in results if row["phase"] == "search"] == ["T4", "T4", "L4"]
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


def hashes(store: Path) -> dict[str, str]:
    """Every file of the store except the analyses, with its hash."""
    return {
        path.relative_to(store).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in store.rglob("*")
        if path.is_file() and path.relative_to(store).parts[0] != "analysis"
    }


def test_analysis_reads_the_finished_search_and_changes_nothing(
    finished_search: tuple[Path, str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    root = finished_search[0]
    (store,) = (root / "search_store").iterdir()
    before = hashes(store)
    run_notebook("E14_analysis.ipynb", root, monkeypatch)
    assert hashes(store) == before
    (folder,) = (store / "analysis").iterdir()
    for name in ("summary.json", "decision.md", "environment.json", "comparison.csv"):
        assert (folder / name).exists(), f"{name} was not written."
    assert {"search_order.png", "settings.png", "learning_curves.png", "h1_pairs.png"} <= {
        path.name for path in (folder / "figures").iterdir()
    }
    summary = load_json(folder / "summary.json")
    results = results_of(store)
    halves = [row["slot"] for row in results if row["arm"] in ("B", "I") and row["phase"] == "test"]
    complete = {slot[-2:] for slot in halves if slot.replace("-B-", "-I-") in halves} & {
        slot[-2:] for slot in halves if slot.replace("-I-", "-B-") in halves
    }
    assert summary["h1"]["pairs"] == len(complete) >= 2
    assert {row["gpu"] for row in summary["pairs_by_gpu"]} == {"L4"}
    assert summary["h1"]["verdict"] in ("H1 supported", "no gain as large as 10%", "inconclusive")
    counts = {
        status: sum(row["status"] == status for row in results)
        for status in ("finished", "stopped")
    }
    assert summary["runs_by_status"] == {name: n for name, n in counts.items() if n}
    assert summary["h1"]["verdict"] in (folder / "decision.md").read_text("utf-8")


def test_analysis_works_without_pairs(
    finished_search: tuple[Path, str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The search may be stopped for good before any pair is complete, or before a choice is made.
    shutil.copytree(finished_search[0] / "search_store", tmp_path / "search_store")
    (store,) = (tmp_path / "search_store").iterdir()
    shutil.rmtree(store / "analysis", ignore_errors=True)
    shutil.rmtree(store / "choice")
    for folder in ("results", "claims"):
        for path in (store / folder).glob("test-*"):
            path.unlink()
    run_notebook("E14_analysis.ipynb", tmp_path, monkeypatch)
    (output,) = (store / "analysis").iterdir()
    summary = load_json(output / "summary.json")
    assert summary["h1"]["verdict"] == "too few pairs" and summary["h1"]["pairs"] == 0
    assert summary["chosen"] is None
