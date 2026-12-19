"""E13 resumes its queue at the run level, from what it exported.

The test runs E13 twice in smoke mode with the same output root. Between the two sessions it
deletes the last run's zip and its entry in progress.json, as a crash right after training
would leave them. The second session must train exactly that run and reach the same results.
It runs only when RUN_NOTEBOOK_SMOKE=1, like the other notebook smoke tests.
"""

import json
import os
from pathlib import Path

import nbformat
import pytest

NOTEBOOK = (
    Path(__file__).resolve().parents[1]
    / "notebooks"
    / "experiments"
    / "E13_per_move_credit_in_training.ipynb"
)


# A session's own settings, changed between the two sessions: they must not start a new queue.
SESSION_EDITS = {
    "SESSION_BUDGET_MIN = 720": "SESSION_BUDGET_MIN = 700",
    "FIRST_RUN_MINUTES = 150": "FIRST_RUN_MINUTES = 140",
    "MEMORY_LEFT_GIB = 1.0": "MEMORY_LEFT_GIB = 2.0",
}


def execute(edits: dict[str, str] | None = None) -> None:
    from nbclient import NotebookClient

    notebook = nbformat.read(NOTEBOOK, as_version=4)
    for old, new in (edits or {}).items():
        cells = [cell for cell in notebook.cells if old in cell.source]
        assert len(cells) == 1, f"{old!r} must be in exactly one cell."
        cells[0].source = cells[0].source.replace(old, new)
    client = NotebookClient(
        notebook,
        timeout=900,
        kernel_name="python3",
        resources={"metadata": {"path": str(NOTEBOOK.parent)}},
    )
    client.execute()


@pytest.mark.skipif(os.environ.get("RUN_NOTEBOOK_SMOKE") != "1", reason="Set RUN_NOTEBOOK_SMOKE=1")
def test_e13_resumes_from_its_exports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXPLORE_MODE", "smoke")
    monkeypatch.setenv("EXPLORE_OUTPUT_ROOT", str(tmp_path))
    execute()
    (store,) = (tmp_path / "queue_store").iterdir()
    progress = json.loads((store / "progress.json").read_text(encoding="utf-8"))
    first_final = json.loads((store / "final.json").read_text(encoding="utf-8"))
    keys = list(progress["runs"])
    assert all(entry["status"] == "done" for entry in progress["runs"].values())
    last = keys[-1]
    (store / "runs" / progress["runs"][last]["zip"]).unlink()
    del progress["runs"][last]
    (store / "progress.json").write_text(json.dumps(progress), encoding="utf-8")
    (store / "final.json").unlink()

    execute(SESSION_EDITS)
    sessions = sorted(p for p in (tmp_path / "E13").iterdir() if p.is_dir())
    assert len(sessions) == 2, sessions
    second = json.loads((sessions[1] / "summary.json").read_text(encoding="utf-8"))
    assert second["trained_this_session"] == [last]
    progress = json.loads((store / "progress.json").read_text(encoding="utf-8"))
    assert set(progress["runs"]) == set(keys)
    assert all(entry["status"] == "done" for entry in progress["runs"].values())
    # Each run records the device it trained on, so a change between stages shows.
    assert {entry["gpu"] for entry in progress["runs"].values()} == {"cpu"}
    second_final = json.loads((store / "final.json").read_text(encoding="utf-8"))
    assert second_final["check"]["tests"] == first_final["check"]["tests"]
    assert [row["seed"] for row in second_final["contrasts"]] == [
        row["seed"] for row in first_final["contrasts"]
    ]
