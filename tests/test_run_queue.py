"""A run queue's progress file: run-level resume from verified zips (E13)."""

import os
from pathlib import Path
from typing import Any

import pytest

from integration.artifacts import load_json
from integration.run_queue import (
    check_progress,
    export_run,
    new_progress,
    record_run,
    remaining_runs,
    run_key,
    save_progress,
)

IDENTITY = {"queue_id": "q", "commit": "abc", "fingerprint": "f"}


def done(store: Path, progress: dict[str, Any], key: str, content: bytes = b"zip") -> None:
    source = store.parent / f"{key}.zip"
    source.write_bytes(content)
    name, sha = export_run(source, store, key)
    record_run(store, progress, key, {"status": "done", "zip": name, "sha256": sha})


def test_run_key_names_cell_and_seed() -> None:
    assert run_key("B_m4", 2) == "B_m4-s2"


def test_a_done_run_is_skipped(tmp_path: Path) -> None:
    store = tmp_path / "store"
    progress = check_progress(store, **IDENTITY)
    done(store, progress, "B_game-s0")
    progress = check_progress(store, **IDENTITY)
    queue = [("B_game", 0), ("I_game", 0)]
    assert remaining_runs(queue, progress, retry_failed=False) == [("I_game", 0)]


def test_check_progress_drops_an_entry_without_its_zip(tmp_path: Path) -> None:
    store = tmp_path / "store"
    progress = check_progress(store, **IDENTITY)
    done(store, progress, "B_game-s0")
    (store / "runs" / "B_game-s0.zip").write_bytes(b"truncated")
    progress = check_progress(store, **IDENTITY)
    assert "B_game-s0" not in progress["runs"] and progress["lost"][0]["key"] == "B_game-s0"
    assert load_json(store / "progress.json")["lost"]  # saved


def test_check_progress_drops_an_entry_whose_zip_is_missing(tmp_path: Path) -> None:
    store = tmp_path / "store"
    progress = check_progress(store, **IDENTITY)
    done(store, progress, "B_game-s0")
    (store / "runs" / "B_game-s0.zip").unlink()
    progress = check_progress(store, **IDENTITY)
    assert remaining_runs([("B_game", 0)], progress, retry_failed=False) == [("B_game", 0)]


def test_check_progress_ignores_a_zip_without_an_entry(tmp_path: Path) -> None:
    store = tmp_path / "store"
    (store / "runs").mkdir(parents=True)
    (store / "runs" / "B_game-s0.zip").write_bytes(b"zip")
    progress = check_progress(store, **IDENTITY)
    assert remaining_runs([("B_game", 0)], progress, retry_failed=False) == [("B_game", 0)]


def test_check_progress_refuses_another_queue(tmp_path: Path) -> None:
    store = tmp_path / "store"
    save_progress(store, new_progress(**IDENTITY))
    with pytest.raises(ValueError):
        check_progress(store, **{**IDENTITY, "commit": "def"})


def test_a_failed_run_stops_the_queue_unless_retried(tmp_path: Path) -> None:
    store = tmp_path / "store"
    progress = check_progress(store, **IDENTITY)
    record_run(store, progress, "B_game-s0", {"status": "failed", "error": "boom"})
    with pytest.raises(RuntimeError, match="boom"):
        remaining_runs([("B_game", 0)], progress, retry_failed=False)
    assert remaining_runs([("B_game", 0)], progress, retry_failed=True) == [("B_game", 0)]


def test_export_run_keeps_an_earlier_zip(tmp_path: Path) -> None:
    store = tmp_path / "store"
    progress = check_progress(store, **IDENTITY)
    done(store, progress, "B_game-s0", b"first")
    done(store, progress, "B_game-s0", b"second")
    assert (store / "runs" / "B_game-s0.zip").read_bytes() == b"second"
    assert len(list((store / "runs").glob("B_game-s0.replaced-*.zip"))) == 1


def test_a_cut_off_save_keeps_the_previous_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = tmp_path / "store"
    save_progress(store, new_progress(**IDENTITY))

    def cut(*args: Any) -> None:
        raise OSError("cut")

    monkeypatch.setattr(os, "replace", cut)
    with pytest.raises(OSError):
        save_progress(store, {**new_progress(**IDENTITY), "runs": {"x": {}}})
    assert load_json(store / "progress.json")["runs"] == {}
