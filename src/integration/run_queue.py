"""A queue of training runs that resumes at the run level from what it exported (E13).

E13 works through a fixed queue of runs (cell, seed) across as many Colab sessions as it takes.
Its state lives in one folder of the shared Drive (the store):

    <store>/progress.json        which runs are done or failed, with each zip's sha256
    <store>/runs/<key>.zip       one zip per finished run, written when the run ends

The progress file is the queue's only state, and the zips are its only results. A run counts
as done only when both are present and agree: its entry says "done" and its zip has the
recorded sha256. Drive copies files to the cloud in the background, so a disconnect soon after
an export can lose either one; the run then simply runs again. Nothing inside a run is resumed:
a run cut off partway left nothing exported and starts again from its beginning.

What a person does by hand, and only this:
- A run that raised an error is recorded as failed, and the queue stops at it. Set
  RETRY_FAILED in E13's config cell to run it again.
- A run whose gates failed is recorded as done, and the team decides whether to keep it. To
  replace it, delete its entry from progress.json; the next session runs it again, and the
  earlier zip is kept under a "replaced" name when the new one is exported.

Every write goes to a temporary file in the same folder first, then is renamed, so a write that
is cut off leaves the previous file whole.
"""

import os
import shutil
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from integration.artifacts import file_hash, load_json, write_json

PROGRESS = "progress.json"


def run_key(cell: str, seed: int) -> str:
    """The name of one run in the queue, for example "B_m4-s2"."""
    return f"{cell}-s{seed}"


def new_progress(*, queue_id: str, commit: str, fingerprint: str) -> dict[str, Any]:
    """An empty progress record for a queue.

    Args:
        queue_id: The queue's name, which also names its store.
        commit: The commit every run of the queue must come from.
        fingerprint: The fingerprint of the queue's configuration.
    """
    return {
        "queue_id": queue_id,
        "commit": commit,
        "fingerprint": fingerprint,
        "runs": {},
        "lost": [],
    }


def save_progress(store: Path, progress: dict[str, Any]) -> None:
    """Write progress.json through a temporary file and a rename (`write_json`)."""
    write_json(store / PROGRESS, progress)


def check_progress(store: Path, *, queue_id: str, commit: str, fingerprint: str) -> dict[str, Any]:
    """Read a queue's progress and keep only the runs whose zips are really there.

    Args:
        store: The queue's folder.
        queue_id: The queue's name, as this session computes it.
        commit: This session's commit.
        fingerprint: This session's configuration fingerprint.

    Returns:
        The progress record. A "done" entry whose zip is missing or has another sha256 has
        been moved to "lost", with the reason, so that run runs again.

    Raises:
        ValueError: If the stored queue has another id, commit or fingerprint: runs from
            different code or settings must never mix in one queue.
    """
    path = store / PROGRESS
    if not path.exists():
        return new_progress(queue_id=queue_id, commit=commit, fingerprint=fingerprint)
    progress = load_json(path)
    for name, expected in (
        ("queue_id", queue_id),
        ("commit", commit),
        ("fingerprint", fingerprint),
    ):
        if progress[name] != expected:
            raise ValueError(
                f"{path} belongs to another queue: its {name} is {progress[name]!r}, "
                f"this session's is {expected!r}."
            )
    moved = False
    for key, entry in list(progress["runs"].items()):
        if entry["status"] != "done":
            continue
        zip_path = store / "runs" / entry["zip"]
        if not zip_path.exists():
            reason = "zip missing"
        elif file_hash(zip_path) != entry["sha256"]:
            reason = "zip has another sha256"
        else:
            continue
        progress["lost"].append(
            {"key": key, "reason": reason, "found_utc": _now(), "entry": progress["runs"].pop(key)}
        )
        moved = True
    if moved:
        save_progress(store, progress)
    return progress


def remaining_runs(
    queue: Sequence[tuple[str, int]], progress: dict[str, Any], *, retry_failed: bool
) -> list[tuple[str, int]]:
    """The runs still to do, in queue order.

    Args:
        queue: (cell, seed) pairs in the order they run.
        progress: From `check_progress`.
        retry_failed: Run failed runs again instead of stopping at them.

    Raises:
        RuntimeError: If a run failed and `retry_failed` is False; the message names the run
            and its error.
    """
    runs = progress["runs"]
    failed = [key for key, entry in runs.items() if entry["status"] == "failed"]
    if failed and not retry_failed:
        details = "; ".join(f"{key}: {runs[key].get('error')}" for key in failed)
        raise RuntimeError(
            f"Failed runs stop the queue ({details}). Inspect them, then set RETRY_FAILED."
        )
    return [
        (cell, seed)
        for cell, seed in queue
        if runs.get(run_key(cell, seed), {}).get("status") != "done"
    ]


def export_run(zip_path: Path, store: Path, key: str) -> tuple[str, str]:
    """Copy a run's zip into the store, verified, under its final name.

    The copy goes to "<key>.zip.partial", its sha256 is checked against the original's, and
    only then is it renamed to "<key>.zip", so a zip with the final name is always whole. If
    "<key>.zip" already exists (a run being replaced, or a zip whose progress entry was lost),
    it is first renamed to "<key>.replaced-<UTC>.zip": no exported run is ever overwritten,
    and only the progress entry says which zip counts.

    Returns:
        (the zip's file name in <store>/runs, its sha256).

    Raises:
        OSError: If the copy's sha256 differs from the original's.
    """
    folder = store / "runs"
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / f"{key}.zip"
    partial = folder / f"{key}.zip.partial"
    shutil.copyfile(zip_path, partial)
    sha256 = file_hash(zip_path)
    if file_hash(partial) != sha256:
        raise OSError(f"The copy of {zip_path.name} in {folder} differs from the original.")
    if final.exists():
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        os.replace(final, folder / f"{key}.replaced-{stamp}.zip")
    os.replace(partial, final)
    return final.name, sha256


def record_run(store: Path, progress: dict[str, Any], key: str, entry: dict[str, Any]) -> None:
    """Set one run's entry and save the progress file.

    Args:
        store: The queue's folder.
        progress: The progress record, changed in place.
        key: The run's `run_key`.
        entry: Its record: status ("done" or "failed"), cell, seed, zip, sha256,
            gates_passed, error, started_utc, ended_utc, minutes and session.
    """
    progress["runs"][key] = entry
    save_progress(store, progress)


def _now() -> str:
    return datetime.now(UTC).isoformat()
