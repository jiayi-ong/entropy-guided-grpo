"""Run records, time budgets and check tables shared by the experiment notebooks."""

import json
import random
import re
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
import torch

from integration import runs
from integration.runs import check_table, require_time, start_run, time_left

ENV_KEYS = {
    "git_commit",
    "git_dirty",
    "python",
    "os",
    "packages",
    "cuda_available",
    "cuda_version",
    "gpu_name",
    "gpu_capability",
    "gpu_memory_gb",
    "started_utc",
    "seed",
}


def test_start_run_writes_whitelisted_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "hf_" + "x" * 34
    monkeypatch.setenv("HF_TOKEN", secret)
    run = start_run("E0", {"a": 1}, tmp_path, mode="smoke", seed=3)
    text = (run / "environment.json").read_text()
    assert set(json.loads(text)) == ENV_KEYS
    assert secret not in text
    assert json.loads((run / "config.json").read_text()) == {"a": 1}
    assert run.parent == tmp_path / "E0"
    assert re.fullmatch(r"\d{8}T\d{6}Z-([0-9a-f]{7}|nogit)-smoke", run.name)


def test_start_run_seeds_all_generators(tmp_path: Path) -> None:
    start_run("E0", {}, tmp_path, mode="smoke", seed=3)
    drawn = (random.random(), float(np.random.rand()), torch.rand(1).item())
    random.seed(3)
    np.random.seed(3)
    torch.manual_seed(3)
    assert drawn == (random.random(), float(np.random.rand()), torch.rand(1).item())


def test_start_run_never_reuses_a_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    frozen = datetime(2026, 12, 6, 12, 0, 0, tzinfo=UTC)
    monkeypatch.setattr(runs, "_utc_now", lambda: frozen)
    start_run("E0", {}, tmp_path, mode="smoke", seed=0)
    with pytest.raises(FileExistsError):
        start_run("E0", {}, tmp_path, mode="smoke", seed=0)


def test_time_left_counts_down_in_minutes() -> None:
    assert time_left(time.monotonic() - 120, 3) == pytest.approx(1.0, abs=0.01)


def test_require_time_raises_before_an_unfinishable_condition() -> None:
    started = time.monotonic() - 50 * 60
    require_time(started, 60, 5, "arm B")
    with pytest.raises(RuntimeError, match="arm S"):
        require_time(started, 60, 15, "arm S")


def test_check_table_marks_missing_values_failed() -> None:
    table = check_table({"x": 0.97, "z": 2.0}, {"x": [">=", 0.95], "y": ["<", 1], "z": ["==", 3]})
    passed = table.set_index("name")["passed"]
    assert passed["x"]
    assert not passed["y"]
    assert not passed["z"]
    assert list(table.columns) == ["name", "observed", "op", "threshold", "passed"]


def _null_paths(value: object, prefix: str = "") -> list[str]:
    if isinstance(value, dict):
        return [p for key, item in value.items() for p in _null_paths(item, f"{prefix}{key}.")]
    return [prefix.rstrip(".")] if value is None else []


def test_shared_config_lists_every_null_as_pending() -> None:
    shared = json.loads(Path("configs/experiments/shared.json").read_text())
    pending = shared["pending"]
    for path in _null_paths({k: v for k, v in shared.items() if k != "pending"}):
        assert path in pending, f"{path} is null but no notebook is named to decide it"


def test_check_table_rejects_unknown_operators() -> None:
    with pytest.raises(ValueError, match="~"):
        check_table({"x": 1.0}, {"x": ["~", 1.0]})
