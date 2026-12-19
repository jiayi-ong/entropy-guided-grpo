"""Run records for the exploratory notebooks: run folders, time budgets and check tables.

Every notebook run gets its own folder with the exact configuration and a fixed list of
environment facts. The environment record never copies environment variables, because
executed notebooks and their results are committed to a public repository.
"""

import importlib.metadata
import operator
import platform
import random
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from integration.artifacts import write_json

PROJECT = Path(__file__).resolve().parents[2]
PACKAGES = ("torch", "transformers", "trl", "peft", "accelerate", "numpy", "pandas")
OPERATORS: dict[str, Callable[[float, float], bool]] = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
}


def _utc_now() -> datetime:
    """Return the current UTC time. Tests replace this to freeze the clock."""
    return datetime.now(UTC)


def _git(*args: str) -> str | None:
    """Run a read-only git command in the project, or return None outside a repository."""
    try:
        result = subprocess.run(
            ["git", *args], cwd=PROJECT, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _environment(seed: int, started: datetime) -> dict[str, Any]:
    """Collect the fixed list of facts that identify where and how a run executed."""
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no")
    cuda = torch.cuda.is_available()
    properties = torch.cuda.get_device_properties(0) if cuda else None
    return {
        "git_commit": commit,
        "git_dirty": None if status is None else bool(status),
        "python": sys.version.split()[0],
        "os": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in PACKAGES},
        "cuda_available": cuda,
        "cuda_version": torch.version.cuda,
        "gpu_name": properties.name if properties else None,
        "gpu_capability": f"{properties.major}.{properties.minor}" if properties else None,
        "gpu_memory_gb": properties.total_memory / 1e9 if properties else None,
        "started_utc": started.isoformat(),
        "seed": seed,
    }


def start_run(
    notebook: str, config: dict[str, Any], output_root: Path, *, mode: str, seed: int
) -> Path:
    """Create a new run folder, seed every random generator, and record the run.

    The folder is output_root/<notebook>/<UTC time>-<commit sha7>-<mode>. It is created
    with exist_ok=False, so a rerun can never append raw rows to an earlier run.

    Args:
        notebook: The notebook's short name, for example "E2".
        config: The merged configuration, saved unchanged as config.json.
        output_root: The folder that holds every notebook's runs.
        mode: "pilot", "smoke", or "main" (a main run, such as E15).
        seed: Seed for Python's random, NumPy and Torch (CPU and CUDA).

    Returns:
        The new run folder.

    Raises:
        FileExistsError: If the folder already exists.
    """
    started = _utc_now()
    commit = _git("rev-parse", "HEAD")
    sha7 = commit[:7] if commit else "nogit"
    run_dir = output_root / notebook / f"{started:%Y%m%dT%H%M%SZ}-{sha7}-{mode}"
    run_dir.mkdir(parents=True, exist_ok=False)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    write_json(run_dir / "config.json", config)
    write_json(run_dir / "environment.json", _environment(seed, started))
    return run_dir


def time_left(started: float, budget_min: float) -> float:
    """Return the minutes left in a time budget.

    Args:
        started: The start time from time.monotonic().
        budget_min: The budget in minutes.

    Returns:
        Minutes remaining; negative once the budget is spent.
    """
    return budget_min - (time.monotonic() - started) / 60


def require_time(started: float, budget_min: float, needed_min: float, what: str) -> None:
    """Stop before starting work that cannot finish inside the budget.

    Used where every condition must get the same amount of work (E5's arms): running out
    of time must stop the notebook, never shorten one condition.

    Raises:
        RuntimeError: If fewer than needed_min minutes remain.
    """
    left = time_left(started, budget_min)
    if left < needed_min:
        raise RuntimeError(
            f"Not enough time left for {what}: {left:.1f} min left, {needed_min:.1f} min needed."
        )


def check_table(observed: dict[str, float], expectations: dict[str, list[Any]]) -> pd.DataFrame:
    """Compare observed values with predictions or gates written before the run.

    Args:
        observed: Measured values by name.
        expectations: Name to [operator, threshold], with operator one of <, <=, >, >=, ==.

    Returns:
        One row per expectation with columns name, observed, op, threshold and passed. A
        value that was never observed shows as NaN and does not pass.

    Raises:
        ValueError: If an operator is not one of the five above.
    """
    rows = []
    for name, (op, threshold) in expectations.items():
        if op not in OPERATORS:
            raise ValueError(f"Unknown operator {op!r} for {name}")
        value = observed.get(name, float("nan"))
        passed = bool(not pd.isna(value) and OPERATORS[op](float(value), float(threshold)))
        rows.append(
            {"name": name, "observed": value, "op": op, "threshold": threshold, "passed": passed}
        )
    return pd.DataFrame(rows, columns=["name", "observed", "op", "threshold", "passed"])
