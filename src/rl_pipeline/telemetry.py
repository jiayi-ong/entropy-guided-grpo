"""What a run costs to train and to serve: GPU use, speed of play and dollars (E14).

Costs are estimates. Colab does not tell a notebook how many compute units it used, so units are
hours times the rate in configs/experiments/search.json.
"""

import subprocess
import threading
from collections.abc import Callable, Sequence
from types import TracebackType
from typing import Any

from contracts import Trajectory


def nvidia_smi_utilization() -> float | None:
    """The GPU's utilization now, in percent, or None without a readable GPU."""
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
        return float(output.splitlines()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


class GpuMonitor:
    """Reads the GPU's utilization every few seconds, in a background thread."""

    def __init__(
        self,
        *,
        every_seconds: float = 5.0,
        read: Callable[[], float | None] = nvidia_smi_utilization,
    ) -> None:
        """Args: every_seconds: Time between readings. read: Replaced in tests."""
        self.every_seconds = every_seconds
        self.read = read
        self._values: list[float] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> "GpuMonitor":
        self._thread.start()
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self._stop.set()
        self._thread.join(timeout=15)

    def _run(self) -> None:
        while not self._stop.wait(self.every_seconds):
            self.sample()

    def sample(self) -> None:
        """Take one reading; an unreadable value is left out."""
        value = self.read()
        if value is not None:
            with self._lock:
                self._values.append(value)

    def mean_since_last(self) -> float | None:
        """The mean of the readings since the previous call, or None if there were none."""
        with self._lock:
            values, self._values = self._values, []
        return sum(values) / len(values) if values else None


def play_speed(traces: Sequence[Trajectory], seconds: float, batch_size: int) -> dict[str, float]:
    """Latency and throughput of a timed batch of finished games.

    Args:
        traces: The games, in the order they were played.
        seconds: How long they took together.
        batch_size: Games played at the same time.

    Returns:
        games_per_second and action_tokens_per_second (throughput), and seconds_per_move_round
        (latency): one round is one move by every unfinished game of a batch, so a batch has as
        many rounds as its longest game has moves.
    """
    moves = [len(trace.turns) for trace in traces]
    rounds = sum(max(moves[i : i + batch_size]) for i in range(0, len(moves), batch_size))
    tokens = 0
    for trace in traces:
        for turn in trace.turns:
            tokens += len(turn["generated"]["token_ids"])  # type: ignore[index]
    return {
        "games_per_second": len(traces) / seconds,
        "action_tokens_per_second": tokens / seconds,
        "seconds_per_move_round": seconds / max(rounds, 1),
    }


def run_cost(hours: float, prices: dict[str, Any], *, gpu: str) -> dict[str, float]:
    """Colab units and dollars for some hours on a GPU type ("T4" or "L4")."""
    units = hours * prices["colab_units_per_hour"][gpu]
    return {"colab_units": units, "dollars": units * prices["dollars_per_unit"]}


def serving_cost(speed: dict[str, float], prices: dict[str, Any], *, gpu: str) -> dict[str, float]:
    """The estimated cost of serving the trained model.

    It assumes one GPU of this type at Colab's price, always busy, playing as many games together as the
    measurement did.
    """
    per_second = run_cost(1 / 3600, prices, gpu=gpu)["dollars"]
    return {
        "dollars_per_1000_games": 1000 / speed["games_per_second"] * per_second,
        "dollars_per_million_action_tokens": 1e6 / speed["action_tokens_per_second"] * per_second,
    }
