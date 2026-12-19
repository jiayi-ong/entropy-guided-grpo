"""GPU use, speed of play and cost estimates (E14)."""

from types import SimpleNamespace
from typing import Any

import pytest

from rl_pipeline.telemetry import GpuMonitor, play_speed, run_cost, serving_cost

PRICES = {"colab_units_per_hour": {"T4": 1.19, "L4": 1.71}, "dollars_per_unit": 0.0999}


def trace(moves: int, tokens_per_move: int = 3) -> Any:
    """A finished game, reduced to what the speed needs: its turns and their tokens."""
    turn = {"generated": {"token_ids": list(range(tokens_per_move))}}
    return SimpleNamespace(turns=[turn] * moves)


def test_costs_by_hand() -> None:
    cost = run_cost(2.0, PRICES, gpu="T4")
    assert cost["colab_units"] == pytest.approx(2.38)
    assert cost["dollars"] == pytest.approx(0.2378, abs=1e-4)
    assert run_cost(2.0, PRICES, gpu="L4")["colab_units"] == pytest.approx(3.42)
    serving = serving_cost(
        {"games_per_second": 1.45, "action_tokens_per_second": 43.5}, PRICES, gpu="T4"
    )
    # 1,000 games take 689.7 s, at 1.19 x 0.0999 dollars an hour.
    assert serving["dollars_per_1000_games"] == pytest.approx(0.0228, abs=1e-4)
    assert serving["dollars_per_million_action_tokens"] == pytest.approx(0.759, abs=1e-3)


def test_rounds_use_the_longest_game_in_each_batch() -> None:
    # Two batches of two games: 5 and 4 rounds, 9 in all, over 18 seconds.
    speed = play_speed([trace(5), trace(2), trace(1), trace(4)], seconds=18.0, batch_size=2)
    assert speed["seconds_per_move_round"] == pytest.approx(2.0)
    assert speed["games_per_second"] == pytest.approx(4 / 18)
    assert speed["action_tokens_per_second"] == pytest.approx(12 * 3 / 18)


def test_monitor_averages_and_resets() -> None:
    values = iter([40.0, 60.0, 90.0])
    monitor = GpuMonitor(read=lambda: next(values))
    monitor.sample()
    monitor.sample()
    assert monitor.mean_since_last() == 50.0
    assert monitor.mean_since_last() is None
    monitor.sample()
    assert monitor.mean_since_last() == 90.0


def test_monitor_samples_in_the_background() -> None:
    with GpuMonitor(every_seconds=0.001, read=lambda: 75.0) as monitor:
        while monitor.mean_since_last() is None:
            pass
    assert monitor.mean_since_last() in (None, 75.0)


def test_monitor_without_a_gpu_returns_none() -> None:
    monitor = GpuMonitor(read=lambda: None)
    monitor.sample()
    assert monitor.mean_since_last() is None
