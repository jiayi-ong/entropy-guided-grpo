"""E13's replicated design: seed contrasts, the partway check and the primary results."""

from typing import Any

import pandas as pd
import pytest

from statistical_analysis.credit_replicates import partway_check, primary_results, seed_contrasts


def endpoints(rows: list[tuple[str, int, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["cell", "seed", "M", "E"])


def stage_one(m_step: float, e_step: float) -> pd.DataFrame:
    # Per-cell M values 8.0, 8.0 + m_step, 8.0 + 2 m_step: their SD is m_step; the same for E.
    return endpoints(
        [
            (cell, s, 8.0 + m_step * s, 0.70 + e_step * s)
            for cell in ("B_game", "I_game")
            for s in range(3)
        ]
    )


CHECK: dict[str, Any] = {
    "seeds_per_cell": 3,
    "smallest_learning": 0.5,
    "smallest_separation": 0.05,
    "level": 0.95,
    "power": 0.8,
}


def test_seed_contrasts_follow_the_formulas() -> None:
    table = endpoints(
        [
            ("B_game", 0, 8.0, 0.70),
            ("B_m4", 0, 7.0, 0.71),
            ("I_game", 0, 8.4, 0.72),
            ("I_m4", 0, 7.8, 0.80),
        ]
    )
    row = seed_contrasts(table).loc[0]
    assert row["L"] == pytest.approx(0.5 * ((8.0 - 7.0) + (8.4 - 7.8)))
    assert row["S"] == pytest.approx((0.80 - 0.71) - (0.72 - 0.70))


def test_seed_contrasts_need_all_four_cells() -> None:
    with pytest.raises(ValueError):
        seed_contrasts(
            endpoints([("B_game", 0, 8.0, 0.7), ("B_m4", 0, 7.0, 0.7), ("I_game", 0, 8.0, 0.7)])
        )


def test_seed_contrasts_refuse_a_cell_twice() -> None:
    rows = [(cell, 0, 8.0, 0.7) for cell in ("B_game", "B_m4", "I_game", "I_m4")]
    with pytest.raises(ValueError):
        seed_contrasts(endpoints([*rows, ("B_m4", 0, 7.0, 0.7)]))


def test_partway_check_continues_with_both_tests() -> None:
    result = partway_check(stage_one(0.15, 0.005), **CHECK)
    assert (result["n_learning"], result["n_separation"]) == (3, 3)
    assert result["continue"] and result["tests"] == ["learning", "separation"]


def test_partway_check_keeps_the_test_that_fits() -> None:
    result = partway_check(stage_one(0.15, 0.02), **CHECK)
    assert result["n_separation"] == 8 and result["tests"] == ["learning"] and result["continue"]


def test_partway_check_stops_when_nothing_fits() -> None:
    result = partway_check(stage_one(0.25, 0.02), **CHECK)
    assert (result["n_learning"], result["n_separation"]) == (5, 8)
    assert not result["continue"] and result["tests"] == []


def test_partway_check_reads_only_per_game_cells() -> None:
    with pytest.raises(ValueError):
        partway_check(endpoints([("B_m4", s, 8.0, 0.7) for s in range(3)]), **CHECK)


def test_partway_check_needs_every_seed_of_both_cells() -> None:
    with pytest.raises(ValueError):
        partway_check(stage_one(0.15, 0.005).iloc[:-1], **CHECK)


def test_primary_results_give_a_verdict_per_test() -> None:
    contrasts = pd.DataFrame(
        {"L": [0.9, 1.0, 1.1], "S": [0.0, 0.01, -0.01]}, index=pd.Index(range(3), name="seed")
    )
    results = primary_results(
        contrasts,
        tests=["learning", "separation"],
        smallest_learning=0.5,
        smallest_separation=0.05,
        level=0.95,
    )
    assert results["learning"]["verdict"] == "works" and results["learning"]["seeds"] == 3
    assert results["separation"]["verdict"] == "does not work"


def test_primary_results_leave_out_tests_not_run() -> None:
    contrasts = pd.DataFrame({"L": [0.9, 1.0, 1.1], "S": [0.0, 0.01, -0.01]})
    results = primary_results(
        contrasts, tests=["learning"], smallest_learning=0.5, smallest_separation=0.05, level=0.95
    )
    assert list(results) == ["learning"]
