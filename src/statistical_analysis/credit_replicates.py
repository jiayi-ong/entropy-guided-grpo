"""E13's replicated test of per-move credit: seed contrasts, the partway check and the verdicts.

E13 trains four cells, credit rule (per-game, M4) × arm (B, I), at the same training seeds. The
training run is the unit: the 200 dev games are fixed, so a run's greedy endpoints vary only with
its training. Per run, at the last update, in greedy dev play:

    M = the mean failure-penalized moves;  E = the mean early question EIG
    (eligible questions asked with more than 2 candidates left).

Per seed s, from the four runs at that seed:

    L_s = ½ [(M_B_game − M_B_m4) + (M_I_game − M_I_m4)]    learning: moves saved by M4
    S_s = (E_I_m4 − E_B_m4) − (E_I_game − E_B_game)          separation: how much more arm I's
                                                              early questions differ from arm B's
                                                              under M4 than under per-game credit

Each test is a t interval over seeds, read against 0 and a smallest effect worth having
(`effect_verdict`). Before any M4 run, the partway check asks whether the queue's seeds per
cell can settle each test, using the seed spread of the two per-game cells. Assuming the four
runs of a seed are independent (correlation within a seed only narrows the contrasts),
SD(L) = σ_M and SD(S) = 2 σ_E.

Design: docs/superpowers/specs/2026-12-16-m4-training-runs-design.md, Section 7 (not committed);
E13's card states the same rules.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from statistical_analysis.bootstrap import seed_t_interval
from statistical_analysis.power import effect_verdict, pooled_sd, seeds_needed

CELLS: tuple[str, ...] = ("B_game", "B_m4", "I_game", "I_m4")
STAGE_ONE_CELLS: tuple[str, ...] = ("B_game", "I_game")
TESTS: tuple[str, ...] = ("learning", "separation")


def _by_cell(endpoints: pd.DataFrame, cells: Sequence[str]) -> pd.DataFrame:
    """Pivot (cell, seed, M, E) rows to one row per seed; check each seed has each cell once."""
    if set(endpoints["cell"]) - set(cells):
        raise ValueError(f"Unexpected cells: {sorted(set(endpoints['cell']) - set(cells))}.")
    counts = endpoints.groupby(["seed", "cell"]).size()
    if (counts > 1).any():
        raise ValueError(f"A cell appears twice at a seed: {counts[counts > 1].index.tolist()}.")
    table = endpoints.pivot(index="seed", columns="cell", values=["M", "E"])
    missing = table.isna().any(axis=1)
    if missing.any() or len(table.columns) != 2 * len(cells):
        raise ValueError("Every seed needs every cell once.")
    return table


def seed_contrasts(endpoints: pd.DataFrame) -> pd.DataFrame:
    """The two primary contrasts, one row per seed.

    Args:
        endpoints: Columns cell, seed, M, E; one row per run, with all four `CELLS` at each seed.

    Returns:
        Indexed by seed, with columns L (learning) and S (separation).

    Raises:
        ValueError: If a seed lacks a cell, has one twice, or a cell is unknown.
    """
    table = _by_cell(endpoints, CELLS)
    m, e = table["M"], table["E"]
    contrasts = pd.DataFrame(
        {
            "L": 0.5 * ((m["B_game"] - m["B_m4"]) + (m["I_game"] - m["I_m4"])),
            "S": (e["I_m4"] - e["B_m4"]) - (e["I_game"] - e["B_game"]),
        }
    )
    contrasts.index.name = "seed"
    return contrasts


def partway_check(
    stage1: pd.DataFrame,
    *,
    seeds_per_cell: int,
    smallest_learning: float,
    smallest_separation: float,
    level: float,
    power: float,
) -> dict[str, Any]:
    """Can the queue's seeds per cell settle each test? Read from the per-game cells only.

    Args:
        stage1: Columns cell, seed, M, E; the per-game cells (`STAGE_ONE_CELLS`), each at
            exactly `seeds_per_cell` seeds.
        seeds_per_cell: The seeds each cell gets in the queue.
        smallest_learning: The smallest learning effect worth having (moves).
        smallest_separation: The smallest separation effect worth having (bits per question).
        level: Coverage of the final intervals.
        power: The wanted chance of a decisive verdict.

    Returns:
        {"sd_M", "sd_E", "df", "n_learning", "n_separation", "tests", "continue"}: the pooled
        spreads, the seeds each test needs (None: more than the search limit), the tests the
        queue's seeds can settle, and whether any can (if not, the queue stops).

    Raises:
        ValueError: If other cells are present, or a cell does not have every seed once.
    """
    table = _by_cell(stage1, STAGE_ONE_CELLS)
    if len(table) != seeds_per_cell:
        raise ValueError(f"The check needs {seeds_per_cell} seeds per cell, not {len(table)}.")
    sd_m, freedom = pooled_sd([table["M"][cell].to_numpy() for cell in STAGE_ONE_CELLS])
    sd_e, _ = pooled_sd([table["E"][cell].to_numpy() for cell in STAGE_ONE_CELLS])
    needed = {
        "learning": seeds_needed(sd_m, smallest_learning, level=level, power=power),
        "separation": seeds_needed(2 * sd_e, smallest_separation, level=level, power=power),
    }
    tests = [
        name for name in TESTS if (seeds := needed[name]) is not None and seeds <= seeds_per_cell
    ]
    return {
        "sd_M": sd_m,
        "sd_E": sd_e,
        "df": freedom,
        "n_learning": needed["learning"],
        "n_separation": needed["separation"],
        "tests": tests,
        "continue": bool(tests),
    }


def primary_results(
    contrasts: pd.DataFrame,
    *,
    tests: Sequence[str],
    smallest_learning: float,
    smallest_separation: float,
    level: float,
) -> dict[str, dict[str, Any]]:
    """The t interval over seeds and the verdict, for each test the check kept.

    Args:
        contrasts: From `seed_contrasts`: columns L and S, one row per seed.
        tests: The tests to report ("learning", "separation"); others get no verdict.
        smallest_learning: The smallest learning effect worth having (moves).
        smallest_separation: The smallest separation effect worth having (bits per question).
        level: Coverage of the intervals.

    Returns:
        {test: {"mean", "low", "high", "seeds", "verdict"}}.
    """
    columns = {"learning": ("L", smallest_learning), "separation": ("S", smallest_separation)}
    results: dict[str, dict[str, Any]] = {}
    for name in tests:
        column, smallest = columns[name]
        values = contrasts[column].to_numpy(dtype=float)
        # One "game" per seed: the contrast is already a per-seed summary.
        interval = seed_t_interval(values[:, np.newaxis], level=level)
        results[name] = {
            **interval,
            "seeds": len(values),
            "verdict": effect_verdict(interval, smallest),
        }
    return results
