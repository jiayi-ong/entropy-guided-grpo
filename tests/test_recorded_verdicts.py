"""Recompute the project's verdicts on H1 and H2 from the committed results.

This is the check an auditor can run without a GPU: `uv run --locked pytest
tests/test_recorded_verdicts.py -v`. Each test starts from the saved per-game rows or learning
curves, applies the verdict rule that the run's notebook used, and compares the outcome with the
one the run recorded.
"""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from statistical_analysis.main_run import bar_verdict, curve_area, pooled_contrast
from statistical_analysis.paired_arms import h1_verdict

ITERATION = Path("results/experiments/iteration-3-memory-and-curve")
E14 = ITERATION / "E14-c43aa2b-f21c0a69-pilot"
E15 = ITERATION / "E15-f8c706a-d29714d5-main"
SUCCESS_MARGIN = 0.02  # both cards: arm I may lose at most 2 points of wins


def _recorded(result: str) -> dict[str, Any]:
    """One of E15's recorded results: "H1", "H2 first half" or "H2 second half"."""
    return json.loads((E15 / "final.json").read_text(encoding="utf-8"))["results"][result]


def _matches(computed: dict[str, Any], recorded: dict[str, Any], verdict: str) -> None:
    assert verdict == recorded["verdict"]
    for key in ("mean", "low", "high"):
        assert computed[key] == pytest.approx(recorded[key], abs=1e-9)


def test_h1_with_per_game_credit_e14() -> None:
    """E14, Eq. E14.2: ten pairs of runs, compared on the 500 test games."""
    pairs = pd.read_csv(E14 / "pairs.csv")
    games = pd.read_csv(E14 / "test_games_M.csv", index_col="game_id")
    assert len(games) == 500
    for arm in ("B", "I"):
        pairs[f"M_{arm}"] = [games[f"{arm}-p{pair:02d}"].mean() for pair in pairs["pair"]]

    computed = h1_verdict(pairs, relative_gain=0.10, success_margin=SUCCESS_MARGIN, level=0.95)

    recorded = json.loads((E14 / "summary.json").read_text(encoding="utf-8"))["h1"]
    assert computed["pairs"] == 10
    _matches(computed, recorded, computed["verdict"])
    assert computed["verdict"] == "no gain as large as 10%"


def test_h1_with_per_move_credit_e15() -> None:
    """E15, Eq. E15.2 and E15.3: arm I against arm B on the 500 test games."""
    games = pd.read_csv(E15 / "test_games.csv")
    runs = games[games["item"].str.match(r"[BIU]-")].groupby("item")[["M", "won"]].mean()
    by_arm = runs.groupby(runs.index.str[0])
    values = {arm: group["M"].tolist() for arm, group in by_arm}
    assert {arm: len(runs_of_arm) for arm, runs_of_arm in values.items()} == {
        "B": 4,
        "I": 4,
        "U": 2,
    }
    wins = by_arm["won"].mean()

    contrast = pooled_contrast(values, reference="B", treated="I")
    verdict = bar_verdict(
        contrast,
        bar=0.10 * contrast["reference_mean"],
        extra_ok=wins["I"] - wins["B"] >= -SUCCESS_MARGIN - 1e-12,
    )

    _matches(contrast, _recorded("H1"), verdict)
    assert verdict == "supported"


@pytest.mark.parametrize(("half", "reference"), [("first", "B"), ("second", "U")])
def test_h2_e15(half: str, reference: str) -> None:
    """E15, Eq. E15.1 to E15.3: arm I's learning-curve area against arm B's, then arm U's."""
    curves = {
        folder.name: pd.read_json(folder / "points.jsonl", lines=True).set_index("step")["dev_M"]
        for folder in sorted((E15 / "runs").iterdir())
    }
    start = float(curves.pop("start-s0").loc[0])  # every run starts from the same policy
    areas: dict[str, list[float]] = {"B": [], "I": [], "U": []}
    for name, curve in curves.items():
        assert curve.index.tolist() == [20, 40, 60]
        areas[name[0]].append(curve_area([(0, start), *curve.items()]))

    contrast = pooled_contrast(areas, reference=reference, treated="I")
    verdict = bar_verdict(contrast, bar=0.05 * contrast["reference_mean"])

    _matches(contrast, _recorded(f"H2 {half} half"), verdict)
    assert verdict == "no gain as large as the bar"
