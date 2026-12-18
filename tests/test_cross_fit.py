"""Leave-one-draw-out cross-fitting of a pick among many settings (Eq. E10.16)."""

import math
from collections.abc import Sequence

import numpy as np
import pytest

from statistical_analysis.cross_fit import leave_one_draw_out, pick_best

# Scores of two settings on three draws; a setting's score on several draws is their mean.
TOY = {
    ("a", "d1"): 1.0,
    ("a", "d2"): 2.0,
    ("a", "d3"): 2.0,
    ("b", "d1"): 3.0,
    ("b", "d2"): 0.0,
    ("b", "d3"): 1.0,
}


def toy_score(setting: str, draws: Sequence[str]) -> float:
    return float(np.mean([TOY[setting, draw] for draw in draws]))


def always(setting: str, draws: Sequence[str]) -> bool:
    return True


def test_pick_best_takes_the_highest_eligible_score() -> None:
    assert pick_best(["a", "b"], ["d1"], toy_score, always) == "b"
    assert pick_best(["a", "b"], ["d2", "d3"], toy_score, always) == "a"
    assert pick_best(["a", "b"], ["d1"], toy_score, lambda s, d: s != "b") == "a"
    assert pick_best(["a", "b"], ["d1"], toy_score, lambda s, d: False) is None


def test_pick_best_breaks_ties_by_order_and_never_picks_nan() -> None:
    def tied(setting: str, draws: Sequence[str]) -> float:
        return {"a": 1.0, "b": 1.0, "c": math.nan}[setting]

    assert pick_best(["a", "b"], ["d1"], tied, always) == "a"
    assert pick_best(["b", "a"], ["d1"], tied, always) == "b"
    assert pick_best(["c"], ["d1"], tied, always) is None


def test_each_pick_is_read_on_the_draw_it_never_saw() -> None:
    rows = leave_one_draw_out(["a", "b"], ["d1", "d2", "d3"], toy_score, always)
    # Held out d1: on d2 and d3, a scores 2 and b 0.5, so a; a scores 1 on d1.
    # Held out d2: on d1 and d3, a 1.5 and b 2, so b; b scores 0 on d2.
    # Held out d3: on d1 and d2, a 1.5 and b 1.5, a tie, so a (listed first); a scores 2 on d3.
    assert [row["held_out"] for row in rows] == ["d1", "d2", "d3"]
    assert [row["pick"] for row in rows] == ["a", "b", "a"]
    assert [row["held_in_score"] for row in rows] == [2.0, 2.0, 1.5]
    assert [row["held_out_score"] for row in rows] == [1.0, 0.0, 2.0]
    assert all(row["held_out_eligible"] for row in rows)


def test_no_eligible_setting_gives_an_empty_fold() -> None:
    rows = leave_one_draw_out(["a"], ["d1", "d2"], toy_score, lambda s, d: d == ["d1"])
    # Held out d1: a is not eligible on d2, so nothing is picked.
    assert rows[0]["pick"] is None and math.isnan(rows[0]["held_out_score"])
    assert rows[0]["held_out_eligible"] is False
    # Held out d2: a is eligible on d1, but not on the held-out d2.
    assert rows[1]["pick"] == "a" and rows[1]["held_out_eligible"] is False


def test_cross_fitting_removes_the_winners_curse() -> None:
    """Pure-noise settings: the best looks good where it was picked, and is average elsewhere."""
    rng = np.random.default_rng(0)
    settings, draws = list(range(200)), ["d1", "d2"]
    noise = {(s, d): float(rng.normal()) for s in settings for d in draws}

    def score(setting: int, chosen: Sequence[str]) -> float:
        return float(np.mean([noise[setting, d] for d in chosen]))

    rows = leave_one_draw_out(settings, draws, score, lambda s, d: True)
    # The best of 200 standard normals is about 2.7; the same setting on a new draw is about 0.
    assert all(row["held_in_score"] > 2.0 for row in rows)
    assert abs(np.mean([row["held_out_score"] for row in rows])) < 1.0


def test_needs_two_distinct_draws() -> None:
    with pytest.raises(ValueError):
        leave_one_draw_out(["a"], ["d1"], toy_score, always)
    with pytest.raises(ValueError):
        leave_one_draw_out(["a"], ["d1", "d1"], toy_score, always)
