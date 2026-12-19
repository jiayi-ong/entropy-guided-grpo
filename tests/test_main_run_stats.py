"""Tests for E15's statistics: the curve area, the pooled contrast and the verdict rule."""

import math

import pytest

from statistical_analysis.main_run import (
    INCONCLUSIVE,
    NO,
    SUPPORTED,
    bar_verdict,
    curve_area,
    pooled_contrast,
)


def test_curve_area_is_the_trapezoid_area_over_the_curve_length() -> None:
    # E13's arm B at seed 0: greedy dev M at updates 0, 20, 40 and 60.
    points = [(0, 8.84), (20, 8.765), (40, 8.24), (60, 8.09)]
    assert curve_area(points) == pytest.approx((0.5 * 8.84 + 8.765 + 8.24 + 0.5 * 8.09) / 3)
    assert curve_area(points) == pytest.approx(8.49)


def test_curve_area_refuses_a_single_point_or_updates_out_of_order() -> None:
    with pytest.raises(ValueError):
        curve_area([(0, 8.84)])
    with pytest.raises(ValueError):
        curve_area([(0, 8.84), (40, 8.2), (20, 8.5)])


def test_pooled_contrast_reproduces_e13_per_game_runs() -> None:
    # E13's greedy dev M at update 60: arm B and arm I under per-game credit, three seeds each.
    result = pooled_contrast(
        {"B": [8.09, 8.53, 8.225], "I": [8.08, 8.085, 8.875]}, reference="B", treated="I"
    )
    assert result["mean"] == pytest.approx(-0.065)
    assert result["sd_pooled"] == pytest.approx(0.3606706715735744)
    assert result["df"] == 4
    assert result["se"] == pytest.approx(0.2944863701807303)
    assert result["low"] == pytest.approx(-0.8826252410357536)
    assert result["high"] == pytest.approx(0.7526252410357546)
    assert result["reference_mean"] == pytest.approx(8.281666666666666)
    assert (result["n_reference"], result["n_treated"]) == (3, 3)


def test_pooled_contrast_pools_the_spread_of_every_arm() -> None:
    # Arm U does not enter the difference, but its spread and degrees of freedom do:
    # sums of squares 2 + 6 + 2 over 1 + 2 + 1 degrees of freedom.
    values = {"B": [1.0, 3.0], "I": [2.0, 2.0, 5.0], "U": [4.0, 6.0]}
    result = pooled_contrast(values, reference="B", treated="I")
    assert result["mean"] == pytest.approx(-1.0)
    assert result["df"] == 4
    assert result["sd_pooled"] == pytest.approx(math.sqrt(2.5))
    assert result["se"] == pytest.approx(1.4433756729740643)
    assert result["low"] == pytest.approx(-5.007453322190412)
    assert result["high"] == pytest.approx(3.007453322190412)
    assert result["sd_by_arm"] == pytest.approx(
        {"B": math.sqrt(2), "I": math.sqrt(3), "U": math.sqrt(2)}
    )


def test_pooled_contrast_refuses_missing_arms_and_missing_values() -> None:
    with pytest.raises(ValueError, match="no runs"):
        pooled_contrast({"B": [1.0, 2.0], "I": []}, reference="B", treated="I")
    with pytest.raises(ValueError, match="no runs"):
        pooled_contrast({"B": [1.0, 2.0]}, reference="B", treated="I")
    with pytest.raises(ValueError, match="finite"):
        pooled_contrast({"B": [1.0, 2.0], "I": [1.0, math.nan]}, reference="B", treated="I")
    with pytest.raises(ValueError):
        pooled_contrast({"B": [1.0], "I": [2.0]}, reference="B", treated="I")  # no spread to pool


def _contrast(mean: float, low: float, high: float) -> dict[str, float]:
    return {"mean": mean, "low": low, "high": high}


def test_bar_verdict_supported_needs_an_interval_above_zero_and_a_mean_at_the_bar() -> None:
    assert bar_verdict(_contrast(1.0, 0.4, 1.6), bar=0.83) == SUPPORTED
    assert bar_verdict(_contrast(0.83, 0.1, 1.5), bar=0.83) == SUPPORTED  # the mean at the bar
    assert bar_verdict(_contrast(0.7, 0.1, 1.3), bar=0.83) == INCONCLUSIVE  # real, size unclear
    assert bar_verdict(_contrast(1.0, 0.0, 2.0), bar=0.83) == INCONCLUSIVE  # low not above 0


def test_bar_verdict_a_failed_extra_condition_blocks_supported() -> None:
    # H1's extra condition: arm I loses at most 2 points of wins.
    assert bar_verdict(_contrast(1.0, 0.4, 1.6), bar=0.83, extra_ok=False) == INCONCLUSIVE


def test_bar_verdict_no_means_the_whole_interval_is_below_the_bar() -> None:
    assert bar_verdict(_contrast(0.0, -0.6, 0.6), bar=0.83) == NO
    assert bar_verdict(_contrast(0.3, 0.1, 0.5), bar=0.83) == NO  # a real gain, but small
    assert bar_verdict(_contrast(0.2, -0.63, 0.83), bar=0.83) == INCONCLUSIVE  # high at the bar
    assert bar_verdict(_contrast(-1.0, -1.6, -0.4), bar=0.83) == NO  # arm I worse
