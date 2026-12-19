"""E14's H1 verdict: arm I against arm B, one observation per pair of runs at the same seed."""

import pandas as pd
import pytest

from statistical_analysis.paired_arms import curve_area, h1_verdict

RULES = {"relative_gain": 0.10, "success_margin": 0.02, "level": 0.95}


def pairs(m_b: list[float], m_i: list[float], success_i: float = 0.95) -> pd.DataFrame:
    rows = range(1, len(m_b) + 1)
    return pd.DataFrame(
        {"pair": rows, "M_B": m_b, "M_I": m_i, "success_B": 0.95, "success_I": success_i}
    )


def test_each_verdict() -> None:
    clear = h1_verdict(pairs([8.0, 8.2, 8.1, 7.9], [6.9, 7.0, 7.1, 6.8]), **RULES)
    assert clear["verdict"] == "H1 supported"
    assert clear["pairs"] == 4 and clear["mean"] == pytest.approx(1.1)
    assert clear["threshold"] == pytest.approx(0.805)
    assert 0 < clear["low"] < clear["mean"] < clear["high"]
    none = h1_verdict(pairs([8.0, 8.2, 8.1, 7.9], [8.0, 8.1, 8.1, 8.0]), **RULES)
    assert none["verdict"] == "no gain as large as 10%"
    wide = h1_verdict(pairs([8.0, 8.2, 8.1], [6.0, 8.6, 7.2]), **RULES)
    assert wide["verdict"] == "inconclusive"
    few = h1_verdict(pairs([8.0], [6.0]), **RULES)
    assert few["verdict"] == "too few pairs" and few["low"] is None


def test_gain_with_too_many_losses_is_not_supported() -> None:
    result = h1_verdict(pairs([8.0, 8.2, 8.1, 7.9], [6.9, 7.0, 7.1, 6.8], success_i=0.92), **RULES)
    assert result["success_change"] == pytest.approx(-0.03)
    assert result["verdict"] == "inconclusive"


def test_unpaired_runs_are_left_out() -> None:
    table = pairs([8.0, 8.2, 8.1], [6.9, 7.0, 7.1])
    table.loc[2, "M_I"] = None
    assert h1_verdict(table, **RULES)["pairs"] == 2
    assert h1_verdict(table.iloc[:0], **RULES)["verdict"] == "too few pairs"


def test_the_rule_at_its_edges() -> None:
    """Eq. E14.2 at its boundaries: a mean exactly at the bar and a success drop of exactly 2
    points both still count as support, and two pairs are enough for a verdict."""
    # Every value is exact in binary, so the mean saving is exactly the bar: 0.1 · 10 = 1.0.
    at_bar = h1_verdict(pairs([10.0] * 4, [9.5, 8.5, 9.25, 8.75], success_i=0.93), **RULES)
    assert at_bar["mean"] == at_bar["threshold"] == 1.0
    assert at_bar["success_change"] == pytest.approx(-0.02)
    assert at_bar["low"] > 0 and at_bar["verdict"] == "H1 supported"
    just_below = h1_verdict(pairs([10.0] * 4, [9.5, 8.5, 9.25, 8.875]), **RULES)
    assert just_below["mean"] < 1.0 and just_below["verdict"] == "inconclusive"
    two = h1_verdict(pairs([8.0, 8.2], [8.0, 8.1]), **RULES)
    assert two["pairs"] == 2 and two["verdict"] != "too few pairs"


def test_the_bar_uses_complete_pairs_only() -> None:
    """A pair whose arm I run is missing must not move the bar through its arm B score."""
    table = pairs([8.0, 8.2, 20.0], [6.9, 7.0, 7.1])
    table.loc[2, "M_I"] = None
    assert h1_verdict(table, **RULES)["threshold"] == pytest.approx(0.81)


def test_curve_area_by_hand() -> None:
    assert curve_area([(0, 8.0), (20, 8.0), (40, 6.0), (60, 6.0)]) == pytest.approx(7.0)
