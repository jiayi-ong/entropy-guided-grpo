"""The settings E14 searches, and the distances that keep it from trying one twice."""

import itertools
import json
import math
from pathlib import Path

import pytest

from experiment_design.search_space import (
    Config,
    SearchSpace,
    distance,
    load_search_settings,
    with_overrides,
)

PROJECT = Path(__file__).resolve().parents[1]
SETTINGS = load_search_settings(PROJECT / "configs/experiments/search.json")
SPACE = SearchSpace.from_settings(SETTINGS)
DEFAULT = Config(**SETTINGS["default"])


def test_default_config_is_the_one_setting_that_learned() -> None:
    assert DEFAULT == Config(move_cost=0.05, learning_rate=2e-5, beta=0.04, temperature=1.0)


def test_scale_round_trip() -> None:
    back = SPACE.unscale(SPACE.scale(DEFAULT))
    for name in ("move_cost", "learning_rate", "beta", "temperature"):
        assert getattr(back, name) == pytest.approx(getattr(DEFAULT, name), rel=1e-9)


def test_range_ends() -> None:
    low = Config(move_cost=0.02, learning_rate=1e-5, beta=0.01, temperature=1.0)
    high = Config(move_cost=0.20, learning_rate=1e-4, beta=0.10, temperature=1.3)
    assert SPACE.scale(low) == pytest.approx([0, 0, 0, 0], abs=1e-12)
    assert SPACE.scale(high) == pytest.approx([1, 1, 1, 1])
    # E12 tried a move cost of 0.01, below the range: it stays a usable point outside it.
    below = SPACE.scale(Config(move_cost=0.01, learning_rate=2e-5, beta=0.04, temperature=1.0))
    assert below[0] == pytest.approx(-math.log10(2))


def test_distance_counts_every_setting() -> None:
    other = Config(move_cost=0.05, learning_rate=2e-5, beta=0.04, temperature=1.15)
    assert distance(SPACE, DEFAULT, other) == pytest.approx(0.5)
    assert distance(SPACE, DEFAULT, DEFAULT) == 0


def test_sobol_is_fixed_and_inside() -> None:
    first, again = SPACE.sobol(6, 14), SPACE.sobol(6, 14)
    assert first == again and len(first) == 6
    for config in first:
        point = SPACE.scale(config)
        assert (point >= 0).all() and (point <= 1).all()
    assert all(distance(SPACE, a, b) >= 0.10 for a, b in itertools.combinations(first, 2))


def test_prior_runs_match_e12() -> None:
    folder = PROJECT / "results/experiments/iteration-3-memory-and-curve"
    runs = SETTINGS["prior_runs"]
    assert len(runs) == 4
    for run in runs:
        summary = json.loads((folder / run["run"] / "summary.json").read_text(encoding="utf-8"))
        assert run["score"] == pytest.approx(summary["observed"]["dev_M_change_last"])
        assert run["config"]["move_cost"] == summary["setting"]["move_cost"]
        assert run["config"]["learning_rate"] == summary["setting"]["learning_rate"]


def test_overrides_change_only_what_they_name() -> None:
    base = {"a": {"x": 1, "y": [1, 2]}, "b": 3}
    merged = with_overrides(base, {"a": {"y": [9]}})
    assert merged == {"a": {"x": 1, "y": [9]}, "b": 3}
    assert base == {"a": {"x": 1, "y": [1, 2]}, "b": 3}
    with pytest.raises(KeyError):  # a misspelled smoke setting must not pass silently
        with_overrides(base, {"a": {"z": 1}})


def test_smoke_settings_name_real_settings() -> None:
    folder = PROJECT / "configs/experiments"
    smoke = load_search_settings(folder / "search_smoke.json")
    with_overrides(load_search_settings(folder / "shared.json"), smoke["shared"])
    assert with_overrides(SETTINGS, smoke["search"])["search"]["runs"] == 3
