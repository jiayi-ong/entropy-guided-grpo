"""Clustered paired bootstrap and the three prospective forecast models (E6)."""

import numpy as np
import pytest

from statistical_analysis.bootstrap import paired_bootstrap
from statistical_analysis.forecast import (
    ceiling_power_law_forecast,
    constant_forecast,
    log_linear_forecast,
    power_law_exponent,
)


def test_bootstrap_constant_differences_collapse() -> None:
    result = paired_bootstrap(np.full(30, 0.7), np.arange(30) % 5, n_resamples=500, seed=0)
    assert result == pytest.approx({"mean": 0.7, "low": 0.7, "high": 0.7})


def test_bootstrap_deterministic_per_seed() -> None:
    rng = np.random.default_rng(1)
    differences = rng.normal(size=40)
    clusters = np.arange(40) % 8
    first = paired_bootstrap(differences, clusters, n_resamples=300, seed=5)
    assert first == paired_bootstrap(differences, clusters, n_resamples=300, seed=5)
    assert first != paired_bootstrap(differences, clusters, n_resamples=300, seed=6)


def test_bootstrap_resamples_clusters_not_rows() -> None:
    # Cluster 0 has 99 rows of 0, cluster 1 has 1 row of 10. Drawing two clusters with
    # replacement gives {0,0}, {0,1} (twice as likely) or {1,1}, so the possible means are
    # 0, 10/100 and 10. A row-level bootstrap would almost never draw a mean of 10.
    differences = np.array([0.0] * 99 + [10.0])
    clusters = np.array([0] * 99 + [1])
    result = paired_bootstrap(differences, clusters, n_resamples=4000, seed=0, level=0.95)
    assert result["mean"] == pytest.approx(0.1)
    assert result["low"] == pytest.approx(0.0)
    assert result["high"] == pytest.approx(10.0)


def test_bootstrap_needs_matching_lengths() -> None:
    with pytest.raises(ValueError, match="cluster"):
        paired_bootstrap(np.zeros(3), np.zeros(2), n_resamples=10, seed=0)


def test_power_law_recovers_synthetic_curve() -> None:
    steps = np.array([4.0, 16.0, 64.0])
    values = 3 - 2 * (steps + 1) ** -0.5
    forecast = ceiling_power_law_forecast(steps, values, 128.0, ceiling=3.0)
    assert forecast == pytest.approx(3 - 2 * 129**-0.5, abs=1e-9)
    assert power_law_exponent(steps, values, ceiling=3.0) == pytest.approx(0.5, abs=1e-9)


def test_log_linear_recovers_line() -> None:
    steps = np.array([2.0, 8.0, 32.0])
    values = 0.3 + 0.2 * np.log(steps)
    assert log_linear_forecast(steps, values, 128.0) == pytest.approx(0.3 + 0.2 * np.log(128))


def test_constant_is_last_value() -> None:
    assert constant_forecast(np.array([1.0, 2.0, 3.0]), np.array([5.0, 4.0, 6.0]), 99.0) == 6.0


def test_power_law_rejects_values_at_ceiling() -> None:
    with pytest.raises(ValueError, match="ceiling"):
        ceiling_power_law_forecast(np.array([1.0, 2.0]), np.array([0.5, 1.0]), 4.0, ceiling=1.0)
