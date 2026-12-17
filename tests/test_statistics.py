"""Clustered bootstraps, seed-level intervals, power simulation (E8) and forecasts (E6)."""

import math

import numpy as np
import pytest

from statistical_analysis.bootstrap import paired_bootstrap, seed_t_interval, two_level_bootstrap
from statistical_analysis.forecast import (
    ceiling_power_law_forecast,
    constant_forecast,
    log_linear_forecast,
    power_law_exponent,
)
from statistical_analysis.power import (
    effect_verdict,
    pooled_sd,
    seed_mean_sd_interval,
    seeds_needed,
    simulate_power,
    variance_components,
)

# Seed means 1, 2 and 3 (two games each): mean 2, standard deviation 1, k - 1 = 2.
THREE_SEEDS = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
T_975_DF2 = 4.302652729911275  # t quantile, 0.975, 2 degrees of freedom
CHI2_DF2 = {0.025: 0.05063561596857975, 0.975: 7.377758908227871}  # chi-square quantiles, df 2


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


def test_variance_components_recover_known_values() -> None:
    rng = np.random.default_rng(0)
    seed_effects = rng.normal(0.0, 0.5, size=(400, 1))
    game_effects = rng.normal(0.0, 1.0, size=(1, 400))
    differences = 0.3 + seed_effects + game_effects + rng.normal(0.0, 2.0, size=(400, 400))
    components = variance_components(differences)
    assert components["sigma_seed"] == pytest.approx(0.5, rel=0.15)
    assert components["sigma_game"] == pytest.approx(1.0, rel=0.15)
    assert components["sigma_resid"] == pytest.approx(2.0, rel=0.02)
    assert components["mean"] == pytest.approx(differences.mean())
    assert (components["seeds"], components["games"]) == (400, 400)


def test_variance_components_are_zero_for_a_constant_matrix() -> None:
    components = variance_components(np.full((3, 5), 1.5))
    expected = {"mean": 1.5, "sigma_seed": 0.0, "sigma_game": 0.0, "sigma_resid": 0.0}
    assert components == pytest.approx({**expected, "seeds": 3, "games": 5})


@pytest.mark.parametrize("shape", [(1, 5), (3, 1), (6,)])
def test_variance_components_need_two_seeds_and_two_games(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="seeds"):
        variance_components(np.zeros(shape))


def test_seed_t_interval_matches_hand_calculation() -> None:
    half = T_975_DF2 * 1.0 / np.sqrt(3)
    assert seed_t_interval(THREE_SEEDS) == pytest.approx(
        {"mean": 2.0, "low": 2.0 - half, "high": 2.0 + half}
    )


def test_seed_t_interval_needs_two_seeds() -> None:
    with pytest.raises(ValueError, match="seeds"):
        seed_t_interval(np.ones((1, 4)))


def test_seed_mean_sd_interval_matches_chi_square() -> None:
    expected_low, expected_high = np.sqrt(2 / CHI2_DF2[0.975]), np.sqrt(2 / CHI2_DF2[0.025])
    assert seed_mean_sd_interval(THREE_SEEDS) == pytest.approx(
        {"sd": 1.0, "low": expected_low, "high": expected_high}
    )


def test_two_level_bootstrap_constant_matrix_collapses() -> None:
    result = two_level_bootstrap(np.full((3, 8), -0.4), np.arange(8) % 4, n_resamples=300, seed=0)
    assert result == pytest.approx({"mean": -0.4, "low": -0.4, "high": -0.4})


def test_two_level_bootstrap_seed_only_variation_stays_within_seed_means() -> None:
    differences = np.repeat(np.array([[0.0], [1.0], [5.0]]), 6, axis=1)
    result = two_level_bootstrap(differences, np.arange(6), n_resamples=2000, seed=0)
    assert result["mean"] == pytest.approx(2.0)
    assert 0.0 <= result["low"] < result["high"] <= 5.0


def test_two_level_bootstrap_resamples_game_clusters_not_games() -> None:
    # As in the one-level test: cluster 0 is 99 games of 0, cluster 1 is one game of 10. Drawing
    # two clusters gives means 0, 0.1 or 10; drawing single games would almost never give 10.
    row = np.array([0.0] * 99 + [10.0])
    clusters = np.array([0] * 99 + [1])
    result = two_level_bootstrap(np.vstack([row, row]), clusters, n_resamples=4000, seed=0)
    assert result == pytest.approx({"mean": 0.1, "low": 0.0, "high": 10.0})


def test_two_level_bootstrap_checks_shapes() -> None:
    with pytest.raises(ValueError, match="cluster"):
        two_level_bootstrap(np.zeros((2, 3)), np.arange(4), n_resamples=10, seed=0)
    with pytest.raises(ValueError, match="cluster"):
        two_level_bootstrap(np.zeros(3), np.arange(3), n_resamples=10, seed=0)


def power(effect: float, seeds: int, method: str, **options: float) -> float:
    """simulate_power with test defaults: no game effect, unit seed and residual SDs."""
    settings = {"games": 40, "sigma_seed": 1.0, "sigma_game": 0.0, "sigma_resid": 1.0,
                "n_sims": 400, "n_resamples": 400, "seed": 0} | options  # fmt: skip
    return simulate_power(
        effect=effect,
        seeds=seeds,
        method=method,
        games=int(settings["games"]),
        sigma_seed=settings["sigma_seed"],
        sigma_game=settings["sigma_game"],
        sigma_resid=settings["sigma_resid"],
        n_sims=int(settings["n_sims"]),
        n_resamples=int(settings["n_resamples"]),
        seed=int(settings["seed"]),
    )


def test_power_is_one_for_a_huge_effect() -> None:
    assert power(10.0, 3, "seed_t", sigma_seed=0.1, sigma_resid=0.5, n_sims=200) == 1.0


def test_seed_t_false_positive_rate_is_nominal() -> None:
    # No game effect, so the t interval's model is exact; the binomial sd at 4000 runs is 0.0034.
    assert power(0.0, 3, "seed_t", n_sims=4000, seed=1) == pytest.approx(0.05, abs=0.015)


def test_bootstrap_with_three_seeds_is_too_liberal() -> None:
    # Three seeds give only 10 distinct seed resamples, and each extreme seed is drawn three
    # times with probability 1/27 > 2.5 %, so the 95 % interval is about [min, max] of the seed
    # means. Under no effect, 0 lies outside that range with probability 2/8 = 0.25.
    assert power(0.0, 3, "two_level_bootstrap", seed=3) > 0.10


def test_power_does_not_fall_with_more_seeds() -> None:
    options = {"games": 100, "sigma_seed": 0.5, "n_sims": 2000, "seed": 2}
    powers = [power(0.5, k, "seed_t", **options) for k in (2, 3, 5, 8)]
    assert powers == sorted(powers)


@pytest.mark.parametrize("method", ["seed_t", "two_level_bootstrap"])
def test_zero_variance_power_is_one_with_an_effect_and_zero_without(method: str) -> None:
    options = {"games": 8, "sigma_seed": 0.0, "sigma_resid": 0.0, "n_sims": 20, "n_resamples": 50}
    assert power(0.5, 2, method, **options) == 1.0
    assert power(0.0, 2, method, **options) == 0.0


def test_simulate_power_rejects_an_unknown_method() -> None:
    with pytest.raises(ValueError, match="method"):
        power(0.0, 2, "z", n_sims=1)


# --- Replicated runs (E13): the pooled seed spread, the seeds-needed rule and the verdicts ---


def test_pooled_sd_pools_variances_by_degrees_of_freedom() -> None:
    # Variances 1 and 4, two degrees of freedom each: pooled variance 2.5.
    sd, freedom = pooled_sd([np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 6.0])])
    assert freedom == 4 and sd == pytest.approx(math.sqrt(2.5))


def test_pooled_sd_needs_a_degree_of_freedom() -> None:
    with pytest.raises(ValueError):
        pooled_sd([np.array([1.0]), np.array([2.0])])


@pytest.mark.parametrize(
    ("sd", "effect", "seeds"),
    [
        (0.15, 0.5, 3),
        (0.16, 0.5, 3),
        (0.17, 0.5, 4),
        (0.25, 0.5, 5),
        (0.35, 0.5, 6),
        (0.4, 0.5, 8),
        (0.02, 0.05, 4),
        (0.04, 0.05, 8),
        (0.0, 0.5, 2),
    ],
)
def test_seeds_needed_matches_the_t_rule(sd: float, effect: float, seeds: int) -> None:
    assert seeds_needed(sd, effect) == seeds


def test_seeds_needed_gives_none_past_the_limit() -> None:
    assert seeds_needed(10.0, 0.05, search_limit=50) is None


@pytest.mark.parametrize(
    ("low", "high", "verdict"),
    [
        (0.1, 0.9, "works"),
        (0.1, 0.5, "works"),
        (0.1, 0.4, "real but too small"),
        (-0.2, 0.4, "does not work"),
        (0.0, 0.4, "does not work"),
        (-0.2, 0.9, "inconclusive"),
    ],
)
def test_effect_verdict_table(low: float, high: float, verdict: str) -> None:
    assert effect_verdict({"mean": (low + high) / 2, "low": low, "high": high}, 0.5) == verdict
