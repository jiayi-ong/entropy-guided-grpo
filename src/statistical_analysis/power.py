"""Variance components and a power simulation for the main runs' paired design (E9).

The main runs compare arms I and B on the same test games, with k training seeds paired across
the two arms. The paired difference D[s, g] = M_I[s, g] - M_B[s, g] (Eq. E9.1) is modeled as

    D[s, g] = effect + a_s + b_g + e_sg                                        (Eq. E9.4)

with a seed effect a_s (sd sigma_seed), a game effect b_g shared by every seed (sd sigma_game)
and a residual e_sg (sd sigma_resid). With one observation per cell, the residual also absorbs
any seed-by-game interaction. E9 estimates the three SDs on a short pilot and simulates how
often a planned design's interval for the mean difference excludes 0.
"""

import math

import numpy as np
from scipy import stats

from statistical_analysis.bootstrap import seed_t_interval, two_level_bootstrap

METHODS = ("seed_t", "two_level_bootstrap")


def variance_components(differences: np.ndarray) -> dict[str, float]:
    """Eq. E9.2-E9.3: variance components of a seeds-by-games matrix, by the method of moments.

    This is a two-way analysis of variance without replication. With k seeds, N games, seed
    (row) means r_s, game (column) means c_g and grand mean m:

        MS_seed  = N · Σ_s (r_s - m)² / (k - 1)
        MS_game  = k · Σ_g (c_g - m)² / (N - 1)
        MS_resid = Σ_s,g (D[s, g] - r_s - c_g + m)² / ((k - 1)(N - 1))

    Because E[MS_seed] = N · sigma_seed² + sigma_resid² (and likewise for games):

        sigma_seed²  = max(0, (MS_seed - MS_resid) / N)
        sigma_game²  = max(0, (MS_game - MS_resid) / k)
        sigma_resid² = MS_resid

    A negative estimate is set to 0: that factor's spread is too small for the noise to resolve.

    Args:
        differences: Shape (seeds, games), with at least two of each.

    Returns:
        {"mean", "sigma_seed", "sigma_game", "sigma_resid", "seeds", "games"}.

    Raises:
        ValueError: If differences is not a matrix with at least two seeds and two games.
    """
    if differences.ndim != 2 or min(differences.shape) < 2:
        raise ValueError("Variance components need at least two seeds and two games.")
    seeds, games = differences.shape
    grand = float(differences.mean())
    rows = differences.mean(axis=1, keepdims=True)
    columns = differences.mean(axis=0, keepdims=True)
    ms_seed = games * float(((rows - grand) ** 2).sum()) / (seeds - 1)
    ms_game = seeds * float(((columns - grand) ** 2).sum()) / (games - 1)
    residuals = differences - rows - columns + grand
    ms_resid = float((residuals**2).sum()) / ((seeds - 1) * (games - 1))
    return {
        "mean": grand,
        "sigma_seed": math.sqrt(max(0.0, (ms_seed - ms_resid) / games)),
        "sigma_game": math.sqrt(max(0.0, (ms_game - ms_resid) / seeds)),
        "sigma_resid": math.sqrt(ms_resid),
        "seeds": seeds,
        "games": games,
    }


def seed_mean_sd_interval(differences: np.ndarray, *, level: float = 0.95) -> dict[str, float]:
    """The SD of the per-seed mean differences, with a chi-square interval.

    The seed means vary with sd √(sigma_seed² + sigma_resid² / N): the spread a comparison over
    seeds has to beat. If the k seed means are normal, (k - 1) s² / sd² is chi-square with k - 1
    degrees of freedom, so the interval for the sd is

        [s · √((k - 1) / chi2((1 + level) / 2)),  s · √((k - 1) / chi2((1 - level) / 2))].

    It is very wide for few seeds: [0.52, 6.3] × s at k = 3 and [0.60, 2.9] × s at k = 5.

    Args:
        differences: Shape (seeds, games), with at least two seeds.
        level: Coverage of the interval.

    Returns:
        {"sd": sample sd of the seed means, "low": lower bound, "high": upper bound}.

    Raises:
        ValueError: If there are fewer than two seeds or no games.
    """
    if differences.ndim != 2 or differences.shape[0] < 2 or differences.shape[1] == 0:
        raise ValueError("The spread of seed means needs at least two seeds and one game.")
    seed_means = differences.mean(axis=1)
    freedom = len(seed_means) - 1
    sd = float(seed_means.std(ddof=1))
    return {
        "sd": sd,
        "low": sd * math.sqrt(freedom / float(stats.chi2.ppf((1 + level) / 2, freedom))),
        "high": sd * math.sqrt(freedom / float(stats.chi2.ppf((1 - level) / 2, freedom))),
    }


def simulate_power(
    *,
    effect: float,
    seeds: int,
    games: int,
    sigma_seed: float,
    sigma_game: float,
    sigma_resid: float,
    method: str,
    n_sims: int,
    n_resamples: int,
    seed: int,
    level: float = 0.95,
) -> float:
    """Eq. E9.4: the share of simulated studies whose interval for the mean difference excludes 0.

    Each simulated study draws a (seeds, games) matrix from Eq. E9.4 with normal effects and
    computes its interval with `method`: "seed_t" (seed_t_interval) or "two_level_bootstrap"
    (with each game its own cluster, a simplification of clustering by target). With effect = 0
    the share is the false-positive rate, which a calibrated method keeps near 1 - level.

    Args:
        effect: The true mean difference, in moves.
        seeds: Training seeds per arm.
        games: Test games, played by every seed.
        sigma_seed: SD of the seed effect a_s.
        sigma_game: SD of the game effect b_g.
        sigma_resid: SD of the residual e_sg.
        method: "seed_t" or "two_level_bootstrap".
        n_sims: Simulated studies.
        n_resamples: Bootstrap resamples per study (unused by "seed_t").
        seed: Seed for the simulation generator.
        level: Coverage of each interval.

    Returns:
        The share of studies whose interval lies wholly above or wholly below 0.

    Raises:
        ValueError: If the method is unknown.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; use one of {METHODS}.")
    rng = np.random.default_rng(seed)
    clusters = np.arange(games)
    excluded = 0
    for _ in range(n_sims):
        matrix = (
            effect
            + rng.normal(0.0, sigma_seed, size=(seeds, 1))
            + rng.normal(0.0, sigma_game, size=(1, games))
            + rng.normal(0.0, sigma_resid, size=(seeds, games))
        )
        if method == "seed_t":
            interval = seed_t_interval(matrix, level=level)
        else:
            interval = two_level_bootstrap(
                matrix,
                clusters,
                n_resamples=n_resamples,
                seed=int(rng.integers(2**31)),
                level=level,
            )
        excluded += interval["low"] > 0 or interval["high"] < 0
    return excluded / n_sims
