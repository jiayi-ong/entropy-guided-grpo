"""Intervals for the mean paired difference between two arms or two conditions.

Rows are paired differences (for example M under arm I minus M under arm B on the same
game and seed). Rows in one cluster (for example one training seed, or one game played
by several seeds) are not independent, so the bootstraps resample whole clusters with
replacement, not single rows; otherwise the interval would be too narrow.

- paired_bootstrap: one level of clusters (E3, E5, E8).
- two_level_bootstrap: training seeds crossed with game clusters (spec §5.1, E9).
- seed_t_interval: a t interval on the per-seed means (E9), for few seeds.
"""

import math

import numpy as np
from scipy import stats


def paired_bootstrap(
    differences: np.ndarray,
    clusters: np.ndarray,
    *,
    n_resamples: int,
    seed: int,
    level: float = 0.95,
) -> dict[str, float]:
    """Percentile interval for the mean paired difference, resampling clusters.

    Each resample draws as many clusters as there are, with replacement, and takes the
    mean over all rows of the drawn clusters (so large clusters weigh more, as they do in
    the observed mean).

    Args:
        differences: One paired difference per row.
        clusters: The cluster label of each row.
        n_resamples: Number of bootstrap resamples.
        seed: Seed for the resampling generator.
        level: Coverage of the interval.

    Returns:
        {"mean": observed mean, "low": lower bound, "high": upper bound}.

    Raises:
        ValueError: If the arrays differ in length or are empty.
    """
    if len(differences) != len(clusters) or len(differences) == 0:
        raise ValueError("Each difference needs one cluster label, and there must be rows.")
    labels, index = np.unique(clusters, return_inverse=True)
    sums = np.bincount(index, weights=differences, minlength=len(labels))
    counts = np.bincount(index, minlength=len(labels)).astype(float)
    draws = np.random.default_rng(seed).integers(0, len(labels), size=(n_resamples, len(labels)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    tail = (1 - level) / 2
    return {
        "mean": float(differences.mean()),
        "low": float(np.quantile(means, tail)),
        "high": float(np.quantile(means, 1 - tail)),
    }


def two_level_bootstrap(
    differences: np.ndarray,
    clusters: np.ndarray,
    *,
    n_resamples: int,
    seed: int,
    level: float = 0.95,
) -> dict[str, float]:
    """Percentile interval for the mean of a seeds-by-games matrix, resampling both factors.

    differences[s, g] is the paired difference for training seed s on game g; every seed played
    the same games. Seeds and game clusters are crossed factors (spec §5.1: "a bootstrap
    resamples seeds and then target animals"), so each resample draws k seeds with replacement
    and, independently, as many game clusters as there are, then averages every drawn
    seed-by-game cell. A seed or cluster drawn twice counts twice.

    With few seeds the interval is too narrow. With three seeds there are only 10 distinct seed
    resamples, so it covers little more than [min, max] of the seed means; E9 measures how often
    it then excludes 0 when there is no effect. seed_t_interval is the alternative.

    Args:
        differences: Shape (seeds, games).
        clusters: The cluster label of each game (for example its target animal).
        n_resamples: Number of bootstrap resamples.
        seed: Seed for the resampling generator.
        level: Coverage of the interval.

    Returns:
        {"mean": observed mean, "low": lower bound, "high": upper bound}.

    Raises:
        ValueError: If differences is not a non-empty matrix with one cluster label per game.
    """
    if differences.ndim != 2 or differences.size == 0 or len(clusters) != differences.shape[1]:
        raise ValueError("Pass a (seeds, games) matrix and one cluster label per game.")
    seeds = differences.shape[0]
    labels, index = np.unique(clusters, return_inverse=True)
    # Each seed's total within each cluster, and the number of games in each cluster.
    sums = np.stack([np.bincount(index, weights=row, minlength=len(labels)) for row in differences])
    counts = np.bincount(index, minlength=len(labels)).astype(float)
    rng = np.random.default_rng(seed)
    # How many times each seed, and each cluster, is drawn in each resample.
    seed_draws = rng.multinomial(seeds, np.full(seeds, 1 / seeds), size=n_resamples)
    cluster_draws = rng.multinomial(
        len(labels), np.full(len(labels), 1 / len(labels)), size=n_resamples
    )
    totals = ((seed_draws @ sums) * cluster_draws).sum(axis=1)
    means = totals / (seeds * (cluster_draws @ counts))
    tail = (1 - level) / 2
    return {
        "mean": float(differences.mean()),
        "low": float(np.quantile(means, tail)),
        "high": float(np.quantile(means, 1 - tail)),
    }


def seed_t_interval(differences: np.ndarray, *, level: float = 0.95) -> dict[str, float]:
    """A t interval for the mean difference, with one observation per training seed.

    Each seed's mean over the games is one observation, so the interval is
    mean ± t((1 + level) / 2, k - 1) · sd(seed means) / √k, with k - 1 degrees of freedom.
    It treats the evaluated games as fixed, so their sampling error is not in the interval (E9
    measures how small it is next to the spread between seeds), and it assumes the seed means
    are roughly normal. With three seeds t is 4.30 instead of the normal 1.96: that width is
    the honest price of few seeds.

    Args:
        differences: Shape (seeds, games), with at least two seeds.
        level: Coverage of the interval.

    Returns:
        {"mean": observed mean, "low": lower bound, "high": upper bound}.

    Raises:
        ValueError: If there are fewer than two seeds or no games.
    """
    if differences.ndim != 2 or differences.shape[0] < 2 or differences.shape[1] == 0:
        raise ValueError("A t interval over seeds needs at least two seeds and one game.")
    seed_means = differences.mean(axis=1)
    seeds = len(seed_means)
    centre = float(seed_means.mean())
    quantile = float(stats.t.ppf((1 + level) / 2, seeds - 1))
    half = quantile * float(seed_means.std(ddof=1)) / math.sqrt(seeds)
    return {"mean": centre, "low": centre - half, "high": centre + half}
