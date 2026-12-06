"""Clustered paired bootstrap for the difference between two arms or two conditions.

Rows are paired differences (for example M under arm I minus M under arm B on the same
game and seed). Rows in one cluster (for example one training seed, or one game played
by several seeds) are not independent, so the bootstrap resamples whole clusters with
replacement, not single rows; otherwise the interval would be too narrow.
"""

import numpy as np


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
