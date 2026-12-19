"""Signal and noise in GRPO group gradients, from their dot products.

E4's gradient check introduced these estimates (notebooks/experiments/E4, Eq. E4.6 to E4.8);
E10 and E11 reuse them. Everything here works on a Gram matrix K with K[k, l] = g_k . g_l,
where g_k is one group's gradient, so no gradient vector is needed.

Eq. E4.7. The groups are independent draws with mean mu and covariance Sigma. Then
    S = mean over pairs k != l of K[k, l]   estimates |mu|^2 without bias, and
    D = mean over k of K[k, k]             estimates |mu|^2 + tr(Sigma).
Eq. E4.8. Two independent updates of B groups agree by
    rho_B = |mu|^2 / (|mu|^2 + tr(Sigma) / B) = 1 / (1 + B_noise / B),
with the gradient noise scale B_noise = tr(Sigma) / |mu|^2 (McCandlish et al., 2018).

Units. E4 played one group per game, so only k == l had to be left out of S. When several
groups come from the same game (E11 splits a game's 8 samples into two groups of 4), those
groups share the game's own direction, and a pair of them is not an independent draw. Pairs
from the same unit (game) are then left out of S, and the jackknife deletes a whole unit at a
time. With `units=None` every group is its own unit, which is exactly E4's estimate.

Eq. E11.1. Under dr_grpo at the start (probability ratio 1, KL gradient 0), a group's
gradient is linear in its advantages: g_k = -(1 / (G L)) sum_{i in k} A_i h_i, where h_i is
game i's summed score gradient. So the Gram matrix of any groups, under any advantages, follows
from the games' Gram matrix H[i, j] = h_i . h_j (`group_gram`). The constant factor cancels
in rho_B, in B_noise and in every cosine, so it is left out.

Eq. E10.13. Several independent draws of groups of the same games, each with its own Gram
matrix, pool into one rho_B (`pooled_agreement`).
"""

import math
from collections.abc import Callable, Sequence

import numpy as np


def _labels(size: int, units: Sequence[object] | np.ndarray | None) -> np.ndarray:
    """One unit label per row of the Gram matrix; by default each row is its own unit."""
    if units is None:
        return np.arange(size)
    labels = np.asarray(units)
    assert labels.shape == (size,), "Give one unit label per row of the Gram matrix."
    return labels


def mean_product(
    gram: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    *,
    units: Sequence[object] | np.ndarray | None = None,
) -> float:
    """Mean of g_k . g_l over k in a and l in b, leaving out pairs from the same unit.

    It estimates mu_a . mu_b without bias (Eq. E4.7). With a == b it is the signal S.

    Args:
        gram: The square Gram matrix, K[k, l] = g_k . g_l. For two arms, pass their cross
            Gram matrix (rows from one arm, columns from the other).
        a: Row indices.
        b: Column indices.
        units: One label per row (for example the game). None: every row is its own unit,
            so only k == l is left out (E4's estimate).

    Returns:
        The mean, or NaN if no pair remains.
    """
    labels = _labels(len(gram), units)
    a, b = np.asarray(a), np.asarray(b)
    keep = labels[a][:, None] != labels[b][None, :]
    pairs = gram[np.ix_(a, b)][keep]
    return float(pairs.mean()) if pairs.size else math.nan


def agreement(
    gram: np.ndarray,
    index: np.ndarray,
    per_update: int,
    *,
    units: Sequence[object] | np.ndarray | None = None,
) -> float:
    """rho_B of Eq. E4.8: how far two independent updates of `per_update` groups agree.

    The groups in `index` stand for how an update draws its groups. An update is assumed to
    take its groups from different units (games), as training does.
    """
    signal = mean_product(gram, index, index, units=units)
    noise = float(np.diag(gram)[np.asarray(index)].mean()) - signal
    denominator = signal + noise / per_update
    # All-zero gradients (equal returns everywhere, as in smoke runs) leave no direction.
    return signal / denominator if denominator != 0 else math.nan


def pooled_agreement(
    grams: Sequence[np.ndarray],
    indices: Sequence[np.ndarray],
    per_update: int,
    *,
    units: Sequence[Sequence[object] | np.ndarray | None],
) -> float:
    """rho_B of Eq. E4.8 from several independent draws of groups (Eq. E10.13).

    E11 played the same games twice, with independent samples, and saved one Gram matrix per
    draw. The dot products between groups of different draws were never computed. Each draw
    still estimates the same two quantities without bias: |mu|^2, as its mean product over
    pairs of groups from different units, and |mu|^2 + tr(Sigma), as its mean squared norm.
    The pooled estimate sums the products and the squared norms over the draws, and divides
    by the total number of pairs and of groups. That is the estimate one larger draw would
    give if its pairs across draws were left out.

    Args:
        grams: One Gram matrix per draw, over that draw's groups only.
        indices: For each draw, the groups to use (rows of its Gram matrix).
        per_update: B, the number of groups in one update.
        units: For each draw, one unit label per row of its Gram matrix (for example the
            game), or None to make every row its own unit, as in `mean_product`.

    Returns:
        The pooled rho_B, or NaN if no pair remains or the gradients are all zero.
    """
    pair_sum, pair_count, square_sum, group_count = 0.0, 0, 0.0, 0
    for gram, index, draw_units in zip(grams, indices, units, strict=True):
        labels = _labels(len(gram), draw_units)
        index = np.asarray(index)
        keep = labels[index][:, None] != labels[index][None, :]
        pair_sum += float(gram[np.ix_(index, index)][keep].sum())
        pair_count += int(keep.sum())
        square_sum += float(np.diag(gram)[index].sum())
        group_count += len(index)
    if pair_count == 0:
        return math.nan
    signal = pair_sum / pair_count
    noise = square_sum / group_count - signal
    denominator = signal + noise / per_update
    return signal / denominator if denominator != 0 else math.nan


def noise_scale(
    gram: np.ndarray,
    index: np.ndarray,
    *,
    units: Sequence[object] | np.ndarray | None = None,
) -> float:
    """B_noise = tr(Sigma) / |mu|^2 (Eq. E4.8), or NaN if no positive signal is detected."""
    signal = mean_product(gram, index, index, units=units)
    if not signal > 0:  # also catches NaN
        return math.nan
    return (float(np.diag(gram)[np.asarray(index)].mean()) - signal) / signal


def mean_cosine(
    cross: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    index: np.ndarray,
    *,
    units: Sequence[object] | np.ndarray | None = None,
) -> float:
    """Cosine between two arms' mean gradients, mu_a . mu_b / (|mu_a| |mu_b|).

    Each of the three products is the unbiased pair estimate of `mean_product`, so the
    sampling noise each group adds to its own gradient does not inflate the result.

    Args:
        cross: Cross Gram matrix, cross[k, l] = g_k(arm a) . g_l(arm b).
        left: Gram matrix of arm a.
        right: Gram matrix of arm b.
        index: The groups to use (the same groups under both arms).
        units: As in `mean_product`.

    Returns:
        The cosine, or NaN if either arm has no positive signal.
    """
    s_a = mean_product(left, index, index, units=units)
    s_b = mean_product(right, index, index, units=units)
    if not (s_a > 0 and s_b > 0):
        return math.nan
    return mean_product(cross, index, index, units=units) / math.sqrt(s_a * s_b)


def jackknife_se(
    statistic: Callable[[np.ndarray], float],
    index: np.ndarray,
    *,
    units: Sequence[object] | np.ndarray | None = None,
) -> float:
    """Delete-one-unit jackknife standard error of `statistic` over the groups in `index`.

    Args:
        statistic: Maps an array of group indices to a number.
        index: The group indices.
        units: One label per group of the whole Gram matrix (indexed like it). None: every
            group is its own unit, so one group is deleted at a time (E4's interval).
    """
    index = np.asarray(index)
    labels = index if units is None else np.asarray(units)[index]
    values = np.array([statistic(index[labels != unit]) for unit in np.unique(labels)])
    n = len(values)
    return float(np.sqrt((n - 1) / n * ((values - values.mean()) ** 2).sum()))


def group_gram(
    games_gram: np.ndarray,
    groups: Sequence[np.ndarray],
    advantages: Sequence[np.ndarray],
    right_advantages: Sequence[np.ndarray] | None = None,
) -> np.ndarray:
    """Gram matrix of group gradients from the games' Gram matrix (Eq. E11.1).

    With W[k, i] = A_i for the games i of group k (0 elsewhere), the group gradients are
    W h, so their Gram matrix is W H W^T. Passing `right_advantages` gives the cross Gram
    matrix W_a H W_b^T of two arms on the same groups.

    Args:
        games_gram: H[i, j] = h_i . h_j over all games (samples).
        groups: For each group, the indices of its games in H. A game may appear in more
            than one group (for example in two down-sampled subsets).
        advantages: For each group, its games' advantages, in the same order.
        right_advantages: Optional second arm's advantages, for a cross Gram matrix.
    """

    def weights(values: Sequence[np.ndarray]) -> np.ndarray:
        w = np.zeros((len(groups), len(games_gram)))
        for k, (rows, a) in enumerate(zip(groups, values, strict=True)):
            assert len(rows) == len(a), "One advantage per game of the group."
            w[k, np.asarray(rows)] = a
        return w

    left = weights(advantages)
    right = left if right_advantages is None else weights(right_advantages)
    return left @ games_gram @ right.T
