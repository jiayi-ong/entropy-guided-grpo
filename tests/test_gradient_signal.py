"""Gradient signal and noise from a Gram matrix (Eq. E4.7, E4.8, E11.1)."""

import json
import math
from pathlib import Path

import numpy as np

from statistical_analysis.gradient_signal import (
    agreement,
    group_gram,
    jackknife_se,
    mean_cosine,
    mean_product,
    noise_scale,
    pooled_agreement,
)

E4_RUN = (
    Path(__file__).resolve().parents[1]
    / "results/experiments/iteration-3-memory-and-curve/E4-20261214T025334Z-82bfe64-pilot"
)


def test_reproduces_e4_iteration_3_record() -> None:
    """The committed Gram matrix gives the numbers E4's decision record reports."""
    gram = np.array(json.loads((E4_RUN / "gradient_gram.json").read_text())["gram"])
    rows = [
        json.loads(line) for line in (E4_RUN / "gradient_groups.jsonl").read_text().splitlines()
    ]
    keep = np.arange(len(gram))
    mixed = np.array([i for i, row in enumerate(rows) if row["outcome"] == "mixed"])
    assert len(keep) == 64 and len(mixed) == 12
    assert abs(agreement(gram, keep, 8) - 0.130127) < 1e-6
    assert abs(noise_scale(gram, keep) - 53.5) < 0.05
    assert abs(agreement(gram, mixed, 1) - 0.112) < 5e-4
    se = jackknife_se(lambda index: agreement(gram, index, 8), keep)
    # The record's 95% interval is -0.06 to 0.32, that is 0.130 -/+ 1.96 SE.
    assert abs(1.96 * se - 0.19) < 0.01


def test_zero_gradients_give_nan_not_an_error() -> None:
    gram = np.zeros((4, 4))
    index = np.arange(4)
    assert math.isnan(agreement(gram, index, 8))
    assert math.isnan(noise_scale(gram, index))
    assert math.isnan(jackknife_se(lambda i: agreement(gram, i, 8), index))


def test_mean_product_leaves_out_same_unit_pairs() -> None:
    gram = np.arange(16, dtype=float).reshape(4, 4)
    gram = gram + gram.T
    everything = np.arange(4)
    by_index = mean_product(gram, everything, everything)
    off_diagonal = gram[~np.eye(4, dtype=bool)].mean()
    assert by_index == off_diagonal
    by_unit = mean_product(gram, everything, everything, units=[0, 0, 1, 1])
    across = [gram[i, j] for i in (0, 1) for j in (2, 3)] + [
        gram[j, i] for i in (0, 1) for j in (2, 3)
    ]
    assert math.isclose(by_unit, float(np.mean(across)))


def test_agreement_matches_the_model_on_synthetic_gradients() -> None:
    """Groups drawn as mu + noise: the estimates recover |mu|^2, tr(Sigma) and rho_B."""
    rng = np.random.default_rng(0)
    dim, groups = 200, 4000
    mu = np.zeros(dim)
    mu[0] = 1.0  # |mu|^2 = 1
    vectors = mu + rng.normal(scale=0.5, size=(groups, dim))  # tr(Sigma) = 200 * 0.25 = 50
    gram = vectors @ vectors.T
    index = np.arange(groups)
    assert abs(noise_scale(gram, index) - 50.0) < 5.0
    true_rho = 1.0 / (1.0 + 50.0 / 8)
    assert abs(agreement(gram, index, 8) - true_rho) < 0.02


def test_units_remove_the_bias_of_groups_that_share_a_game() -> None:
    """Two groups of one game share its direction; pairing them would overstate the signal."""
    rng = np.random.default_rng(1)
    dim, games = 100, 300
    game_part = rng.normal(scale=1.0, size=(games, dim))  # each game's own direction, mean 0
    vectors = np.repeat(game_part, 2, axis=0) + rng.normal(scale=0.3, size=(2 * games, dim))
    gram = vectors @ vectors.T
    index = np.arange(2 * games)
    units = np.repeat(np.arange(games), 2)
    biased = mean_product(gram, index, index)
    unbiased = mean_product(gram, index, index, units=units)
    # Same-game pairs are 1 in 2 * games - 1 of all pairs, and each adds |game part|^2 (about
    # dim = 100), so pairing them adds about 100 / 599 = 0.17. The true |mu|^2 is 0, and the
    # estimates' standard error is about 0.03.
    assert biased - unbiased > 0.1
    assert abs(unbiased) < 0.08


def test_jackknife_by_units_deletes_whole_units() -> None:
    rng = np.random.default_rng(2)
    vectors = rng.normal(size=(12, 5)) + 1.0
    gram = vectors @ vectors.T
    index = np.arange(12)
    plain = jackknife_se(lambda i: agreement(gram, i, 4), index)
    own_units = jackknife_se(lambda i: agreement(gram, i, 4), index, units=np.arange(12))
    assert math.isclose(plain, own_units)
    paired = jackknife_se(
        lambda i: agreement(gram, i, 4, units=np.repeat(np.arange(6), 2)),
        index,
        units=np.repeat(np.arange(6), 2),
    )
    assert np.isfinite(paired)


def test_group_gram_equals_explicit_group_gradients() -> None:
    rng = np.random.default_rng(3)
    h = rng.normal(size=(8, 6))  # 8 games' score gradients
    groups = [np.array([0, 1, 2, 3]), np.array([4, 5, 6, 7]), np.array([0, 3, 4, 7])]
    left = [rng.normal(size=4) for _ in groups]
    right = [rng.normal(size=4) for _ in groups]
    g_left = np.stack([a @ h[rows] for rows, a in zip(groups, left, strict=True)])
    g_right = np.stack([a @ h[rows] for rows, a in zip(groups, right, strict=True)])
    assert np.allclose(group_gram(h @ h.T, groups, left), g_left @ g_left.T)
    assert np.allclose(group_gram(h @ h.T, groups, left, right), g_left @ g_right.T)


def test_mean_cosine_recovers_the_angle_between_mean_gradients() -> None:
    rng = np.random.default_rng(4)
    dim, groups = 50, 4000
    mu_a, mu_b = np.zeros(dim), np.zeros(dim)
    mu_a[0] = 1.0
    mu_b[0], mu_b[1] = 0.6, 0.8  # cosine 0.6
    noise = rng.normal(scale=0.5, size=(groups, dim))
    a, b = mu_a + noise, mu_b + noise  # shared sampling noise, as for two arms on one batch
    cosine = mean_cosine(a @ b.T, a @ a.T, b @ b.T, np.arange(groups))
    assert abs(cosine - 0.6) < 0.05


def test_pooled_agreement_of_one_draw_is_its_agreement() -> None:
    rng = np.random.default_rng(5)
    vectors = rng.normal(size=(12, 6)) + 0.5
    gram = vectors @ vectors.T
    units = np.repeat(np.arange(6), 2)
    index = np.arange(12)
    pooled = pooled_agreement([gram], [index], 8, units=[units])
    assert math.isclose(pooled, agreement(gram, index, 8, units=units))


def test_pooled_agreement_weights_draws_by_their_pairs_and_groups() -> None:
    """Two draws with their own Gram matrices: no product across draws is used."""
    rng = np.random.default_rng(6)
    first = rng.normal(size=(6, 4)) + 1.0
    second = rng.normal(size=(4, 4)) - 0.2
    grams = [first @ first.T, second @ second.T]
    indices = [np.arange(6), np.arange(4)]
    # By hand: pairs of different rows (every row its own unit) and squared norms.
    pairs = [g[~np.eye(len(g), dtype=bool)] for g in grams]
    signal = (pairs[0].sum() + pairs[1].sum()) / (pairs[0].size + pairs[1].size)
    diagonal = (np.trace(grams[0]) + np.trace(grams[1])) / 10
    expected = signal / (signal + (diagonal - signal) / 8)
    assert math.isclose(pooled_agreement(grams, indices, 8, units=[None, None]), expected)


def test_pooled_agreement_recovers_the_model_from_two_draws() -> None:
    rng = np.random.default_rng(7)
    dim, groups = 200, 2000
    mu = np.zeros(dim)
    mu[0] = 1.0  # |mu|^2 = 1, tr(Sigma) = 50, so rho_8 = 1 / (1 + 50 / 8)
    grams, indices = [], []
    for _ in range(2):
        vectors = mu + rng.normal(scale=0.5, size=(groups, dim))
        grams.append(vectors @ vectors.T)
        indices.append(np.arange(groups))
    pooled = pooled_agreement(grams, indices, 8, units=[None, None])
    assert abs(pooled - 1.0 / (1.0 + 50.0 / 8)) < 0.02
