"""NumPy references for GRPO's group advantages and clipped loss, following TRL 0.29.0.

These are second, plain implementations of what TRL computes inside GRPOTrainer, so E2 and
E4 can study the signal outside the trainer, and the tests can check TRL against them:
- Eq. E2.7 / E4.1: the group advantage, under group, batch or no scaling;
- Eq. E4.5: the leave-one-out (RLOO) baseline;
- Eq. E2.8: how strongly one update's advantages point toward a feature q;
- Eq. E4.2 to E4.4: the clipped surrogate per token, three loss denominators, and the
  k3 KL estimate.
The per-move credit functions at the end (reward-to-go, per-game, M1 and M2) are this
project's extension, not TRL's: notebooks/explore/README.md, section 4, "Per-move credit".
Arrays are shaped (number of completions,) for returns and advantages, and
(number of completions, completion length) for per-token values. Completions are stored
group by group: the first group_size rows are group 0, and so on.
"""

from collections.abc import Hashable, Sequence

import numpy as np

# TRL adds this to the standard deviation before dividing (grpo_trainer.py, TRL 0.29.0).
TRL_STD_EPS = 1e-4


def _groups(values: np.ndarray, group_size: int) -> np.ndarray:
    if values.ndim != 1 or len(values) % group_size:
        raise ValueError("Returns must be a flat array made of whole groups.")
    return values.reshape(-1, group_size)


def group_advantages(
    returns: np.ndarray, group_size: int, scaling: str, eps: float = TRL_STD_EPS
) -> np.ndarray:
    """Eq. E2.7 / E4.1: A_i = (R_i - mean of its group) / (std + eps).

    Args:
        returns: One complete-game return per completion.
        group_size: G, the completions per group.
        scaling: "group" divides by the group's std; "batch" by the std of all returns;
            "none" does not divide. Both stds are unbiased (N - 1), as torch.std is.
        eps: Added to the std, as in TRL.

    Returns:
        One advantage per completion.
    """
    grouped = _groups(returns, group_size)
    centered = (grouped - grouped.mean(axis=1, keepdims=True)).reshape(-1)
    if scaling == "none":
        return centered
    if scaling == "group":
        spread = np.repeat(grouped.std(axis=1, ddof=1), group_size)
    elif scaling == "batch":
        spread = np.full(len(returns), returns.std(ddof=1))
    else:
        raise ValueError(f"Unknown scaling {scaling!r}; use group, batch or none.")
    return centered / (spread + eps)


def leave_one_out_advantages(returns: np.ndarray, group_size: int) -> np.ndarray:
    """Eq. E4.5: A_i = R_i - (mean of the other G - 1 returns in the group)."""
    grouped = _groups(returns, group_size)
    others = (grouped.sum(axis=1, keepdims=True) - grouped) / (group_size - 1)
    return (grouped - others).reshape(-1)


def informative_fraction(returns: np.ndarray, group_size: int) -> float:
    """The share of groups whose returns are not all equal, so they give a learning signal.

    A group counts as uninformative when its std is close to 0 (np.isclose defaults),
    matching TRL's logged frac_reward_zero_std: informative = 1 - frac_reward_zero_std.
    """
    spread = _groups(returns, group_size).std(axis=1, ddof=1)
    return float(np.mean(~np.isclose(spread, 0.0)))


def alignment(advantages: np.ndarray, feature: np.ndarray, group_size: int) -> float:
    """Eq. E2.8: the mean over groups of (1/G) * sum_i A_i * q_i.

    Positive means one update pushes probability toward completions with higher q (for
    example mean question EIG, or -M for speed). It ignores how the policy's gradients
    interact, so it is a proxy for direction, not a prediction of the update.
    """
    products = _groups(advantages * feature, group_size)
    return float(products.mean(axis=1).mean())


def clipped_surrogate_loss(
    logps: np.ndarray,
    old_logps: np.ndarray,
    advantages: np.ndarray,
    mask: np.ndarray,
    *,
    loss_type: str,
    epsilon: float,
    max_completion_length: int,
    beta: float = 0.0,
    ref_logps: np.ndarray | None = None,
) -> float:
    """Eq. E4.2 to E4.4: TRL's GRPO loss for one batch, without gradient accumulation.

    Per token: -min(rho * A, clip(rho, 1 - eps, 1 + eps) * A) + beta * k3, where
    rho = exp(logp - old_logp) and k3 = exp(ref - logp) - (ref - logp) - 1. Then:
    - "grpo": average each sequence's masked tokens, then average over sequences;
    - "bnpo": sum over all masked tokens divided by their count;
    - "dr_grpo": sum over all masked tokens divided by batch size x max_completion_length.

    Args:
        logps: Current per-token log-probabilities.
        old_logps: Log-probabilities of the policy that sampled the tokens.
        advantages: One advantage per sequence.
        mask: 1 for the policy's own action tokens, 0 elsewhere (feedback, padding).
        loss_type: "grpo", "bnpo" or "dr_grpo".
        epsilon: The clipping range.
        max_completion_length: Used only by "dr_grpo".
        beta: The KL coefficient.
        ref_logps: Reference-policy log-probabilities, required when beta is not 0.

    Returns:
        The loss value.
    """
    ratio = np.exp(logps - old_logps)
    advantage = advantages[:, None]
    per_token = -np.minimum(ratio * advantage, np.clip(ratio, 1 - epsilon, 1 + epsilon) * advantage)
    if beta:
        assert ref_logps is not None, "A KL term needs reference log-probabilities."
        gap = ref_logps - logps
        per_token = per_token + beta * (np.exp(gap) - gap - 1)
    masked = per_token * mask
    if loss_type == "grpo":
        return float((masked.sum(axis=1) / np.maximum(mask.sum(axis=1), 1.0)).mean())
    if loss_type == "bnpo":
        return float(masked.sum() / max(mask.sum(), 1.0))
    if loss_type == "dr_grpo":
        return float(masked.sum() / (len(logps) * max_completion_length))
    raise ValueError(f"Unknown loss type {loss_type!r}; use grpo, bnpo or dr_grpo.")


# Per-move credit (notebooks/explore/README.md, section 4, "Per-move credit").
# A group is a sequence of games; each game is a 1-D array of its per-move rewards
# r_1..r_m (m >= 1), in move order. Every function returns one array of per-move
# advantages per game, with the game's length. None of them divides by a standard
# deviation, as with E4's scale_rewards "none".


def _check_group(group: Sequence[np.ndarray]) -> None:
    assert len(group) >= 1, "A group needs at least one game."
    for rewards in group:
        assert rewards.ndim == 1 and len(rewards) >= 1, "Each game needs at least one move."
        assert np.isfinite(rewards).all(), "Per-move rewards must be finite."


def reward_to_go(rewards: np.ndarray) -> np.ndarray:
    """R_t = sum of r_tau for tau >= t, undiscounted, so R_1 is the game's return."""
    return np.cumsum(rewards[::-1])[::-1]


def game_credit(group: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Today's per-game credit: A_i = R_i - mean_j R_j, the same on every move of game i.

    R_i is game i's return, the sum of its per-move rewards. Its value equals
    `group_advantages(returns, G, "none")`.
    """
    _check_group(group)
    returns = np.array([rewards.sum() for rewards in group])
    advantages = returns - returns.mean()
    return [np.full(len(rewards), a) for rewards, a in zip(group, advantages, strict=True)]


def move_number_credit(group: Sequence[np.ndarray]) -> list[np.ndarray]:
    """M1: reward-to-go against a move-number baseline.

    A_{i,t} = R_{i,t} - mean{R_{j,t} : j in the group, m_j >= t}. The mean includes game i,
    as GRPO's group mean does; games that ended before move t are left out. A move that
    only game i reached therefore gets 0.
    """
    _check_group(group)
    to_go = [reward_to_go(rewards) for rewards in group]
    credit = []
    for own in to_go:
        baseline = np.array(
            [np.mean([other[t] for other in to_go if len(other) > t]) for t in range(len(own))]
        )
        credit.append(own - baseline)
    return credit


def anchor_state_credit(
    group: Sequence[np.ndarray], states: Sequence[Sequence[Hashable]], *, step_weight: float
) -> list[np.ndarray]:
    """M2: anchor states (GiGPO; Feng et al., 2025). A_{i,t} = A_i^game + omega * A_{i,t}^step.

    A_{i,t}^step = R_{i,t} - mean{R_{j,s} : (j, s) a move of the group made from the same
    state as (i, t)}. Moves from one state are pooled whether they are in sibling games or
    repeat within one game (a question that rules nothing out leaves the state unchanged).
    A state reached by only one move gives A^step = 0. Every game starts from the same
    state, so a first move's step term equals its per-game advantage; GiGPO behaves the
    same way, and this is kept.

    Args:
        group: Each game's per-move rewards.
        states: states[i][t] is game i's state before move t (for this game, the set of
            candidates still possible), one per move.
        step_weight: omega, the weight of the step term; 0 gives per-game credit.

    Returns:
        One array of per-move advantages per game.
    """
    _check_group(group)
    assert len(states) == len(group), "One state list per game."
    for rewards, game_states in zip(group, states, strict=True):
        assert len(game_states) == len(rewards), "One state per move."
    to_go = [reward_to_go(rewards) for rewards in group]
    pools: dict[Hashable, list[float]] = {}
    for own, game_states in zip(to_go, states, strict=True):
        for value, state in zip(own, game_states, strict=True):
            pools.setdefault(state, []).append(float(value))
    credit = []
    for own, game_states, per_game in zip(to_go, states, game_credit(group), strict=True):
        step = own - np.array([np.mean(pools[state]) for state in game_states])
        credit.append(per_game + step_weight * step)
    return credit
