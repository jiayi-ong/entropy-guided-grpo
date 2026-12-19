"""NumPy references for GRPO's group advantages and clipped loss, following TRL 0.29.0.

These are second, plain implementations of what TRL computes inside GRPOTrainer, so E2 and
E4 can study the signal outside the trainer, and the tests can check TRL against them:
- Eq. E2.7 / E4.1: the group advantage, under group, batch or no scaling;
- Eq. E4.5: the leave-one-out (RLOO) baseline;
- Eq. E2.8: how strongly one update's advantages point toward a feature q;
- Eq. E4.2 to E4.4: the clipped surrogate per token, three loss denominators, and the
  k3 KL estimate.
The per-move credit functions at the end (reward-to-go, per-game, M1, M2 and M4) are this
project's extension, not TRL's: notebooks/experiments/README.md, section 4, "Per-move credit".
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


# Per-move credit (notebooks/experiments/README.md, section 4, "Per-move credit").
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


# M4, state-value credit (notebooks/experiments/README.md, section 4, "Per-move credit"). A move's
# state is k, the number of candidates still possible before it. V(k) is the policy's own
# mean reward-to-go over moves made with k left, pooled over many games. Unlike M1 and M2,
# a move's credit then depends only on the state it starts from and the state it leaves,
# not on how the rest of its game went.


def state_value_sums(
    rewards: np.ndarray, sizes_before: Sequence[int]
) -> dict[int, tuple[float, int]]:
    """One game's contribution to the value table: per k, (sum of R_t, number of moves).

    Args:
        rewards: The game's per-move rewards r_1..r_m.
        sizes_before: k_t, the number of candidates still possible before move t, one per move.

    Returns:
        For each k the game visited, the sum of the reward-to-go R_t over its moves made with
        k left, and how many such moves there were. Moves that repeat a state count each time.
    """
    _check_group([rewards])
    assert len(sizes_before) == len(rewards), "One state size per move."
    sums: dict[int, tuple[float, int]] = {}
    for value, k in zip(reward_to_go(rewards), sizes_before, strict=True):
        total, moves = sums.get(int(k), (0.0, 0))
        sums[int(k)] = (total + float(value), moves + 1)
    return sums


def pooled_state_values(
    games: Sequence[tuple[str, dict[int, tuple[float, int]]]], *, leave_out: str | None
) -> dict[int, tuple[float, int]]:
    """V(k) pooled over many played games, leaving one game out: per k, (V(k), moves).

    Args:
        games: (game_id, state_value_sums of one played sample), for every sample of every
            draw. Samples of the same game share its game_id.
        leave_out: A game_id whose samples are left out, so that a game's own moves never
            enter the values used to score it; None keeps every game.

    Returns:
        For each k seen in the kept games, the mean reward-to-go of moves made with k left,
        and the number of moves behind it.
    """
    totals: dict[int, tuple[float, int]] = {}
    for game_id, sums in games:
        if game_id == leave_out:
            continue
        for k, (value, moves) in sums.items():
            total, count = totals.get(k, (0.0, 0))
            totals[k] = (total + value, count + moves)
    return {k: (total / count, count) for k, (total, count) in sorted(totals.items())}


def pool_rare_states(
    games: Sequence[tuple[str, dict[int, tuple[float, int]]]],
    *,
    min_moves: int,
    leave_one_out: bool,
    merge_short_last: bool = False,
) -> dict[int, int]:
    """Group each rare state with the next smaller k, judged by move counts only.

    Going down from the largest k, each k joins the open group. The group closes once every
    game that visits it would have at least `min_moves` moves behind its value: moves of other
    games when `leave_one_out` is True, all moves otherwise. A group is labelled by its
    smallest k. Only the move counts are read, never the values or the outcomes, so the
    grouping cannot be tuned to the results. A group joins states the policy reaches the same
    way (for example 13 to 15 left, after questions that ruled out few candidates).

    Args:
        games: (game_id, state_value_sums of one played sample), as for `pooled_state_values`.
        min_moves: The moves a value must rest on.
        leave_one_out: Whether each game's own moves are left out of the values that score it.
        merge_short_last: What to do when the group that holds the smallest k never gets
            enough moves, because no smaller k is left to join. False (E10, E11): fail. True
            (training, E13): join it to the group above, the nearest one left. A run of many
            updates must not stop because one window's smallest states were rare, and the
            merge keeps every value's support at `min_moves` or more: it adds moves to the
            group's total at least as fast as to any one game's own share.

    Returns:
        For every k seen, the label of its group. Map each move's k through it before
        `state_value_sums` and `state_value_credit`.

    Raises:
        AssertionError: If the group that holds the smallest k never has enough moves (and
            `merge_short_last` is False, or there is no group above to join).
    """
    counts: dict[str, dict[int, int]] = {}
    for game_id, sums in games:
        own = counts.setdefault(game_id, {})
        for k, (_, moves) in sums.items():
            own[k] = own.get(k, 0) + moves
    totals: dict[int, int] = {}
    for own in counts.values():
        for k, moves in own.items():
            totals[k] = totals.get(k, 0) + moves
    groups: dict[int, int] = {}
    open_group: list[int] = []
    for k in sorted(totals, reverse=True):
        open_group.append(k)
        total = sum(totals[j] for j in open_group)
        visits = [sum(own.get(j, 0) for j in open_group) for own in counts.values()]
        largest_own = max(visits) if leave_one_out else 0
        if total - largest_own >= min_moves:
            groups |= {j: min(open_group) for j in open_group}
            open_group = []
    if open_group and merge_short_last and groups:
        above = min(groups.values())  # the label of the closed group just above
        groups = {k: min(open_group) if label == above else label for k, label in groups.items()}
        groups |= {j: min(open_group) for j in open_group}
        open_group = []
    assert not open_group, f"States {open_group} have too few moves even when pooled."
    return groups


def group_state_sums(
    sums: dict[int, tuple[float, int]], groups: dict[int, int]
) -> dict[int, tuple[float, int]]:
    """One sample's sums per k (`state_value_sums`), merged into the groups of rare states.

    Args:
        sums: For each k, (sum of reward-to-go, moves).
        groups: Each k's group label, from `pool_rare_states`.

    Returns:
        For each group the sample visited, the summed reward-to-go and moves of its states.

    Raises:
        KeyError: If a k has no group.
    """
    merged: dict[int, tuple[float, int]] = {}
    for k, (total, moves) in sums.items():
        old_total, old_moves = merged.get(groups[k], (0.0, 0))
        merged[groups[k]] = (old_total + total, old_moves + moves)
    return merged


def state_value_credit(
    rewards: np.ndarray, sizes_before: Sequence[int], values: dict[int, float]
) -> np.ndarray:
    """M4: A_t = r_t + V(k_{t+1}) - V(k_t), with V = 0 after the game's last move.

    Every game's last move ends it (a guess, or the move or token limit), so nothing follows
    it. The credits telescope: their sum is the game's return minus V(k_1). So each game's
    total is that of a per-game rule with baseline V(k_1); only its split over the moves is
    new. A move that leaves k unchanged (a question that rules nothing out) gets exactly r_t.

    Args:
        rewards: The game's per-move rewards r_1..r_m.
        sizes_before: k_t before each move, one per move.
        values: V(k). Arm I's own values give `sv_own`; arm B's values used for arm I's
            rewards give `sv_task`, whose credit is arm B's plus the bonus of each move.

    Returns:
        The per-move advantages, one per move.

    Raises:
        AssertionError: If a visited k has no value. Nothing is merged or skipped here: rare
            states are grouped beforehand, explicitly, by `pool_rare_states`.
    """
    _check_group([rewards])
    assert len(sizes_before) == len(rewards), "One state size per move."
    missing = sorted({int(k) for k in sizes_before} - set(values))
    assert not missing, f"No value V(k) for k in {missing}."
    before = np.array([values[int(k)] for k in sizes_before])
    after = np.append(before[1:], 0.0)
    return rewards + after - before


def token_credit(move_credit: np.ndarray, policy_mask: Sequence[int]) -> np.ndarray:
    """Spread per-move credit over a sample's completion tokens (M4 in training, E13).

    Each move's action is one unbroken run of the policy's own tokens (mask 1), and environment
    feedback sits between moves (mask 0). Every token of move t's run carries A_t; feedback
    tokens carry 0, so they add nothing to the loss (TRL masks them out as well).

    Args:
        move_credit: A_1..A_m, one per move (`state_value_credit` plus each move's bonus).
        policy_mask: One 0/1 entry per completion token.

    Returns:
        The per-token credit, as float64, one value per mask entry.

    Raises:
        AssertionError: If the number of runs of policy tokens differs from the number of
            moves, which would put credit on the wrong move.
    """
    mask = np.asarray(policy_mask, dtype=int)
    run_starts = np.diff(np.concatenate(([0], mask))) == 1  # a 0 -> 1 step starts a move's run
    assert int(run_starts.sum()) == len(move_credit), (
        f"{int(run_starts.sum())} runs of policy tokens for {len(move_credit)} moves."
    )
    run_index = np.cumsum(run_starts) - 1  # which move each token belongs to (-1 before any)
    credit = np.asarray(move_credit, dtype=np.float64)
    return np.where(mask == 1, credit[np.maximum(run_index, 0)], 0.0)


def window_values(
    window: Sequence[tuple[str, dict[int, tuple[float, int]]]],
    scored_games: Sequence[str],
    *,
    min_moves: int,
) -> tuple[dict[int, int], dict[str, dict[int, tuple[float, int]]]]:
    """The value table for one update's games, from a window of recent training samples.

    In training (E13), V(k) comes from the run's own samples of the current update and a few
    before it. Rare states are grouped by `pool_rare_states` (leaving one game out, and
    joining a short last group to the one above), then each scored game gets the values of
    the window without any of its own samples, as in E10 and E11.

    Args:
        window: (game_id, `state_value_sums` of one sample, from the task reward), for every
            sample in the window.
        scored_games: The game ids of the update being scored.
        min_moves: The moves of other games each value must rest on.

    Returns:
        (groups, tables): each k's group label, and for each scored game, its value table by
        group label: (V, moves behind it).
    """
    groups = pool_rare_states(
        window, min_moves=min_moves, leave_one_out=True, merge_short_last=True
    )
    grouped = [(game_id, group_state_sums(sums, groups)) for game_id, sums in window]
    tables = {game: pooled_state_values(grouped, leave_out=game) for game in set(scored_games)}
    return groups, tables
