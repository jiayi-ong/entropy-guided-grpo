"""NumPy references for GRPO's group advantages and clipped loss, following TRL 0.29.0.

These are second, plain implementations of what TRL computes inside GRPOTrainer, so E2 and
E4 can study the signal outside the trainer, and the tests can check TRL against them:
- Eq. E2.7 / E4.1: the group advantage, under group, batch or no scaling;
- Eq. E4.5: the leave-one-out (RLOO) baseline;
- Eq. E2.8: how strongly one update's advantages point toward a feature q;
- Eq. E4.2 to E4.4: the clipped surrogate per token, three loss denominators, and the
  k3 KL estimate.
Arrays are shaped (number of completions,) for returns and advantages, and
(number of completions, completion length) for per-token values. Completions are stored
group by group: the first group_size rows are group 0, and so on.
"""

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
