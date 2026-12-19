"""Policy gradients at a fixed policy, recorded for the gradient checks (E4, E11).

Two ways to record them:
- `GroupGradients` copies the real trainer's gradient at each optimizer step. E4 runs the
  trainer at learning rate 0 with one group per step, so each step's gradient is one group's
  g_k (Eq. E4.6), exactly as the optimizer would see it.
- `trajectory_gradient` computes one game's summed score gradient h_i directly (Eq. E11.1).
  Under dr_grpo at the start, a group's gradient is a weighted sum of its games' h_i, so
  storing h_i once lets every reward variant be evaluated afterwards on the CPU. E11 checks
  the two against each other (its parity gate).

With per-token weights, `trajectory_gradient` computes v = grad sum_j w_j log pi_T(x_j)
instead. Per-move credit gives every action token its move's advantage
(notebooks/experiments/README.md, section 4, "Per-move credit"); `move_token_counts` says how
many tokens each move has.
"""

from typing import Any

import numpy as np
import torch
from transformers import TrainerCallback

from baselines_sft.sft import action_batch, action_token_logprobs, trajectory_sequence
from contracts import Trajectory


class GroupGradients(TrainerCallback):
    """Copies each optimizer step's gradient (one group's g_k, Eq. E4.6) to the CPU in fp32."""

    def __init__(self, groups: int, size: int) -> None:
        self.rows = torch.zeros(groups, size)  # about 37 MB per group for the 1.5B adapter
        self.count = 0

    def on_pre_optimizer_step(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        trainable = [p for p in kwargs["model"].parameters() if p.requires_grad]
        assert all(p.grad is not None for p in trainable), (
            "Every trainable weight needs a gradient."
        )
        self.rows[self.count] = torch.cat(
            [p.grad.detach().float().flatten() for p in trainable]
        ).cpu()
        self.count += 1


def move_token_counts(trace: Trajectory) -> list[int]:
    """The number of action tokens of each move, in move order.

    The rollout appends each move's generated tokens with mask 1 and the feedback after it
    with mask 0, and feedback always has at least one token. So each move is one run of 1s
    in `policy_mask`. The last move has no feedback after it (the game ended, or the next
    feedback did not fit: "token_limit").

    Raises:
        AssertionError: If the number of runs differs from the number of moves.
    """
    counts: list[int] = []
    previous = 0
    for value in trace.policy_mask:
        if value == 1:
            if previous == 0:
                counts.append(0)
            counts[-1] += 1
        previous = value
    assert len(counts) == len(trace.transitions), (
        f"{trace.rollout_id}: {len(counts)} runs of action tokens for "
        f"{len(trace.transitions)} moves."
    )
    return counts


def trajectory_gradient(
    model: Any,
    trace: Trajectory,
    *,
    temperature: float,
    pad_token_id: int,
    fp16_autocast: bool,
    loss_scale: float = 1.0,
    token_weights: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One game's summed score gradient h = sum_t m_t grad log pi_T(x_t) (Eq. E11.1).

    pi_T is softmax(logits / T), the distribution the game was sampled from, and m marks the
    policy's own action tokens (the same mask the trainer uses). The model's train/eval mode
    is left as the caller set it.

    fp16. On a T4 the trainer runs the forward pass under fp16 autocast and scales the loss
    before backward, so that small gradients do not underflow in fp16. This function does
    the same with a fixed scale, then divides it out. Too large a scale overflows; the
    result is then not finite, and the assert says so.

    Args:
        model: The policy, with its trainable (LoRA) weights.
        trace: A played game.
        temperature: The sampling temperature T.
        pad_token_id: Padding id for `action_batch` (one row, so no padding is added).
        fp16_autocast: Run the forward pass under fp16 autocast, as the trainer does with
            fp16 on.
        loss_scale: The fixed loss scale.
        token_weights: None for h. Otherwise one weight w_j per action token, in order, and
            the result is v = grad sum_j w_j log pi_T(x_j). The weights are divided by
            their largest absolute value before the backward pass and the gradient is
            multiplied back afterwards: per-move weights are often small (about 0.01),
            small gradients can underflow in fp16, and v is linear in w, so this is exact.
            All-zero weights give an exact zero vector, without a backward pass.

    Returns:
        h (or v) as a flat fp32 CPU vector over the trainable weights (in
        `model.parameters()` order), and the action tokens' log-probabilities (fp32, CPU),
        for comparing with the log-probabilities stored at sampling time.
    """
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert trainable, "The model has no trainable weights."
    for p in trainable:
        p.grad = None
    device = next(model.parameters()).device
    batch = action_batch([trajectory_sequence(trace)], pad_token_id=pad_token_id, device=device)
    keep = batch["loss_mask"][0, 1:].bool()
    with torch.autocast(device.type, dtype=torch.float16, enabled=fp16_autocast):
        logprobs = action_token_logprobs(model, batch, temperature=temperature)[0]
    if token_weights is None:
        objective, unscale = logprobs.sum(), 1.0
    else:
        assert token_weights.shape == (int(keep.sum()),), (
            f"{trace.rollout_id}: one weight per action token is needed."
        )
        assert np.isfinite(token_weights).all(), "Token weights must be finite."
        largest = float(np.abs(token_weights).max())
        if largest == 0:
            size = sum(p.numel() for p in trainable)
            return torch.zeros(size), logprobs[keep].detach().float().cpu()
        weights = torch.tensor(token_weights / largest, dtype=torch.float32, device=device)
        objective, unscale = (logprobs[keep] * weights).sum(), largest
    (objective * loss_scale).backward()
    gradient = torch.cat([p.grad.detach().float().flatten() for p in trainable]).cpu()
    gradient *= unscale / loss_scale
    for p in trainable:
        p.grad = None
    assert torch.isfinite(gradient).all(), (
        f"Non-finite gradient for {trace.rollout_id}: lower loss_scale ({loss_scale})."
    )
    return gradient, logprobs[keep].detach().float().cpu()
