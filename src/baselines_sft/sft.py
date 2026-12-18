"""Supervised fine-tuning on demonstrations with a masked negative log-likelihood.

Eq. E3.1: for a demonstration with tokens x_1..x_L and action mask m (1 for the policy's
own action tokens, including each action's EOS; 0 for prompt, feedback and padding),

    NLL = - sum_j m_{j+1} * log p(x_{j+1} | x_1..x_j).

Only action tokens are trained, exactly the tokens GRPO later trains, so SFT and RL
optimize the same part of the transcript. Losses are summed over tokens and divided by
the number of action tokens in the whole optimizer step (token-weighted), so splitting a
step into microbatches does not change the update.
"""

from typing import Any

import torch

from contracts import Trajectory


def trajectory_sequence(trace: Trajectory) -> tuple[list[int], list[int]]:
    """A trajectory's full token sequence and its action mask (prompt tokens get 0)."""
    return trace.prompt_ids + trace.completion_ids, [0] * len(trace.prompt_ids) + trace.policy_mask


def action_batch(
    sequences: list[tuple[list[int], list[int]]], *, pad_token_id: int, device: torch.device
) -> dict[str, torch.Tensor]:
    """Right-pad sequences into "input_ids", "attention_mask" and "loss_mask" tensors.

    Right padding keeps every real token at its usual position; with causal attention the
    padding after a sequence cannot affect its real tokens.
    """
    width = max(len(ids) for ids, _ in sequences)
    ids = [ids + [pad_token_id] * (width - len(ids)) for ids, _ in sequences]
    attention = [[1] * len(ids) + [0] * (width - len(ids)) for ids, _ in sequences]
    loss = [mask + [0] * (width - len(mask)) for _, mask in sequences]
    for (sequence, mask), row in zip(sequences, attention, strict=True):
        assert len(sequence) == len(mask), "Each token needs one mask value."
        assert sum(mask) <= sum(row)
    return {
        "input_ids": torch.tensor(ids, device=device),
        "attention_mask": torch.tensor(attention, device=device),
        "loss_mask": torch.tensor(loss, device=device),
    }


def first_action_position(loss_mask: torch.Tensor) -> int | None:
    """The first position j that predicts an action token in any row, or None if none does.

    Position j predicts token j + 1, so this is the first column where loss_mask[:, j + 1] is
    set. Logits are needed only from here on: `action_token_logprobs` keeps length - j
    positions, and E1's memory accounting counts the same ones.
    """
    positions = loss_mask[:, 1:].any(dim=0).nonzero()
    return int(positions[0]) if len(positions) else None


def action_token_logprobs(
    model: Any, batch: dict[str, torch.Tensor], *, temperature: float = 1.0
) -> torch.Tensor:
    """Log-probability of each next token, kept only where that token is an action token.

    Position j holds log p(x_{j+1} | x_1..x_j) times loss_mask[j + 1]. Logits are needed
    only from the first position that predicts an action token, so `logits_to_keep` skips
    the long prompt; the kept logits use positions x vocabulary x 4 bytes in fp32
    (Eq. E1.2), which is what limits the SFT batch size on a T4.

    Args:
        model: A causal language model.
        batch: The output of `action_batch`.
        temperature: The sampling temperature T. The probabilities are those of
            softmax(logits / T): the distribution the sampler draws from and stores
            (`CachedTransformersPolicy`), and the one TRL trains at that temperature.
            SFT uses the default, 1.0, which leaves the logits unchanged.

    Returns:
        A [batch, length - 1] tensor.
    """
    assert temperature > 0, "The temperature must be positive."
    ids = batch["input_ids"]
    target_mask = batch["loss_mask"][:, 1:]
    out = torch.zeros(target_mask.shape, device=ids.device)
    start = first_action_position(batch["loss_mask"])
    if start is None:
        return out
    keep = ids.shape[1] - start
    logits = model(
        input_ids=ids, attention_mask=batch["attention_mask"], logits_to_keep=keep
    ).logits
    logprobs = (logits[:, :-1].float() / temperature).log_softmax(-1)
    chosen = logprobs.gather(-1, ids[:, start + 1 :].unsqueeze(-1)).squeeze(-1)
    out[:, start:] = chosen * target_mask[:, start:]
    return out


def masked_nll(model: Any, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, int]:
    """Eq. E3.1: the summed NLL over action tokens, and how many action tokens there are."""
    return -action_token_logprobs(model, batch).sum(), int(batch["loss_mask"][:, 1:].sum())


def sft_step(
    model: Any,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    microbatches: list[dict[str, torch.Tensor]],
    *,
    max_grad_norm: float,
) -> dict[str, float]:
    """One optimizer step over several microbatches, weighted by action tokens.

    Each microbatch contributes its NLL sum divided by the action tokens of the whole
    step, so the gradient equals that of one batch holding every sequence. fp16 autocast
    is used only when the scaler is enabled (a T4 has no bf16). The model's train/eval
    mode is left as the caller set it.

    Returns:
        "train_nll" (mean per action token), "action_tokens", "grad_norm" (before
        clipping) and "loss_scale" (1.0 without a scaler).
    """
    total = sum(int(mb["loss_mask"][:, 1:].sum()) for mb in microbatches)
    assert total > 0, "The step has no action tokens."
    optimizer.zero_grad(set_to_none=True)
    summed = 0.0
    for microbatch in microbatches:
        device_type = microbatch["input_ids"].device.type
        with torch.autocast(device_type, dtype=torch.float16, enabled=scaler.is_enabled()):
            nll, _ = masked_nll(model, microbatch)
        scaler.scale(nll / total).backward()
        summed += nll.item()
    scaler.unscale_(optimizer)
    trainable = [p for p in model.parameters() if p.requires_grad]
    grad_norm = torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
    scaler.step(optimizer)
    scaler.update()
    return {
        "train_nll": summed / total,
        "action_tokens": float(total),
        "grad_norm": float(grad_norm),
        "loss_scale": float(scaler.get_scale()) if scaler.is_enabled() else 1.0,
    }


def validation_nll(model: Any, batches: list[dict[str, torch.Tensor]]) -> float:
    """Mean NLL per action token over the batches, in eval mode; the mode is restored."""
    was_training = model.training
    model.eval()
    try:
        summed = 0.0
        count = 0
        with torch.no_grad():
            for batch in batches:
                nll, tokens = masked_nll(model, batch)
                summed += nll.item()
                count += tokens
        return summed / count
    finally:
        model.train(was_training)
