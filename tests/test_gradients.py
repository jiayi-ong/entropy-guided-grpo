"""One game's summed score gradient at a temperature (Eq. E11.1)."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, set_seed
from trl import GRPOConfig

from contracts import GameSpec, RewardBreakdown, Trajectory, Transition
from rl_pipeline.advantages import group_advantages
from rl_pipeline.config import RunConfig
from rl_pipeline.gradients import GroupGradients, move_token_counts, trajectory_gradient
from rl_pipeline.models import load_training_policy
from rl_pipeline.train import (
    build_parser,
    build_trainer,
    default_trainer_options,
    load_training_games,
    validate_options,
)

# prompt, action "Q0 EOS", feedback, action "G0 EOS": the same layout as tests/test_sft.py.
PROMPT = [1, 1, 1]
COMPLETION = [3, 2, 1, 1, 8, 2]
MASK = [1, 1, 0, 0, 1, 1]


def lora_model(assets: Path) -> torch.nn.Module:
    torch.manual_seed(0)
    base = AutoModelForCausalLM.from_pretrained(assets)
    config = LoraConfig(r=4, lora_alpha=8, target_modules=["c_attn"], fan_in_fan_out=True)
    model = get_peft_model(base, config)
    with torch.no_grad():  # B starts at zero; make the adapter non-trivial
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(std=0.1)
    return model.eval()


def trace() -> Trajectory:
    return Trajectory(
        "g", "g-group", "g-0", prompt_ids=PROMPT, completion_ids=COMPLETION, policy_mask=MASK
    )


def manual_gradient(
    model: torch.nn.Module, temperature: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Autograd of sum_t m_t log softmax(logits / T)[x_t], from the full logits."""
    ids = torch.tensor([PROMPT + COMPLETION])
    mask = torch.tensor([0] * len(PROMPT) + MASK)[1:].bool()
    logits = model(input_ids=ids).logits[0, :-1].float()
    chosen = (logits / temperature).log_softmax(-1).gather(-1, ids[0, 1:, None]).squeeze(-1)
    trainable = [p for p in model.parameters() if p.requires_grad]
    grads = torch.autograd.grad(chosen[mask].sum(), trainable)
    return torch.cat([g.flatten() for g in grads]), chosen[mask].detach()


def test_trajectory_gradient_matches_autograd(assets: Path) -> None:
    model = lora_model(assets)
    for temperature in (1.0, 1.7):
        gradient, logprobs = trajectory_gradient(
            model, trace(), temperature=temperature, pad_token_id=0, fp16_autocast=False,
            loss_scale=8.0,
        )  # fmt: skip
        expected, expected_logprobs = manual_gradient(model, temperature)
        assert torch.allclose(gradient, expected, atol=1e-6, rtol=1e-4)
        assert torch.allclose(logprobs, expected_logprobs, atol=1e-6)
        assert len(logprobs) == sum(MASK)
    assert all(p.grad is None for p in model.parameters()), "Gradients are cleared afterwards."


def test_temperature_changes_the_gradient(assets: Path) -> None:
    model = lora_model(assets)
    one, _ = trajectory_gradient(
        model, trace(), temperature=1.0, pad_token_id=0, fp16_autocast=False
    )
    two, _ = trajectory_gradient(
        model, trace(), temperature=2.0, pad_token_id=0, fp16_autocast=False
    )
    assert not torch.allclose(one, two)


def test_per_game_gradients_reproduce_the_trainer(tmp_path: Path, assets: Path) -> None:
    """Eq. E11.1: the real trainer's group gradient is -(1/(G L)) sum_i A_i h_i.

    The trainer runs at learning rate 0 and beta 0, one group per optimizer step, with the
    T4's micro-batch 2 x 2 accumulation steps, at a temperature other than 1. The scorer
    gives every game its own return, so the advantages are not zero. Measured on
    2026-12-14: residual 7e-7 of the gradient's norm, at 1 and 2 accumulation steps.
    """
    group_size, groups, temperature = 4, 2, 1.3
    run = RunConfig(dataset_path=str(Path(__file__).parent / "fixtures/animals.json"), max_moves=3)
    torch.set_num_threads(1)
    set_seed(0)
    model, tokenizer = load_training_policy(run, assets, dtype=torch.float32)
    with torch.no_grad():  # B starts at zero; give every LoRA weight a gradient
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(std=0.1)
    games, catalog, definitions = load_training_games(run)
    parser = build_parser(run, catalog, definitions, cache_dir=tmp_path / "parser", num_processes=1)
    recorded: list[tuple[Trajectory, RewardBreakdown]] = []

    def score(trace: Trajectory, game: GameSpec) -> RewardBreakdown:
        value = (sum(trace.completion_ids) % 97) / 97.0  # a different return for each game
        recorded.append((trace, RewardBreakdown({"success": value})))
        return recorded[-1][1]

    options = {
        **default_trainer_options(str(tmp_path / "trainer")),
        "max_steps": groups,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 2,
        "steps_per_generation": 2,
        "learning_rate": 0.0,
        "beta": 0.0,
        "loss_type": "dr_grpo",
        "scale_rewards": "none",
        "temperature": temperature,
        "max_grad_norm": 1e6,
        "save_strategy": "no",
        "report_to": [],
    }
    validate_options(options)
    size = sum(p.numel() for p in model.parameters() if p.requires_grad)
    recorder = GroupGradients(groups, size)
    trainer = build_trainer(
        run, GRPOConfig(**options), model=model, tokenizer=tokenizer, games=games,
        catalog=catalog, definitions=definitions, parser=parser,
        scorer=SimpleNamespace(score=score),
    )  # fmt: skip
    trainer.add_callback(recorder)
    model.train()
    trainer.train()
    assert recorder.count == groups and len(recorded) == groups * group_size

    for k in range(groups):
        members = recorded[k * group_size : (k + 1) * group_size]
        returns = np.array([breakdown.total for _, breakdown in members])
        advantages = group_advantages(returns, group_size, "none")
        combined = torch.zeros(size, dtype=torch.float64)
        for advantage, (trace, _) in zip(advantages, members, strict=True):
            h, _ = trajectory_gradient(
                model, trace, temperature=temperature, pad_token_id=tokenizer.pad_token_id,
                fp16_autocast=False,
            )  # fmt: skip
            combined += float(advantage) * h.double()
        expected = -combined / (group_size * options["max_completion_length"])
        trainer_gradient = recorder.rows[k].double()
        assert trainer_gradient.norm() > 0, "A zero gradient would make the comparison empty."
        assert (trainer_gradient - expected).norm() / trainer_gradient.norm() < 1e-5


# Per-token weights for per-move credit (notebooks/experiments/README.md, section 4).


def two_move_trace() -> Trajectory:
    """The module's trace, with the two moves its mask holds ("Q0 EOS", then "G0 EOS")."""
    move = Transition(1, "no", 4, 2, True, False, False, None, 2.0, 1.0, 1.0)
    guess = Transition(2, "correct", 2, 2, False, True, True, "correct_guess", 1.0, 1.0, 0.0)
    return replace(trace(), transitions=[move, guess])


def manual_weighted_gradient(
    model: torch.nn.Module, temperature: float, weights: np.ndarray
) -> torch.Tensor:
    """Autograd of sum_t w_t log softmax(logits / T)[x_t] over the action tokens."""
    ids = torch.tensor([PROMPT + COMPLETION])
    mask = torch.tensor([0] * len(PROMPT) + MASK)[1:].bool()
    logits = model(input_ids=ids).logits[0, :-1].float()
    chosen = (logits / temperature).log_softmax(-1).gather(-1, ids[0, 1:, None]).squeeze(-1)
    trainable = [p for p in model.parameters() if p.requires_grad]
    loss = (chosen[mask] * torch.tensor(weights, dtype=torch.float32)).sum()
    return torch.cat([g.flatten() for g in torch.autograd.grad(loss, trainable)])


def test_move_token_counts_without_trailing_feedback() -> None:
    # As after a guess or a token_limit stop: the last move is not followed by feedback.
    trace_ = two_move_trace()
    assert trace_.policy_mask[-1] == 1
    assert move_token_counts(trace_) == [2, 2]


def test_move_token_counts_must_match_the_moves() -> None:
    trace_ = two_move_trace()
    with pytest.raises(AssertionError):
        move_token_counts(replace(trace_, transitions=trace_.transitions[:1]))


def test_weighted_gradient_matches_autograd(assets: Path) -> None:
    model, w = lora_model(assets), np.array([0.3, 0.3, -0.7, -0.7])
    got, _ = trajectory_gradient(model, two_move_trace(), temperature=1.3, pad_token_id=0,
                                 fp16_autocast=False, token_weights=w)  # fmt: skip
    assert torch.allclose(got, manual_weighted_gradient(model, 1.3, w), rtol=1e-4, atol=1e-7)


def test_uniform_weights_give_scaled_h(assets: Path) -> None:
    model = lora_model(assets)
    h, _ = trajectory_gradient(
        model, two_move_trace(), temperature=1.0, pad_token_id=0, fp16_autocast=False
    )
    v, _ = trajectory_gradient(model, two_move_trace(), temperature=1.0, pad_token_id=0,
                               fp16_autocast=False, token_weights=np.full(4, -0.4))  # fmt: skip
    assert torch.allclose(v, -0.4 * h, rtol=1e-5, atol=1e-8)


def test_zero_weights_give_zero_gradient(assets: Path) -> None:
    v, logprobs = trajectory_gradient(lora_model(assets), two_move_trace(), temperature=1.0,
                                      pad_token_id=0, fp16_autocast=False, token_weights=np.zeros(4))  # fmt: skip
    assert torch.equal(v, torch.zeros_like(v)) and len(logprobs) == 4


def test_token_weights_need_one_weight_per_action_token(assets: Path) -> None:
    with pytest.raises(AssertionError):
        trajectory_gradient(lora_model(assets), two_move_trace(), temperature=1.0, pad_token_id=0,
                            fp16_autocast=False, token_weights=np.ones(3))  # fmt: skip
