"""NumPy references for GRPO advantages and loss, checked by hand and against TRL 0.29."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from datasets import Dataset
from trl import GRPOConfig

from contracts import GameSpec, RewardBreakdown, Trajectory
from parser.deterministic import QuestionIDParser
from reward_design.rewards import FixtureReward
from rl_pipeline.advantages import (
    alignment,
    anchor_state_credit,
    clipped_surrogate_loss,
    game_credit,
    group_advantages,
    informative_fraction,
    leave_one_out_advantages,
    move_number_credit,
    reward_to_go,
)
from rl_pipeline.config import RunConfig
from rl_pipeline.models import load_training_policy
from rl_pipeline.rollout import public_prompt
from rl_pipeline.train import default_trainer_options
from rl_pipeline.trainer import GameGRPOTrainer


def test_hand_values_for_three_groups() -> None:
    returns = np.array([0.0, 0.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.95, 0.96, 0.97, 0.98])
    group = group_advantages(returns, 4, "group")
    expected = 0.5 / (np.sqrt(1 / 3) + 1e-4)
    assert np.allclose(group[:4], [-expected, -expected, expected, expected])
    assert np.allclose(group[4:8], 0.0)
    assert np.abs(group[8:]).max() > 0.5  # tiny reward gaps become full-size advantages
    batch = group_advantages(returns, 4, "batch")
    assert np.abs(batch[8:]).max() < 0.05  # the batch std keeps them small
    none = group_advantages(returns, 4, "none")
    assert np.allclose(none[:4], [-0.5, -0.5, 0.5, 0.5])


def test_rloo_hand_values() -> None:
    advantages = leave_one_out_advantages(np.array([0.0, 0.0, 1.0, 1.0]), 4)
    assert np.allclose(advantages, [-2 / 3, -2 / 3, 2 / 3, 2 / 3])


def test_informative_fraction_counts_groups_with_spread() -> None:
    returns = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    assert informative_fraction(returns, 4) == 0.5


def test_alignment_sign() -> None:
    advantages = np.array([-1.0, -1.0, 1.0, 1.0])
    assert alignment(advantages, np.array([0.0, 0.0, 2.0, 2.0]), 4) == pytest.approx(1.0)
    assert alignment(advantages, np.array([2.0, 2.0, 0.0, 0.0]), 4) == pytest.approx(-1.0)


def test_clipping_hand_value() -> None:
    logps = np.log(np.array([[1.5]]))
    loss = clipped_surrogate_loss(
        logps,
        np.zeros((1, 1)),
        np.array([1.0]),
        np.ones((1, 1)),
        loss_type="grpo",
        epsilon=0.2,
        max_completion_length=1,
    )
    assert loss == pytest.approx(-1.2)


def test_loss_denominators_differ_by_length() -> None:
    logps = np.zeros((2, 4))
    mask = np.array([[1, 1, 0, 0], [1, 1, 1, 1]], dtype=float)
    advantages = np.array([1.0, 1.0])
    losses = [
        clipped_surrogate_loss(
            logps, logps, advantages, mask, loss_type=kind, epsilon=0.2, max_completion_length=8
        )
        for kind in ("grpo", "bnpo", "dr_grpo")
    ]
    assert losses == pytest.approx([-1.0, -1.0, -6 / 16])


class RecordingReward(FixtureReward):
    """FixtureReward that keeps each total, in the order the trainer scores trajectories."""

    def __init__(self) -> None:
        self.totals: list[float] = []

    def score(self, trajectory: Trajectory, game: GameSpec) -> RewardBreakdown:
        breakdown = super().score(trajectory, game)
        self.totals.append(breakdown.total)
        return breakdown


def tiny_trainer(
    tmp_path: Path, assets: Path, game: GameSpec, **options: Any
) -> tuple[GameGRPOTrainer, Any, RecordingReward, str]:
    torch.set_num_threads(1)
    torch.manual_seed(0)
    run = replace(
        RunConfig(dataset_path="tests/fixtures/animals.json", max_moves=3), max_action_tokens=2
    )
    model, tokenizer = load_training_policy(run, assets, dtype=torch.float32)
    prompt = public_prompt(game)
    scorer = RecordingReward()
    trainer = GameGRPOTrainer(
        games_by_prompt={prompt: game},
        parser=QuestionIDParser(),
        scorer=scorer,
        run=run,
        model=model,
        processing_class=tokenizer,
        args=GRPOConfig(**{**default_trainer_options(str(tmp_path)), **options}),
        train_dataset=Dataset.from_dict({"prompt": [prompt]}),
    )
    trainer.current_gradient_accumulation_steps = 1
    return trainer, model, scorer, prompt


def test_numpy_advantages_match_trl(tmp_path: Path, assets: Path, game: GameSpec) -> None:
    trainer, _, scorer, prompt = tiny_trainer(tmp_path, assets, game)
    batch = trainer._generate_and_score_completions([{"prompt": prompt} for _ in range(4)])
    reference = group_advantages(np.array(scorer.totals), 4, "group")
    assert np.allclose(batch["advantages"].numpy(), reference, atol=1e-5)


@pytest.mark.parametrize(
    ("loss_type", "beta"), [("grpo", 0.0), ("bnpo", 0.0), ("dr_grpo", 0.0), ("grpo", 0.04)]
)
def test_numpy_loss_matches_trl(
    tmp_path: Path, assets: Path, game: GameSpec, loss_type: str, beta: float
) -> None:
    trainer, model, _, prompt = tiny_trainer(tmp_path, assets, game, loss_type=loss_type, beta=beta)
    model.eval()
    batch = trainer._generate_and_score_completions([{"prompt": prompt} for _ in range(4)])
    assert batch["advantages"].abs().sum() > 0, "Equal returns would make the check trivial."
    with torch.no_grad():
        trl_loss = trainer._compute_loss(model, batch).item()
        ids = torch.cat([batch["prompt_ids"], batch["completion_ids"]], dim=1)
        attention = torch.cat([batch["prompt_mask"], batch["completion_mask"]], dim=1)
        logits = model(input_ids=ids, attention_mask=attention).logits.float()
    width = batch["completion_ids"].shape[1]
    logps = logits[:, -width - 1 : -1].log_softmax(-1)
    logps = logps.gather(-1, batch["completion_ids"].unsqueeze(-1)).squeeze(-1).numpy()
    mask = (batch["completion_mask"] * batch["tool_mask"]).numpy().astype(float)
    ref = batch["ref_per_token_logps"].numpy() if beta else None
    reference = clipped_surrogate_loss(
        logps,
        logps,
        batch["advantages"].numpy(),
        mask,
        loss_type=loss_type,
        epsilon=0.2,
        max_completion_length=default_trainer_options(str(tmp_path))["max_completion_length"],
        beta=beta,
        ref_logps=ref,
    )
    assert trl_loss == pytest.approx(reference, abs=1e-5)


# Per-move credit (notebooks/explore/README.md, section 4, "Per-move credit").
GROUP = [np.array([-0.1, 1.0]), np.array([-0.1, -0.1, -0.2])]  # returns 0.9 and -0.4


def test_reward_to_go() -> None:
    assert np.allclose(reward_to_go(np.array([1.0, 2.0, 3.0])), [6.0, 5.0, 3.0])


def test_game_credit_matches_group_advantages() -> None:
    credit = game_credit(GROUP)
    assert np.allclose(credit[0], [0.65, 0.65]) and np.allclose(credit[1], [-0.65] * 3)
    assert np.allclose([c[0] for c in credit], group_advantages(np.array([0.9, -0.4]), 2, "none"))


def test_move_number_credit_drops_games_that_ended() -> None:
    # Move 3 was reached only by game 2, so its baseline is itself: advantage 0.
    credit = move_number_credit(GROUP)
    assert np.allclose(credit[0], [0.65, 0.65]) and np.allclose(credit[1], [-0.65, -0.65, 0.0])


def test_anchor_state_credit_pools_repeats_and_zeroes_singletons() -> None:
    # S0 is shared by both first moves; "A" is reached once; "B" repeats within game 2.
    states = [["S0", "A"], ["S0", "B", "B"]]
    credit = anchor_state_credit(GROUP, states, step_weight=1.0)
    assert np.allclose(credit[0], [1.3, 0.65]) and np.allclose(credit[1], [-1.3, -0.7, -0.6])


def test_anchor_state_credit_with_zero_step_weight_is_game_credit() -> None:
    states = [["S0", "A"], ["S0", "B", "B"]]
    pairs = zip(
        anchor_state_credit(GROUP, states, step_weight=0.0), game_credit(GROUP), strict=True
    )
    for got, want in pairs:
        assert np.allclose(got, want)


def test_anchor_state_credit_needs_one_state_per_move() -> None:
    with pytest.raises(AssertionError):
        anchor_state_credit(GROUP, [["S0"], ["S0", "B", "B"]], step_weight=1.0)
