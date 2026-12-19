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
    group_state_sums,
    informative_fraction,
    leave_one_out_advantages,
    move_number_credit,
    pool_rare_states,
    pooled_state_values,
    reward_to_go,
    state_value_credit,
    state_value_sums,
    token_credit,
    window_values,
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


# Per-move credit (notebooks/experiments/README.md, section 4, "Per-move credit").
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


# M4, state-value credit. A game at 2 candidates left asks a question that rules nothing out,
# then one that tells the two apart, then guesses right with 1 left (arm B, c = 0.01).
WORKED = np.array([-0.01, -0.01, 0.99])
WORKED_SIZES = [2, 2, 1]
WORKED_VALUES = {1: 0.99, 2: 0.85}


def test_state_value_credit_worked_example() -> None:
    # The wasted question gets its move cost only; the deciding question gets V(1) - V(2).
    credit = state_value_credit(WORKED, WORKED_SIZES, WORKED_VALUES)
    assert np.allclose(credit, [-0.01, 0.13, 0.0])


def test_state_value_credit_telescopes_to_return_minus_start_value() -> None:
    rewards = np.array([-0.01, 0.05, -0.01, -0.12])
    sizes = [16, 6, 2, 2]
    values = {16: 0.8, 6: 0.85, 2: 0.6}
    credit = state_value_credit(rewards, sizes, values)
    assert credit.sum() == pytest.approx(rewards.sum() - values[16])
    assert credit[-1] == pytest.approx(rewards[-1] - values[2])  # V after the last move is 0
    assert credit[2] == pytest.approx(rewards[2])  # k unchanged: exactly r_t


def test_state_value_credit_with_task_values_adds_the_bonus() -> None:
    # sv_task: arm I's rewards scored with arm B's values give arm B's credit plus the bonus.
    bonus = np.array([0.0, 0.03, 0.0])
    task = state_value_credit(WORKED + bonus, WORKED_SIZES, WORKED_VALUES)
    assert np.allclose(task - state_value_credit(WORKED, WORKED_SIZES, WORKED_VALUES), bonus)


def test_state_value_credit_needs_every_visited_state() -> None:
    with pytest.raises(AssertionError, match="No value"):
        state_value_credit(WORKED, WORKED_SIZES, {2: 0.85})
    with pytest.raises(AssertionError, match="One state size per move"):
        state_value_credit(WORKED, [2, 1], WORKED_VALUES)


def test_state_value_sums_and_leave_one_game_out() -> None:
    sums = state_value_sums(WORKED, WORKED_SIZES)  # reward-to-go 0.97, 0.98, 0.99
    assert sums.keys() == {1, 2}
    assert sums[2][0] == pytest.approx(1.95) and sums[2][1] == 2
    assert sums[1][0] == pytest.approx(0.99) and sums[1][1] == 1
    other = state_value_sums(np.array([-0.01, -0.12]), [2, 2])  # a loss: -0.13, -0.12
    games = [("g1", sums), ("g1", sums), ("g2", other)]
    pooled = pooled_state_values(games, leave_out=None)
    assert pooled[2][0] == pytest.approx((2 * 1.95 - 0.25) / 6) and pooled[2][1] == 6
    kept = pooled_state_values(games, leave_out="g1")  # both samples of g1 are left out
    assert kept.keys() == {2}
    assert kept[2][0] == pytest.approx(-0.125) and kept[2][1] == 2


def _counts(moves: dict[int, int]) -> dict[int, tuple[float, int]]:
    # A game's sums with only the move counts filled in: pooling never reads the values.
    return {k: (0.0, count) for k, count in moves.items()}


def test_pool_rare_states_keeps_well_supported_states_apart() -> None:
    games = [("g1", _counts({16: 5, 2: 5, 1: 5})), ("g2", _counts({16: 5, 2: 5, 1: 5}))]
    assert pool_rare_states(games, min_moves=5, leave_one_out=True) == {16: 16, 2: 2, 1: 1}


def test_pool_rare_states_joins_rare_states_to_the_next_smaller_k() -> None:
    # Left out, k = 15 and 14 each rest on 1 move; pooled with 13 they rest on 4 or more.
    games = [
        ("g1", _counts({16: 5, 15: 1, 13: 2, 2: 5, 1: 5})),
        ("g2", _counts({16: 5, 14: 1, 13: 2, 2: 5, 1: 5})),
        ("g3", _counts({16: 5, 15: 1, 14: 1, 13: 2, 2: 5, 1: 5})),
    ]
    groups = pool_rare_states(games, min_moves=4, leave_one_out=True)
    assert groups == {16: 16, 15: 13, 14: 13, 13: 13, 2: 2, 1: 1}
    # Without leaving a game out, k = 15 and 14 have 2 moves each, enough at min_moves = 2.
    assert pool_rare_states(games, min_moves=2, leave_one_out=False) == {
        16: 16, 15: 15, 14: 14, 13: 13, 2: 2, 1: 1
    }  # fmt: skip


def test_pool_rare_states_fails_when_the_smallest_group_stays_rare() -> None:
    games = [("g1", _counts({16: 5, 1: 1})), ("g2", _counts({16: 5}))]
    with pytest.raises(AssertionError):
        pool_rare_states(games, min_moves=2, leave_one_out=False)


def test_pool_rare_states_can_merge_a_short_last_group_upward() -> None:
    # Training must not crash on a window whose smallest states are rare: the last group joins
    # the group above it, which keeps every value's support at min_moves or more.
    games = [("g1", _counts({16: 5, 1: 1})), ("g2", _counts({16: 5}))]
    groups = pool_rare_states(games, min_moves=2, leave_one_out=False, merge_short_last=True)
    assert groups == {16: 1, 1: 1}


def test_pool_rare_states_still_fails_when_no_group_has_enough_moves() -> None:
    games = [("g1", _counts({16: 1, 1: 1}))]
    with pytest.raises(AssertionError):
        pool_rare_states(games, min_moves=5, leave_one_out=False, merge_short_last=True)


def test_group_state_sums_merges_the_states_of_a_group() -> None:
    sums = {16: (0.8, 1), 15: (0.5, 1), 14: (0.25, 2), 2: (1.9, 2)}
    groups = {16: 16, 15: 13, 14: 13, 13: 13, 2: 2}
    assert group_state_sums(sums, groups) == {16: (0.8, 1), 13: (0.75, 3), 2: (1.9, 2)}
    with pytest.raises(KeyError):
        group_state_sums({7: (0.5, 1)}, groups)  # a state with no group is not dropped silently


# --- M4 in training (E13): per-token credit and the values of a window of recent updates ---


def test_token_credit_gives_each_run_its_move() -> None:
    credit = token_credit(np.array([0.5, -0.2]), [1, 1, 0, 0, 1, 0, 0])
    assert credit.tolist() == [0.5, 0.5, 0.0, 0.0, -0.2, 0.0, 0.0]


def test_token_credit_rejects_a_mismatch() -> None:
    with pytest.raises(AssertionError):
        token_credit(np.array([0.5]), [1, 0, 1])


def test_window_values_leave_the_scored_game_out() -> None:
    window = [
        ("a", {16: (-0.4, 1), 2: (-0.1, 1)}),
        ("b", {16: (-0.2, 1), 2: (0.9, 1)}),
        ("c", {16: (-0.6, 1), 2: (0.7, 1)}),
    ]
    groups, tables = window_values(window, ["a"], min_moves=1)
    assert tables["a"][groups[16]] == pytest.approx((-0.4, 2))  # the mean of b and c only
    assert tables["a"][groups[2]] == pytest.approx((0.8, 2))


def test_window_values_pools_a_state_seen_only_in_the_scored_game() -> None:
    window = [
        ("a", {16: (-0.4, 1), 9: (0.5, 1), 2: (0.3, 1)}),
        ("b", {16: (-0.2, 1), 2: (0.9, 1)}),
        ("c", {16: (-0.6, 1), 2: (0.7, 1)}),
    ]
    groups, tables = window_values(window, ["a"], min_moves=2)
    assert groups[9] == groups[2]  # k = 9 joins the next smaller state
    assert all(moves >= 2 for _, moves in tables["a"].values())


def test_window_values_survive_rare_smallest_states() -> None:
    # Only game a reached k = 1: its group joins the one above instead of stopping training.
    window = [
        ("a", {16: (-0.4, 1), 2: (0.5, 1), 1: (0.9, 1)}),
        ("b", {16: (-0.2, 1), 2: (0.9, 1)}),
        ("c", {16: (-0.6, 1), 2: (0.7, 1)}),
    ]
    groups, tables = window_values(window, ["a"], min_moves=2)
    assert groups[1] == groups[2]
    assert all(moves >= 2 for _, moves in tables["a"].values())
