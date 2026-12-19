"""The abstract's arm returns (T, B, I, U) and the S-arm shuffle (spec §5.1)."""

import math
from typing import Any

import pytest

from contracts import GameSpec, RewardBreakdown, Scalar, Trajectory, Transition
from game_environment.replay import trajectory_from_turn_rows
from reward_design.rewards import (
    ConstantReward,
    InformationReward,
    SpeedReward,
    SuccessReward,
    failure_penalized_moves,
    shuffle_information,
)

LAMBDA = 0.2
DELTA = 0.95
C = 0.02
MAX_MOVES = 20


def transition(
    before: int, after: int, *, eligible: bool, done: bool = False, success: bool = False
) -> Transition:
    """One move; entropies are log2 of the surviving counts, as in the environment."""
    return Transition(
        0,
        "x",
        before,
        after,
        eligible,
        done,
        success,
        None,
        math.log2(before),
        math.log2(after),
        0.0,
    )


def game(candidates: int) -> GameSpec:
    rows: dict[str, dict[str, Scalar]] = {f"A{i}": {"a": bool(i % 2)} for i in range(candidates)}
    return GameSpec("g", rows, "A0", MAX_MOVES)


def scores(transitions: list[Transition], candidates: int = 8) -> dict[str, RewardBreakdown]:
    trajectory = Trajectory("g", "g", "r", transitions=transitions)
    spec = game(candidates)
    return {
        "T": SuccessReward().score(trajectory, spec),
        "B": SpeedReward(move_cost=C).score(trajectory, spec),
        "I": InformationReward(move_cost=C, weight=LAMBDA, discount=DELTA).score(trajectory, spec),
        "U": InformationReward(move_cost=C, weight=LAMBDA, discount=1.0).score(trajectory, spec),
    }


def win_after(questions: list[Transition]) -> list[Transition]:
    last = questions[-1].surviving_after if questions else 8
    return [*questions, transition(last, last, eligible=False, done=True, success=True)]


def test_all_arms_share_component_names() -> None:
    names = {name: set(score.components) for name, score in scores(win_after([])).items()}
    assert all(found == {"success", "move_cost", "information"} for found in names.values())


def test_balanced_win() -> None:
    result = scores(win_after([transition(8, 4, eligible=True), transition(4, 2, eligible=True),
                               transition(2, 1, eligible=True)]))  # fmt: skip
    assert result["I"].components["information"] == pytest.approx(
        LAMBDA * (1 + DELTA + DELTA**2) / 3
    )
    assert result["U"].components["information"] == pytest.approx(LAMBDA)
    assert result["B"].total == pytest.approx(1 - 4 * C)
    assert result["T"].total == 1.0


def test_lucky_one_versus_rest() -> None:
    result = scores(win_after([transition(8, 1, eligible=True)]))
    assert result["I"].components["information"] == pytest.approx(LAMBDA)
    assert result["U"].components["information"] == pytest.approx(LAMBDA)
    assert result["B"].total == pytest.approx(1 - 2 * C)


def test_wasted_moves_never_earn_bonus() -> None:
    wasted = [transition(8, 8, eligible=False) for _ in range(3)]
    result = scores(win_after(wasted))
    assert result["I"].components["information"] == 0.0
    assert result["U"].components["information"] == 0.0


def test_later_moves_are_discounted_by_their_actual_index() -> None:
    late = scores(win_after([transition(8, 8, eligible=False), transition(8, 4, eligible=True)]))
    assert late["I"].components["information"] == pytest.approx(LAMBDA * DELTA * 1 / 3)


def test_loss_is_charged_max_moves_plus_one() -> None:
    lost = [transition(8, 4, eligible=True), transition(4, 4, eligible=False, done=True)]
    trajectory = Trajectory("g", "g", "r", transitions=lost)
    assert failure_penalized_moves(trajectory, MAX_MOVES) == 21
    result = scores(lost)
    assert result["B"].components["move_cost"] == pytest.approx(-21 * C)
    assert result["T"].total == 0.0


@pytest.mark.parametrize("move_cost", [0.005, 0.01, 0.02, 0.04])
def test_every_win_beats_every_loss_on_the_grid(move_cost: float) -> None:
    worst_win = 1 - move_cost * MAX_MOVES
    best_loss = -move_cost * (MAX_MOVES + 1) + LAMBDA
    assert worst_win > best_loss


def test_information_reward_rejects_bad_discount() -> None:
    with pytest.raises(ValueError, match="discount"):
        InformationReward(move_cost=C, weight=LAMBDA, discount=0.0)


def test_constant_reward_is_constant() -> None:
    assert ConstantReward(0.5).score(Trajectory("g", "g", "r"), game(8)).total == 0.5


def test_constant_reward_puts_its_return_on_the_last_move() -> None:
    # The trainer reads per-move rewards for its credit log; they must add up to the return.
    trajectory = Trajectory(
        "g",
        "g",
        "r",
        transitions=[transition(8, 4, eligible=True), transition(4, 2, eligible=True)],
    )
    assert ConstantReward(0.5).move_rewards(trajectory, game(8)) == [0.0, 0.5]


def breakdowns(values: list[float]) -> list[RewardBreakdown]:
    return [
        RewardBreakdown({"success": 1.0, "move_cost": -0.1 * i, "information": value})
        for i, value in enumerate(values)
    ]


def test_shuffle_preserves_each_groups_multiset_and_other_terms() -> None:
    original = breakdowns([0.1, 0.5, 0.2, 0.7])
    groups = ["a", "b", "a", "b"]
    shuffled = shuffle_information(original, groups, seed=3)
    for group in ("a", "b"):
        pairs = zip(original, shuffled, groups, strict=True)
        members = [(old, new) for old, new, g in pairs if g == group]
        before = sorted(old.components["information"] for old, _ in members)
        after = sorted(new.components["information"] for _, new in members)
        assert before == after
    for old, new in zip(original, shuffled, strict=True):
        assert old.components["move_cost"] == new.components["move_cost"]
        assert old.components["success"] == new.components["success"]


def test_shuffle_is_deterministic_per_seed() -> None:
    original = breakdowns([0.1, 0.2, 0.3, 0.4])
    first = shuffle_information(original, ["g"] * 4, seed=7)
    second = shuffle_information(original, ["g"] * 4, seed=7)
    assert [r.components for r in first] == [r.components for r in second]


def test_shuffle_is_uniform_not_a_derangement() -> None:
    original = breakdowns([0.1, 0.2, 0.3, 0.4])
    fixed = 0
    seeds = 4000
    for seed in range(seeds):
        shuffled = shuffle_information(original, ["g"] * 4, seed=seed)
        fixed += sum(
            new.components["information"] == old.components["information"]
            for old, new in zip(original, shuffled, strict=True)
        )
    assert fixed / (4 * seeds) == pytest.approx(0.25, abs=0.03)


# Per-move rewards (notebooks/experiments/README.md, section 4, "Per-move credit").


def test_move_rewards_win_after_a_repeat() -> None:
    moves = [transition(8, 4, eligible=True), transition(4, 4, eligible=False),
             transition(4, 4, eligible=False, done=True, success=True)]  # fmt: skip
    trajectory, spec = Trajectory("g", "g", "r", transitions=moves), game(8)
    assert SpeedReward(move_cost=C).move_rewards(trajectory, spec) == pytest.approx(
        [-0.02, -0.02, 0.98]
    )
    info = InformationReward(move_cost=C, weight=LAMBDA, discount=DELTA)
    assert info.move_rewards(trajectory, spec) == pytest.approx([-0.02 + 0.2 / 3, -0.02, 0.98])
    assert SuccessReward().move_rewards(trajectory, spec) == [0.0, 0.0, 1.0]


def test_move_rewards_discount_by_the_actual_move_number() -> None:
    # A repeat at move 1 delays the question's bonus to move 2: lambda * delta^1 * 1 / 3.
    moves = [transition(8, 8, eligible=False), transition(8, 4, eligible=True),
             transition(4, 4, eligible=False, done=True, success=True)]  # fmt: skip
    rewards = InformationReward(move_cost=C, weight=LAMBDA, discount=DELTA).move_rewards(
        Trajectory("g", "g", "r", transitions=moves), game(8)
    )
    assert rewards[1] == pytest.approx(-0.02 + 0.2 * 0.95 / 3)


@pytest.mark.parametrize("ending", ["wrong_guess", "move_limit", "token_limit"])
def test_move_rewards_charge_losses_not_ended_by_a_guess(ending: str) -> None:
    # Every loss costs 21 moves in total; the rest of the charge lands on the last move.
    played = {"wrong_guess": 2, "move_limit": MAX_MOVES, "token_limit": 3}[ending]
    moves = [transition(8, 8, eligible=False) for _ in range(played - 1)]
    moves.append(transition(8, 8, eligible=False, done=ending != "token_limit"))
    rewards = SpeedReward(move_cost=C).move_rewards(
        Trajectory("g", "g", "r", transitions=moves), game(8)
    )
    assert rewards[:-1] == pytest.approx([-C] * (played - 1))
    assert rewards[-1] == pytest.approx(-C - C * (MAX_MOVES + 1 - played))
    assert sum(rewards) == pytest.approx(-C * (MAX_MOVES + 1))


def test_move_rewards_sum_to_the_return_for_every_arm() -> None:
    cases = [win_after([transition(8, 4, eligible=True), transition(4, 2, eligible=True)]),
             [transition(8, 4, eligible=True), transition(4, 4, eligible=False, done=True)],
             [transition(8, 8, eligible=False)] * MAX_MOVES]  # fmt: skip
    scorers: list[SuccessReward | SpeedReward | InformationReward] = [
        SuccessReward(),
        SpeedReward(move_cost=C),
        InformationReward(move_cost=C, weight=LAMBDA, discount=DELTA),
        InformationReward(move_cost=C, weight=LAMBDA, discount=1.0),
    ]
    for moves in cases:
        trajectory, spec = Trajectory("g", "g", "r", transitions=moves), game(8)
        for scorer in scorers:
            total = scorer.score(trajectory, spec).total
            assert abs(sum(scorer.move_rewards(trajectory, spec)) - total) <= 1e-12


def test_move_rewards_reproduce_e11_returns(per_move_fixture: Any) -> None:
    # E11's first run stored each sample's B and I returns; the per-move rewards must sum to them.
    games, samples, turns = per_move_fixture
    speed = SpeedReward(move_cost=0.01)
    info = InformationReward(move_cost=0.01, weight=0.2, discount=0.95)
    for row in samples:
        trace = trajectory_from_turn_rows(turns[row["rollout_id"]])
        game = games[row["game_id"]]
        assert abs(sum(speed.move_rewards(trace, game)) - row["returns"]["B"]) <= 1e-9
        assert abs(sum(info.move_rewards(trace, game)) - row["returns"]["I"]) <= 1e-9
