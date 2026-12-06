"""The abstract's arm returns (T, B, I, U) and the S-arm shuffle (spec §5.1)."""

import math

import pytest

from contracts import GameSpec, RewardBreakdown, Scalar, Trajectory, Transition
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
