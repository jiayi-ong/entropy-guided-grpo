"""E12's pre-screen: keep the games that lost at least once in their plays."""

import pytest

from contracts import GameSpec, Trajectory, Transition
from rl_pipeline.prescreen import select_games_with_a_loss


def played(game_id: str, success: bool) -> Trajectory:
    """A one-move game that ended with a correct or a wrong guess."""
    step = Transition(
        turn_index=0, feedback="correct" if success else "wrong", surviving_before=2,
        surviving_after=1, information_eligible=False, done=True, success=success,
        end_reason="correct_guess" if success else "wrong_guess", entropy_before=1.0,
        entropy_after=0.0, expected_information_gain=0.0,
    )  # fmt: skip
    return Trajectory(game_id=game_id, group_id=game_id, rollout_id=game_id, transitions=[step])


def test_keeps_games_with_at_least_one_loss_in_order() -> None:
    games = [GameSpec(f"g{i}", {"A": {}, "B": {}}, "A") for i in range(4)]
    outcomes = {
        "g0": [True] * 4,
        "g1": [True, False, True, True],
        "g2": [False] * 4,
        "g3": [True] * 4,
    }
    traces = [played(game.game_id, won) for game in games for won in outcomes[game.game_id]]
    kept, rows = select_games_with_a_loss(games, traces, plays=4)
    assert [game.game_id for game in kept] == ["g1", "g2"]
    assert [row["wins"] for row in rows] == [4, 3, 0, 4]
    assert [row["selected"] for row in rows] == [False, True, True, False]


def test_rejects_plays_that_are_not_game_by_game() -> None:
    games = [GameSpec(f"g{i}", {"A": {}, "B": {}}, "A") for i in range(2)]
    traces = [played("g0", True), played("g1", True), played("g0", True), played("g1", True)]
    with pytest.raises(AssertionError, match="game by game"):
        select_games_with_a_loss(games, traces, plays=2)
    with pytest.raises(AssertionError, match="all of its plays"):
        select_games_with_a_loss(games, traces[:3], plays=2)
