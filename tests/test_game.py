"""Check the game rules and the public/private boundary with exact traces."""

import pytest

from contracts import Action, GameSpec, ParseResult, Predicate, Trajectory
from game_environment.environment import TableGameEnvironment
from parser.deterministic import QuestionIDParser
from reward_design.rewards import TaskReward
from rl_pipeline.rollout import public_prompt


def test_five_questions_then_explicit_guess(game: GameSpec) -> None:
    env = TableGameEnvironment()
    observation = env.reset(game)
    parser = QuestionIDParser()
    counts = []
    trace = Trajectory(game.game_id, "group", "rollout")
    for action in ["Q0", "Q1", "Q2", "Q3", "Q4", "G31"]:
        parsed = parser.parse_batch([action], [observation])[0]
        result = env.step(parsed)
        observation = result.observation
        trace.transitions.append(result.transition)
        counts.append(result.transition.surviving_after)
    assert counts == [16, 8, 4, 2, 1, 1]
    assert not trace.transitions[-2].done
    assert trace.success
    assert TaskReward().score(trace, game).total == 1 - 0.02 * 6
    assert not hasattr(observation, "target_id")
    # By default the surviving candidates stay private.
    assert observation.remaining is None


def test_repeat_unknown_and_invalid_consume_moves(game: GameSpec) -> None:
    env = TableGameEnvironment()
    observation = env.reset(game)
    parser = QuestionIDParser()
    feedback = []
    for number, action in enumerate(["Q0", "Q0", "Q99", "bad", "G99", "Q0"], start=1):
        result = env.step(parser.parse_batch([action], [observation])[0])
        observation = result.observation
        feedback.append(result.transition.feedback)
        assert result.transition.turn_index == number
        assert result.transition.information_eligible == (number == 1)
    # A repeat gets no answer and filters nothing.
    assert feedback == ["yes", "repeated", "unknown", "invalid", "invalid", "repeated"]
    assert result.transition.surviving_before == result.transition.surviving_after == 16
    assert result.transition.done and not result.transition.success
    assert result.transition.end_reason == "move_limit"


def test_wrong_guess_ends_the_game_as_a_loss(game: GameSpec) -> None:
    env = TableGameEnvironment()
    observation = env.reset(game)
    result = env.step(QuestionIDParser().parse_batch(["G0"], [observation])[0])
    trace = Trajectory(game.game_id, "group", "rollout", transitions=[result.transition])
    assert result.transition.feedback == "incorrect"
    assert result.transition.done and not result.transition.success
    assert result.transition.end_reason == "wrong_guess"
    assert TaskReward().score(trace, game).total == -0.02 * game.max_moves
    with pytest.raises(RuntimeError, match="Reset"):
        env.step(ParseResult("valid", Action(guess_id="animal-31")))


def test_negated_question_counts_as_a_repeat(game: GameSpec) -> None:
    env = TableGameEnvironment()
    env.reset(game)
    column = next(iter(next(iter(game.candidates.values()))))
    first = env.step(ParseResult("valid", Action(Predicate(column, True))))
    second = env.step(ParseResult("valid", Action(Predicate(column, True, negated=True))))
    assert first.transition.information_eligible
    assert second.transition.feedback == "repeated"
    assert second.transition.expected_information_gain == 0.0


def test_failure_charge_does_not_reward_abandonment(game: GameSpec) -> None:
    trace = Trajectory(game.game_id, "group", "rollout", end_reason="token_limit")
    assert TaskReward().score(trace, game).total == -0.02 * game.max_moves


def test_hidden_target_does_not_change_public_prompt(game: GameSpec) -> None:
    alternative = GameSpec(game.game_id, game.candidates, "animal-00", game.max_moves)
    assert public_prompt(game) == public_prompt(alternative)


def test_failed_parser_is_not_a_game_failure(game: GameSpec) -> None:
    env = TableGameEnvironment()
    env.reset(game)
    with pytest.raises(RuntimeError, match="not a game action"):
        env.step(ParseResult("failed"))
    assert env.step(ParseResult("valid", Action(guess_id="animal-31"))).transition.turn_index == 1


def test_show_remaining_lists_the_survivors_in_table_order(game: GameSpec) -> None:
    # The fixture's attributes are the bits of the row number (attribute_0 is the 16s bit),
    # and the target animal-31 has every attribute true, so each yes halves the rows.
    env = TableGameEnvironment(show_remaining=True)
    observation = env.reset(game)
    assert observation.remaining == tuple(game.candidates)
    parser = QuestionIDParser()
    shown = []
    for action in ["Q0", "Q1", "Q2", "Q3", "Q4"]:
        observation = env.step(parser.parse_batch([action], [observation])[0]).observation
        shown.append(observation.remaining)
    assert shown == [
        tuple(f"animal-{i:02d}" for i in range(16, 32)),
        tuple(f"animal-{i:02d}" for i in range(24, 32)),
        ("animal-28", "animal-29", "animal-30", "animal-31"),
        ("animal-30", "animal-31"),
        ("animal-31",),
    ]


def test_show_remaining_is_unchanged_by_repeats_and_invalid_actions(game: GameSpec) -> None:
    env = TableGameEnvironment(show_remaining=True)
    observation = env.reset(game)
    parser = QuestionIDParser()
    shown = []
    for action in ["Q0", "Q0", "bad", "G99"]:
        observation = env.step(parser.parse_batch([action], [observation])[0]).observation
        shown.append(observation.remaining)
    assert shown == [tuple(f"animal-{i:02d}" for i in range(16, 32))] * 4


def test_shown_survivors_depend_only_on_the_public_answers(game: GameSpec) -> None:
    # animal-30 differs from the target animal-31 only in attribute_4 (question Q4), so the
    # two games answer Q0..Q3 identically and must show identical observations.
    other = GameSpec(game.game_id, game.candidates, "animal-30", game.max_moves)
    parser = QuestionIDParser()
    observations = []
    for spec in (game, other):
        env = TableGameEnvironment(show_remaining=True)
        observation = env.reset(spec)
        for action in ["Q0", "Q1", "Q2", "Q3"]:
            observation = env.step(parser.parse_batch([action], [observation])[0]).observation
        observations.append(observation)
    assert observations[0] == observations[1]
    assert observations[0].remaining == ("animal-30", "animal-31")
