"""Replaying logged games: each move's candidate set (M2's state) and its transition."""

from dataclasses import asdict
from typing import Any

from contracts import Action, GameSpec, ParseResult, Predicate, Transition
from game_environment.replay import parse_result_from_record, replay_game, trajectory_from_turn_rows


def test_replay_reproduces_the_logged_transitions(per_move_fixture: Any) -> None:
    games, samples, turns = per_move_fixture
    for row in samples:
        rows = turns[row["rollout_id"]]
        game = games[row["game_id"]]
        states, transitions = replay_game(
            game, [parse_result_from_record(r["parse"]) for r in rows]
        )
        assert transitions == [Transition(**r["transition"]) for r in rows]
        assert states[0] == frozenset(game.candidates)
        assert [len(s) for s in states] == [t.surviving_before for t in transitions]


def test_replay_hand_built_game() -> None:
    # A question, its repeat, an unlisted guess id, an unsupported question, then the right guess.
    spec = GameSpec("h", {"A": {"a": True}, "B": {"a": False}, "C": {"a": True}}, "A", 20)
    ask = Predicate("a", True)
    results = [ParseResult("valid", Action(predicate=ask)), ParseResult("valid", Action(predicate=ask)),
               ParseResult("valid", Action(guess_id="Z")), ParseResult("unsupported"),
               ParseResult("valid", Action(guess_id="A"))]  # fmt: skip
    states, transitions = replay_game(spec, results)
    assert states == [frozenset("ABC")] + [frozenset("AC")] * 4
    assert [t.feedback for t in transitions] == ["yes", "repeated", "invalid", "unknown", "correct"]


def test_parse_result_round_trip() -> None:
    for result in (ParseResult("valid", Action(predicate=Predicate("a", True, negated=True))),
                   ParseResult("valid", Action(guess_id="B")), ParseResult("invalid", message="m")):  # fmt: skip
        assert parse_result_from_record(asdict(result)) == result


def test_trajectory_from_turn_rows_keeps_the_logged_transitions(per_move_fixture: Any) -> None:
    _, samples, turns = per_move_fixture
    rows = turns[samples[0]["rollout_id"]]
    trace = trajectory_from_turn_rows(rows)
    assert trace.rollout_id == samples[0]["rollout_id"]
    assert trace.transitions == [Transition(**r["transition"]) for r in rows]
    assert trace.success == samples[0]["success"]


def test_trajectory_from_turn_rows_marks_a_token_limit_ending(per_move_fixture: Any) -> None:
    # play_games ends a game whose last move is not done by the token limit, and says so.
    _, samples, turns = per_move_fixture
    rows = turns[samples[0]["rollout_id"]]
    assert rows[-1]["transition"]["done"] and not rows[1]["transition"]["done"]
    assert trajectory_from_turn_rows(rows).end_reason == rows[-1]["transition"]["end_reason"]
    assert trajectory_from_turn_rows(rows[:2]).end_reason == "token_limit"
