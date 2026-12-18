"""Applying moves through the environment and building log rows (src/web_game/play.py).

The crab game (dev-c16-00003) has these 16 animals, in display order: scorpion, toad, swan,
crab, ... The expected bit counts below are worked out by hand from the animals' answers.
"""

import math
from pathlib import Path

import pytest
from pytest import approx

from contracts import ParseResult
from web_game.play import PlayerMove, outcome, play_actions, player_action, verdict
from web_game.pool import load_pool

POOL = load_pool(Path("webapp/data/dev_c16_pool.json"))
CRAB = POOL.games["dev-c16-00003"]
CRAB_INDEX = 3  # Display index of the crab, the hidden animal.


def h(p: float) -> float:
    """Binary entropy in bits."""
    return 0.0 if p in (0, 1) else -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def q(attribute: str, value: bool | int = True) -> int:
    """The catalog index of one question."""
    return next(
        i for i, p in enumerate(POOL.catalog) if (p.attribute, p.value) == (attribute, value)
    )


def test_crab_game_rows_match_hand_computed_bits() -> None:
    played = play_actions(
        CRAB,
        [
            player_action(PlayerMove(ask=q(a, v)), CRAB, POOL.catalog)
            for a, v in [("hair", True), ("aquatic", True), ("airborne", True), ("legs", 8)]
        ],
        POOL.catalog,
    )
    r = played.rows
    assert [(x.feedback, x.before, x.after) for x in r] == [
        ("no", 16, 10),
        ("yes", 10, 7),
        ("no", 7, 5),
        ("no", 5, 5),
    ]
    assert r[0].expected_bits == approx(h(6 / 16))
    assert r[0].actual_bits == approx(math.log2(16 / 10))
    assert r[1].expected_bits == approx(h(7 / 10))
    assert r[2].expected_bits == approx(h(2 / 7))
    assert r[0].best_bits == approx(1.0)
    assert r[3].best_bits == approx(h(2 / 5))
    assert r[3].ruled_out_no_one and not r[3].repeated
    assert [x.kind for x in r] == ["question"] * 4 and r[0].move == 1 and r[3].move == 4
    assert played.remaining == ("toad", "crab", "seasnake", "frog", "starfish")
    assert not played.done and played.end_reason is None


def test_repeat_uses_a_move_and_is_flagged() -> None:
    played = play_actions(
        CRAB,
        [player_action(PlayerMove(ask=q("hair")), CRAB, POOL.catalog)] * 2,
        POOL.catalog,
    )
    second = played.rows[1]
    assert second.feedback == "repeated" and second.repeated
    assert not second.ruled_out_no_one
    assert (second.before, second.after) == (10, 10)
    assert second.expected_bits == 0 and second.actual_bits == 0
    assert outcome(played) == (False, 2)


def test_twentieth_question_ends_the_game_lost() -> None:
    played = play_actions(
        CRAB,
        [player_action(PlayerMove(ask=i), CRAB, POOL.catalog) for i in range(20)],
        POOL.catalog,
    )
    assert played.done and played.end_reason == "move_limit"
    assert outcome(played) == (False, 20)


def test_right_guess_wins_and_its_row_has_no_best() -> None:
    moves = [PlayerMove(ask=q("hair")), PlayerMove(ask=q("aquatic")), PlayerMove(ask=q("airborne"))]
    played = play_actions(
        CRAB,
        [player_action(m, CRAB, POOL.catalog) for m in [*moves, PlayerMove(guess=CRAB_INDEX)]],
        POOL.catalog,
    )
    last = played.rows[-1]
    assert last.kind == "guess" and last.guess == "crab" and last.feedback == "correct"
    assert last.best_bits is None
    assert played.done and played.end_reason == "correct_guess"
    assert outcome(played) == (True, 4)


def test_wrong_guess_loses() -> None:
    played = play_actions(
        CRAB, [player_action(PlayerMove(guess=0), CRAB, POOL.catalog)], POOL.catalog
    )
    assert played.rows[0].guess == "scorpion" and played.rows[0].feedback == "incorrect"
    assert played.end_reason == "wrong_guess" and outcome(played) == (False, 1)


def test_invalid_model_action_is_an_invalid_row() -> None:
    played = play_actions(
        CRAB, [ParseResult("invalid", None, "unreadable")], POOL.catalog, texts=["Qx"]
    )
    row = played.rows[0]
    assert row.kind == "invalid" and row.feedback == "invalid"
    assert row.best_bits is None and row.text == "Qx"
    assert (row.before, row.after) == (16, 16) and row.question is None


def test_actions_after_the_end_are_refused() -> None:
    guess = player_action(PlayerMove(guess=CRAB_INDEX), CRAB, POOL.catalog)
    ask = player_action(PlayerMove(ask=0), CRAB, POOL.catalog)
    with pytest.raises(ValueError, match="after the game ended"):
        play_actions(CRAB, [guess, ask], POOL.catalog)
    with pytest.raises(ValueError, match="at most 20 moves"):
        play_actions(CRAB, [ask] * 21, POOL.catalog)


@pytest.mark.parametrize("fields", [{}, {"ask": 1, "guess": 1}], ids=["neither", "both"])
def test_player_move_needs_exactly_one_field(fields: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        PlayerMove(**fields)


@pytest.mark.parametrize(
    "move",
    [PlayerMove(ask=21), PlayerMove(ask=-1), PlayerMove(guess=16), PlayerMove(guess=-1)],
    ids=["ask-21", "ask-minus-1", "guess-16", "guess-minus-1"],
)
def test_player_action_refuses_out_of_range_indices(move: PlayerMove) -> None:
    with pytest.raises(ValueError, match="out of range"):
        player_action(move, CRAB, POOL.catalog)


@pytest.mark.parametrize(
    "player,opponent,want",
    [
        ((True, 6), (True, 8), "player"),
        ((True, 8), (True, 6), "opponent"),
        ((True, 5), (True, 5), "tie"),
        ((True, 20), (False, 21), "player"),
        ((False, 3), (True, 9), "opponent"),
        ((False, 2), (False, 21), "tie"),
    ],
)
def test_verdict(player: tuple[bool, int], opponent: tuple[bool, int], want: str) -> None:
    assert verdict(player, opponent) == want
