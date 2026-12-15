"""Replay files: the opponents' pre-recorded games (src/web_game/replay_files.py)."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pytest import approx

from contracts import Action, ParseResult, Predicate
from web_game.play import PlayerMove, player_action
from web_game.pool import load_pool
from web_game.replay_files import (
    Replay,
    load_replay,
    parse_from_dict,
    parse_to_dict,
    replay_summary,
)

POOL = load_pool(Path("webapp/data/dev_c16_pool.json"))
GREEDY = Path("results/web-replays/greedy-dev-c16.json")
CRAB_ID = "dev-c16-00003"


def write_changed(tmp_path: Path, change: Callable[[dict[str, Any]], None]) -> Path:
    """Copy the greedy replay with one change applied to its JSON."""
    data = json.loads(GREEDY.read_text(encoding="utf-8"))
    change(data)
    path = tmp_path / "replay.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_greedy_replay_reproduces_the_recorded_dev_result() -> None:
    replay = load_replay(GREEDY, POOL)
    summary = replay_summary(replay, POOL, list(POOL.games))
    assert summary["games"] == 200 and summary["wins"] == 200
    assert summary["mean_M"] == approx(5.03, abs=0.005)
    assert summary["repeats"] == 0 and summary["invalid"] == 0
    assert replay.opponent_id == "greedy" and replay.provenance["seed"] == 0


@pytest.mark.parametrize(
    "result",
    [
        ParseResult("valid", Action(predicate=Predicate("legs", 4))),
        ParseResult("valid", Action(guess_id="crab")),
        ParseResult("invalid", None, "The guess ID is not listed."),
    ],
    ids=["question", "guess", "invalid"],
)
def test_parse_round_trip(result: ParseResult) -> None:
    assert parse_from_dict(json.loads(json.dumps(parse_to_dict(result)))) == result


def test_summary_counts_repeats_invalid_moves_and_move_limit_losses() -> None:
    crab = POOL.games[CRAB_ID]
    ask_hair = player_action(PlayerMove(ask=0), crab, POOL.catalog)
    won = [
        ask_hair,
        ask_hair,
        ParseResult("invalid", None, "x"),
        ParseResult("valid", Action(guess_id="crab")),
    ]
    lost = [player_action(PlayerMove(ask=i), crab, POOL.catalog) for i in range(20)]
    replay = Replay(
        "test",
        {},
        {CRAB_ID: won, "dev-c16-00000": lost},
        {CRAB_ID: [None] * 4, "dev-c16-00000": [None] * 20},
    )
    summary = replay_summary(replay, POOL, [CRAB_ID, "dev-c16-00000"])
    # Won in 4 moves; lost on the move limit, charged 20 + 1 = 21.
    assert summary == {
        "games": 2,
        "wins": 1,
        "mean_M": approx((4 + 21) / 2),
        "repeats": 1,
        "invalid": 1,
        "move_limit": 1,
    }


def test_load_replay_rejects_tampered_feedback(tmp_path: Path) -> None:
    def flip(data: dict[str, Any]) -> None:
        feedback = data["games"][CRAB_ID]["feedback"]
        feedback[0] = "no" if feedback[0] == "yes" else "yes"

    with pytest.raises(ValueError, match=CRAB_ID):
        load_replay(write_changed(tmp_path, flip), POOL)


def test_load_replay_rejects_a_missing_game(tmp_path: Path) -> None:
    def drop(data: dict[str, Any]) -> None:
        del data["games"][CRAB_ID]

    with pytest.raises(ValueError, match=CRAB_ID):
        load_replay(write_changed(tmp_path, drop), POOL)


def test_load_replay_rejects_an_unfinished_game(tmp_path: Path) -> None:
    def cut(data: dict[str, Any]) -> None:
        game = data["games"][CRAB_ID]
        for key in ("parses", "texts", "feedback"):
            game[key] = game[key][:1]
        game["end_reason"], game["moves_used"] = None, 1

    with pytest.raises(ValueError, match=f"{CRAB_ID}.*does not end"):
        load_replay(write_changed(tmp_path, cut), POOL)


def test_load_replay_rejects_another_format(tmp_path: Path) -> None:
    def rename(data: dict[str, Any]) -> None:
        data["format"] = "web-replay-v0"

    with pytest.raises(ValueError, match="web-replay-v1"):
        load_replay(write_changed(tmp_path, rename), POOL)
