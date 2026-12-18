"""Replay files: an opponent's recorded game for every pool game.

The opponents never play live. Greedy decoding and the greedy algorithm are both
deterministic, so each opponent's games are played once, offline, and saved here. The server
reads them back with load_replay, which re-plays every game through the environment and
refuses the file if any recorded answer or ending differs. So a stale or edited file fails at
start-up instead of showing a log that the rules do not produce.

This module uses only the standard library and the game modules, because the deployed server
imports it.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from contracts import Action, ParseResult, Predicate
from web_game.play import outcome, play_actions
from web_game.pool import GamePool

REPLAY_FORMAT = "web-replay-v1"


@dataclass(frozen=True)
class Replay:
    """One opponent's games, checked against the pool."""

    opponent_id: str
    provenance: dict[str, Any]  # How the games were made; see make_replays.py.
    actions: dict[str, list[ParseResult]]  # Game ID to the actions, in order.
    texts: dict[str, list[str | None]]  # The model's raw replies, or None.


def parse_to_dict(result: ParseResult) -> dict[str, Any]:
    """Save a parse result's status, action and message. API attempts do not affect play."""
    action = result.action
    saved_action = None
    if action is not None:
        predicate = action.predicate
        saved_action = {
            "predicate": None
            if predicate is None
            else {
                "attribute": predicate.attribute,
                "value": predicate.value,
                "operator": predicate.operator,
                "negated": predicate.negated,
            },
            "guess_id": action.guess_id,
        }
    return {"status": result.status, "action": saved_action, "message": result.message}


def parse_from_dict(data: dict[str, Any]) -> ParseResult:
    """Rebuild a parse result saved by parse_to_dict or by the training turn logs.

    The same as visualization.rollout_tables.parse_result_from_dict, repeated here because
    that module imports pandas, which the deployed server does not install.
    """
    saved_action = data["action"]
    if saved_action is None:
        return ParseResult(data["status"], None, data["message"])
    saved_predicate = saved_action["predicate"]
    predicate = None if saved_predicate is None else Predicate(**saved_predicate)
    return ParseResult(data["status"], Action(predicate, saved_action["guess_id"]), data["message"])


def replay_record(
    opponent_id: str,
    provenance: dict[str, Any],
    pool: GamePool,
    actions: dict[str, list[ParseResult]],
    texts: dict[str, list[str | None]],
) -> dict[str, Any]:
    """Build a replay file's JSON: the actions, plus the feedback and ending they produce.

    Args:
        opponent_id: The opponent's ID in the site config.
        provenance: How the games were made.
        pool: The pool; every pool game must have actions.
        actions: Game ID to the actions, in order.
        texts: Game ID to the raw replies, one per action.

    Returns:
        The JSON object to save.

    Raises:
        ValueError: If the game IDs differ from the pool's.
    """
    check_game_ids(set(actions), pool)
    games: dict[str, Any] = {}
    for game_id, game in pool.games.items():
        played = play_actions(game, actions[game_id], pool.catalog, texts[game_id])
        games[game_id] = {
            "parses": [parse_to_dict(result) for result in actions[game_id]],
            "texts": texts[game_id],
            "feedback": [row.feedback for row in played.rows],
            "end_reason": played.end_reason,
            "moves_used": len(played.rows),
        }
    return {
        "format": REPLAY_FORMAT,
        "opponent_id": opponent_id,
        "provenance": provenance,
        "games": games,
    }


def check_game_ids(game_ids: set[str], pool: GamePool) -> None:
    """Raise ValueError naming the games missing from, or not in, the pool."""
    missing = sorted(set(pool.games) - game_ids)
    extra = sorted(game_ids - set(pool.games))
    if missing or extra:
        raise ValueError(f"Replay games differ from the pool: missing {missing}, extra {extra}.")


def load_replay(path: Path, pool: GamePool) -> Replay:
    """Load a replay file and re-play every game to check it.

    Args:
        path: A file written from replay_record.
        pool: The pool the replay must cover.

    Returns:
        The replay.

    Raises:
        ValueError: If the format or the game set differs, or a game's re-played feedback,
            ending or length differs from the file, or a game does not end.
    """
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if data.get("format") != REPLAY_FORMAT:
        raise ValueError(f"{path} is not a {REPLAY_FORMAT} file.")
    check_game_ids(set(data["games"]), pool)
    actions: dict[str, list[ParseResult]] = {}
    texts: dict[str, list[str | None]] = {}
    for game_id, saved in data["games"].items():
        actions[game_id] = [parse_from_dict(parse) for parse in saved["parses"]]
        texts[game_id] = list(saved["texts"])
        played = play_actions(pool.games[game_id], actions[game_id], pool.catalog, texts[game_id])
        if not played.done:
            raise ValueError(f"Game {game_id} in {path} does not end.")
        recorded = (saved["feedback"], saved["end_reason"], saved["moves_used"])
        replayed = ([row.feedback for row in played.rows], played.end_reason, len(played.rows))
        if recorded != replayed:
            raise ValueError(f"Game {game_id} in {path} re-plays differently from its record.")
    return Replay(data["opponent_id"], data["provenance"], actions, texts)


def replay_summary(replay: Replay, pool: GamePool, game_ids: Sequence[str]) -> dict[str, float]:
    """Summarize some of a replay's games, in the experiments' terms.

    M is the moves used on a win and max_moves + 1 on a loss, so every loss ranks below every
    win (the work plan's failure-penalized move count).

    Args:
        replay: The replay.
        pool: The pool, for the games.
        game_ids: The games to summarize.

    Returns:
        games, wins, mean_M, repeats (repeated questions), games_with_repeats, invalid
        (unreadable moves), move_limit (games lost by running out of moves) and
        games_at_limit (games that used every move, won on the last move or lost).
    """
    wins = 0
    total_m = 0
    repeats = 0
    games_with_repeats = 0
    invalid = 0
    move_limit = 0
    games_at_limit = 0
    for game_id in game_ids:
        game = pool.games[game_id]
        played = play_actions(game, replay.actions[game_id], pool.catalog, replay.texts[game_id])
        won, moves = outcome(played)
        wins += won
        total_m += moves if won else game.max_moves + 1
        game_repeats = sum(row.repeated for row in played.rows)
        repeats += game_repeats
        games_with_repeats += game_repeats > 0
        invalid += sum(row.kind == "invalid" for row in played.rows)
        move_limit += played.end_reason == "move_limit"
        games_at_limit += moves == game.max_moves
    return {
        "games": len(game_ids),
        "wins": wins,
        "mean_M": total_m / len(game_ids),
        "repeats": repeats,
        "games_with_repeats": games_with_repeats,
        "invalid": invalid,
        "move_limit": move_limit,
        "games_at_limit": games_at_limit,
    }
