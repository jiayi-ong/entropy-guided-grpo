"""Replay a logged game to recover what the turn log does not store.

A turn log (`play_games(turn_log=...)`, E11's `sample_turns.jsonl`) keeps each move's parsed
action and its transition, which hold how many candidates survived but not which ones. Per-move
credit with anchor states (M2, notebooks/experiments/README.md, section 4, "Per-move credit") needs
the set itself: the state a move was made from. Replaying the logged actions through the same
environment recovers it exactly, and reproducing the logged transitions checks the replay.
"""

from collections.abc import Sequence
from typing import Any

from contracts import Action, GameSpec, ParseResult, Predicate, Trajectory, Transition
from game_environment.environment import TableGameEnvironment


def parse_result_from_record(record: dict[str, Any]) -> ParseResult:
    """Rebuild a ParseResult from its logged form, `dataclasses.asdict(result)`.

    The parser's attempts are left out (they come back empty): replay needs only the
    status, the action and the message.

    Args:
        record: A turn row's "parse" entry.

    Returns:
        The parse result the environment was stepped with.
    """
    action = record["action"]
    if action is not None:
        predicate = action["predicate"]
        action = Action(
            predicate=None if predicate is None else Predicate(**predicate),
            guess_id=action["guess_id"],
        )
    return ParseResult(
        record["status"], action, record["message"], cache_hit=record.get("cache_hit", False)
    )


def trajectory_from_turn_rows(rows: Sequence[dict[str, Any]]) -> Trajectory:
    """One rollout's turn rows as a Trajectory with its logged transitions.

    The token fields stay empty: the result is meant for scoring (rewards need only the
    transitions), not for gradients. A rollout whose last move is not done was stopped by the
    token limit, so its end reason is "token_limit", as play_games sets it.

    Args:
        rows: The rollout's turn rows, in move order.

    Returns:
        A Trajectory with game, group and rollout ids, transitions and the raw rows as turns.
    """
    assert rows, "A rollout has at least one turn."
    first = rows[0]
    assert all(row["rollout_id"] == first["rollout_id"] for row in rows), "One rollout only."
    assert [row["turn_index"] for row in rows] == list(range(1, len(rows) + 1)), (
        "Turn rows must run 1..m in order."
    )
    transitions = [Transition(**row["transition"]) for row in rows]
    return Trajectory(
        first["game_id"],
        first["group_id"],
        first["rollout_id"],
        turns=list(rows),
        transitions=transitions,
        end_reason=transitions[-1].end_reason if transitions[-1].done else "token_limit",
    )


def replay_game(
    game: GameSpec, results: Sequence[ParseResult]
) -> tuple[list[frozenset[str]], list[Transition]]:
    """Step a fresh environment through logged actions.

    The candidate list shown to the player (show_remaining) changes only observations, not
    the candidate sets or transitions, so the environment's default is used.

    Args:
        game: The game as it was played, with its real move limit (not GameSpec's default).
        results: The parsed actions, in move order.

    Returns:
        The set of candidates still possible before each move, and each move's transition.
    """
    environment = TableGameEnvironment()
    environment.reset(game)
    states: list[frozenset[str]] = []
    transitions: list[Transition] = []
    for result in results:
        states.append(frozenset(environment.remaining))
        transitions.append(environment.step(result).transition)
    return states, transitions
