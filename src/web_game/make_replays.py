"""Make the opponents' replay files, offline. The deployed server never imports this module."""

import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from baselines_sft.controllers import GreedyController, play_controller_game
from contracts import ParseResult
from visualization.rollout_tables import model_moves, read_jsonl
from web_game.pool import GamePool
from web_game.replay_files import Replay, parse_from_dict, replay_record, replay_summary

# E3's evaluation of the SFT model (adapter 3440aa4) on the first 128 dev games, with the
# candidate hint and greedy decoding: results/experiments/iteration-2-candidate-hint/
# E3-20261209T060547Z-3440aa4-pilot/decision.md. Its 4 losses were wrong guesses, so the
# "5 games run to the 20-move limit" there are games won with a guess on move 20.
E3_GAMES = 128
E3_SFT = {
    "wins": 124,
    "mean_M": 8.73,
    "repeats": 44,
    "games_with_repeats": 13,
    "move_limit": 0,
    "games_at_limit": 5,
}
# E3 reports mean M to two decimals.
MEAN_M_TOLERANCE = 0.005


def git_commit() -> str:
    """The current commit, recorded so a replay can be traced to the code that made it."""
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def greedy_replay_record(pool: GamePool, *, seed: int = 0) -> dict[str, Any]:
    """Play the greedy algorithm on every pool game and build its replay record.

    The greedy algorithm asks the question whose answer splits the animals still possible
    closest to half, and guesses only when one animal is left (decision D4, guess_at=1). It
    is the controller the SFT model was trained to imitate.

    Args:
        pool: The pool.
        seed: The controller's base seed (it breaks ties between equally good questions).

    Returns:
        The replay record, with the opponent ID "greedy".
    """
    controller = GreedyController(pool.catalog, seed)
    actions: dict[str, list[ParseResult]] = {}
    for game_id, game in pool.games.items():
        played = play_controller_game(controller, game)
        actions[game_id] = [ParseResult("valid", action) for action in played.actions]
    first = next(iter(pool.games.values()))
    provenance = {
        "opponent": "greedy",
        "controller": "GreedyController",
        "seed": seed,
        "guess_rule": "D4",
        "split": "dev",
        "candidate_count": len(first.candidates),
        "manifests_sha256": pool.manifests_sha256,
        "git_commit": git_commit(),
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    texts: dict[str, list[str | None]] = {gid: [None] * len(a) for gid, a in actions.items()}
    return replay_record("greedy", provenance, pool, actions, texts)


def model_replay_record(
    turn_log: Path, opponent_id: str, provenance: dict[str, Any], pool: GamePool
) -> dict[str, Any]:
    """Build a model's replay record from the turn log play_eval_games wrote.

    The log's own environment transitions are compared with the record's re-played
    feedback, so a replay is refused if the environment that played it on Colab answered
    differently from the one the server uses.

    Args:
        turn_log: The eval_turns.jsonl file of one play_eval_games run over the pool.
        opponent_id: The opponent's ID in the site config.
        provenance: How the games were made (see notebooks/08_web_replays.ipynb).
        pool: The pool; the log must hold exactly its games.

    Returns:
        The replay record.

    Raises:
        ValueError: If the games differ from the pool's or a game's answers differ.
    """
    records: dict[str, list[dict[str, Any]]] = {}
    for record in read_jsonl(turn_log):
        if "event" not in record:
            records.setdefault(record["game_id"], []).append(record)
    moves = {game_id: model_moves(game_records) for game_id, game_records in records.items()}
    actions = {gid: [parse_from_dict(m["parse"]) for m in ms] for gid, ms in moves.items()}
    texts: dict[str, list[str | None]] = {gid: [m["text"] for m in ms] for gid, ms in moves.items()}
    replay = replay_record(opponent_id, provenance, pool, actions, texts)
    for game_id, game_moves in moves.items():
        logged = [m["transition"]["feedback"] for m in game_moves]
        logged_end = game_moves[-1]["transition"]["end_reason"]
        saved = replay["games"][game_id]
        if (logged, logged_end) != (saved["feedback"], saved["end_reason"]):
            raise ValueError(f"Game {game_id}: the log's answers differ from the re-played game.")
    return replay


def e3_differences(replay: Replay, pool: GamePool) -> dict[str, tuple[float, float]]:
    """Compare a replay's first 128 games with E3's recorded SFT model numbers.

    Args:
        replay: The replay to check.
        pool: The pool, in manifest order (E3 played the first 128 dev games in that order).

    Returns:
        For each number that differs: (observed, E3's). Empty when all agree.
    """
    summary = replay_summary(replay, pool, list(pool.games)[:E3_GAMES])
    differences: dict[str, tuple[float, float]] = {}
    for key, expected in E3_SFT.items():
        tolerance = MEAN_M_TOLERANCE if key == "mean_M" else 0
        if abs(summary[key] - expected) > tolerance:
            differences[key] = (summary[key], expected)
    return differences
