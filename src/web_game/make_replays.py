"""Make the opponents' replay files, offline. The deployed server never imports this module."""

import subprocess
from datetime import UTC, datetime
from typing import Any

from baselines_sft.controllers import GreedyController, play_controller_game
from contracts import ParseResult
from web_game.pool import GamePool
from web_game.replay_files import replay_record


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
