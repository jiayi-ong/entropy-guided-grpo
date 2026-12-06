"""Greedy evaluation play and per-game summaries, shared by the notebooks and later runs.

Evaluation uses greedy decoding so the same model and game always give the same game;
training always samples. A summary turns one finished game into a flat row: the primary
metric M (moves on a win, max_moves + 1 on a loss), how the game was lost, and how well
the model follows the action protocol (valid IDs, repeats, stopping with EOS).
"""

import math
from pathlib import Path
from typing import Any

from contracts import GameSpec, Predicate, Trajectory
from parser.base import QuestionParser
from rl_pipeline.models import CachedTransformersPolicy
from rl_pipeline.rollout import check_token_limits, play_games
from visualization.rollout_tables import model_moves, replay_survivors


def play_eval_games(
    model: Any,
    tokenizer: Any,
    games: list[GameSpec],
    parser: QuestionParser,
    *,
    catalog: list[Predicate] | None,
    max_action_tokens: int,
    max_context_tokens: int,
    max_completion_tokens: int,
    turn_log: Path,
    batch_size: int,
    label: str,
) -> list[Trajectory]:
    """Play each game once with greedy decoding, batch_size games at a time.

    Args:
        model: The policy model.
        tokenizer: Its tokenizer.
        games: The evaluation games.
        parser: The action parser; give it the same catalog as the prompt.
        catalog: The question catalog shown in the prompt.
        max_action_tokens: As in `play_games`.
        max_context_tokens: As in `play_games`.
        max_completion_tokens: As in `play_games`.
        turn_log: Where turn records are appended.
        batch_size: Games played together; it changes speed and padding only.
        label: Prefix of the group IDs (f"{label}-{game_id}").

    Returns:
        One trajectory per game, in the order of games.

    Raises:
        ValueError: If a token limit is below the worst-case game (check_token_limits).
    """
    check_token_limits(
        games,
        tokenizer,
        max_action_tokens=max_action_tokens,
        max_context_tokens=max_context_tokens,
        max_completion_tokens=max_completion_tokens,
        catalog=catalog,
    )
    # The cached driver is the one training samples with, so evaluation reads each token
    # once and plays exactly as the trainer's driver would with greedy decoding.
    policy = CachedTransformersPolicy(model, tokenizer, greedy=True)
    traces: list[Trajectory] = []
    for start in range(0, len(games), batch_size):
        chunk = games[start : start + batch_size]
        groups = [f"{label}-{game.game_id}" for game in chunk]
        traces += play_games(
            chunk,
            policy,
            parser,
            tokenizer,
            group_ids=groups,
            rollout_ids=[f"{group}-0" for group in groups],
            max_action_tokens=max_action_tokens,
            max_context_tokens=max_context_tokens,
            max_completion_tokens=max_completion_tokens,
            turn_log=turn_log,
            catalog=catalog,
        )
    return traces


def failure_cause(trace: Trajectory, game: GameSpec) -> str | None:
    """Say how a game was lost.

    Returns:
        None for a win; "ruled_out_guess" for a wrong guess of a candidate the earlier
        answers had already eliminated; "early_guess" for a wrong guess of a candidate
        that was still possible while two or more were; otherwise the end reason
        ("move_limit" or "token_limit").
    """
    if trace.success:
        return None
    if trace.end_reason != "wrong_guess":
        return trace.end_reason
    moves = model_moves(trace.turns)
    survivors = [tuple(game.candidates), *replay_survivors(game, moves)]
    guessed = moves[-1]["parse"]["action"]["guess_id"]
    return "early_guess" if guessed in survivors[-2] else "ruled_out_guess"


def game_summary(trace: Trajectory, game: GameSpec, *, eos_token_id: int) -> dict[str, Any]:
    """One row per finished game, for evaluation tables.

    Args:
        trace: The finished game.
        game: Its specification (for the target and move limit).
        eos_token_id: The tokenizer's EOS; an action that ends with it stopped by itself.

    Returns:
        A dict with the keys listed in the plan (Task 9): outcome, M, failure cause,
        protocol counts and rates, mean question EIG, and the per-move list.
    """
    turns = trace.turns
    statuses = [turn["parse"]["status"] for turn in turns]  # type: ignore[index]
    transitions = trace.transitions
    eigs = [t.expected_information_gain for t in transitions if t.information_eligible]
    actual = len(transitions)
    return {
        "game_id": trace.game_id,
        "target_id": game.target_id,
        "success": trace.success,
        "actual_moves": actual,
        "M": actual if trace.success else game.max_moves + 1,
        "end_reason": trace.end_reason,
        "failure_cause": failure_cause(trace, game),
        "n_actions": len(turns),
        "n_valid": statuses.count("valid"),
        "n_repeats": sum(t.feedback == "repeated" for t in transitions),
        "n_invalid": sum(status != "valid" for status in statuses),
        "valid_rate": statuses.count("valid") / len(turns) if turns else math.nan,
        "stop_rate": (
            sum(turn["generated"]["token_ids"][-1:] == [eos_token_id] for turn in turns)  # type: ignore[index]
            / len(turns)
            if turns
            else math.nan
        ),
        "mean_question_eig": sum(eigs) / len(eigs) if eigs else math.nan,
        "moves": [
            {
                "action": text,
                "status": status,
                "before": transition.surviving_before,
                "after": transition.surviving_after,
                "eig": transition.expected_information_gain,
            }
            for text, status, transition in zip(
                trace.action_texts, statuses, transitions, strict=True
            )
        ],
    }
