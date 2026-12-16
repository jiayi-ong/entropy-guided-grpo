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
    show_remaining: bool = False,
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
        show_remaining: Feedback turns list the candidates still possible (as in
            `play_games`). Evaluate with the protocol the policy was trained under.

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
        show_remaining=show_remaining,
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
            show_remaining=show_remaining,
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
        protocol counts and rates, mean question EIG, and the per-move list. It also holds
        the raw numbers behind `play_behavior`: question_share (questions among valid
        actions; NaN without a valid action), guess_row and target_row (G numbers, so
        table rows), guess_survivors (candidates still possible when the guess was made)
        and n_candidates. guess_row and guess_survivors are None if the game did not end
        with a guess. questions_at_two_left counts the new, valid questions asked with
        exactly two candidates left, and zero_eig_at_two_left those of them that could not
        tell the two apart (EIG 0), as E11 counted them; `endgame_behavior` reads both.
    """
    turns = trace.turns
    statuses = [turn["parse"]["status"] for turn in turns]  # type: ignore[index]
    transitions = trace.transitions
    eigs = [t.expected_information_gain for t in transitions if t.information_eligible]
    at_two = [t for t in transitions if t.information_eligible and t.surviving_before == 2]
    actual = len(transitions)
    valid_actions = [
        turn["parse"]["action"]  # type: ignore[index]
        for turn, status in zip(turns, statuses, strict=True)
        if status == "valid"
    ]
    questions = sum(action["predicate"] is not None for action in valid_actions)
    order = list(game.candidates)
    # Only a guess ends a game with one of these reasons; the guess is then the last move.
    guessed = trace.end_reason in {"correct_guess", "wrong_guess"}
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
        "question_share": questions / len(valid_actions) if valid_actions else math.nan,
        "guess_row": (
            order.index(turns[-1]["parse"]["action"]["guess_id"])  # type: ignore[index]
            if guessed
            else None
        ),
        "target_row": order.index(game.target_id),
        "guess_survivors": transitions[-1].surviving_before if guessed else None,
        "n_candidates": len(order),
        "questions_at_two_left": len(at_two),
        # EIG is computed exactly from the candidates left; 1e-9 only absorbs float rounding.
        "zero_eig_at_two_left": sum(t.expected_information_gain <= 1e-9 for t in at_two),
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


def play_behavior(rows: list[dict[str, Any]], *, first_rows: int = 5) -> dict[str, float]:
    """The three numbers to watch from the policy-context findings, over one policy's games.

    docs/findings-2026-12-06-policy-context.md found that the untrained model asks few
    questions, ignores the answers, and guesses near the top of the table. These numbers
    show whether a policy has moved away from that:

    - question_share: the mean, over games with a valid action, of the share of valid
      actions that are questions.
    - guess_fit_share: of the games that end with a guess, the share whose guess was still
      possible given the answers received (a win, or an "early_guess" loss).
      guess_fit_chance is the same share expected for a guess drawn uniformly from all
      candidates, the mean of guess_survivors / n_candidates. A guess on the first move
      always fits (there are no answers yet), so only the gap to chance shows whether the
      answers are used.
    - first_rows_gap: the share of guesses in rows G0 to G{first_rows - 1}, minus the
      share of the same games' targets in those rows. Comparing with the targets of the
      same games, rather than with first_rows / n_candidates, removes any imbalance in
      where the targets sit.

    Args:
        rows: game_summary rows of one policy. A missing value may be None (from JSON)
            or NaN (from a pandas table); both mean missing.
        first_rows: How many top rows count as "first rows" (5: G0 to G4, as in the
            findings report).

    Returns:
        The numbers above, plus first_rows_guess_share, first_rows_target_share, and the
        counts games and guesses. Guess numbers are NaN when no game ends with a guess.
    """

    def missing(value: Any) -> bool:
        return value is None or (isinstance(value, float) and math.isnan(value))

    shares = [row["question_share"] for row in rows if not missing(row["question_share"])]
    guesses = [row for row in rows if not missing(row["guess_row"])]

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else math.nan

    guess_first = mean([float(row["guess_row"] < first_rows) for row in guesses])
    target_first = mean([float(row["target_row"] < first_rows) for row in guesses])
    return {
        "games": len(rows),
        "guesses": len(guesses),
        "question_share": mean(shares),
        "guess_fit_share": mean(
            [float(row["success"] or row["failure_cause"] == "early_guess") for row in guesses]
        ),
        "guess_fit_chance": mean([row["guess_survivors"] / row["n_candidates"] for row in guesses]),
        "first_rows_guess_share": guess_first,
        "first_rows_target_share": target_first,
        "first_rows_gap": guess_first - target_first,
    }


def endgame_behavior(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Two endgame numbers over one policy's games, where the start wastes most moves.

    E11 found that, at the hint start, most questions asked with two candidates left
    cannot tell them apart, and most losses are guesses made with two left
    (docs/findings-2026-12-13-flat-curve.md). Probe EIG uses early-game states and does not
    see either, so they are measured here:

    - zero_eig_share_at_two_left: of all new, valid questions asked with exactly two
      candidates left, the share with EIG 0 (pooled over games).
    - guess_at_two_left_share: of the games that end with a guess, the share whose guess
      was made with exactly two candidates still possible (a coin flip).

    Args:
        rows: game_summary rows of one policy (guess_survivors may be None or NaN).

    Returns:
        The two shares, plus the counts questions_at_two_left and guesses. A share is NaN
        when its count is 0.
    """
    questions = sum(row["questions_at_two_left"] for row in rows)
    zero = sum(row["zero_eig_at_two_left"] for row in rows)
    left = [
        row["guess_survivors"]
        for row in rows
        if row["guess_survivors"] is not None and not math.isnan(row["guess_survivors"])
    ]
    return {
        "questions_at_two_left": questions,
        "zero_eig_share_at_two_left": zero / questions if questions else math.nan,
        "guesses": len(left),
        "guess_at_two_left_share": sum(n == 2 for n in left) / len(left) if left else math.nan,
    }
