"""Greedy evaluation play and per-game summaries, on games scripted through ReplayPolicy."""

import json
import math
from pathlib import Path
from typing import Any

import pytest
from transformers import AutoModelForCausalLM

from baselines_sft.catalog import catalog_from_candidates
from baselines_sft.controllers import GreedyController, play_controller_game, predicate_answer
from baselines_sft.demos import ReplayPolicy, action_text
from contracts import GameSpec, Predicate, Scalar, Trajectory, Transition
from game_environment.fixtures import load_games
from parser.deterministic import QuestionIDParser
from rl_pipeline.evaluation import (
    early_question_eig,
    failure_cause,
    game_summary,
    play_behavior,
    play_eval_games,
)
from rl_pipeline.models import TransformersPolicy
from rl_pipeline.rollout import check_token_limits, play_games


def scripted(game: GameSpec, script: list[str], tokenizer: Any, tmp_path: Path) -> Trajectory:
    catalog = catalog_from_candidates(game.candidates)
    (trace,) = play_games(
        [game], ReplayPolicy(tokenizer, script), QuestionIDParser(catalog), tokenizer,
        group_ids=["g"], rollout_ids=["g-0"], max_action_tokens=2, max_context_tokens=2048,
        max_completion_tokens=1024, turn_log=tmp_path / "turns.jsonl", catalog=catalog,
    )  # fmt: skip
    return trace


def split_after_q0(game: GameSpec) -> tuple[list[str], list[str]]:
    """Candidates that agree and disagree with the target on question Q0."""
    question = catalog_from_candidates(game.candidates)[0]
    target = predicate_answer(question, game.candidates[game.target_id])
    agree = [c for c, row in game.candidates.items() if predicate_answer(question, row) == target]
    disagree = [c for c in game.candidates if c not in agree]
    return agree, disagree


def g_text(game: GameSpec, candidate: str) -> str:
    return f"G{list(game.candidates).index(candidate)}"


def test_summary_of_a_scripted_win(game: GameSpec, tokenizer: Any, tmp_path: Path) -> None:
    catalog = catalog_from_candidates(game.candidates)
    played = play_controller_game(GreedyController(catalog, 0), game)
    assert played.success
    script = [action_text(action, game, catalog) for action in played.actions]
    summary = game_summary(
        scripted(game, script, tokenizer, tmp_path), game, eos_token_id=tokenizer.eos_token_id
    )
    assert summary["success"] and summary["failure_cause"] is None
    assert summary["M"] == summary["actual_moves"] == len(script)
    assert summary["stop_rate"] == 1.0 and summary["valid_rate"] == 1.0
    assert summary["n_repeats"] == summary["n_invalid"] == 0
    assert summary["mean_question_eig"] > 0
    assert len(summary["moves"]) == len(script)
    assert set(summary["moves"][0]) == {"action", "status", "before", "after", "eig"}


def test_failure_cause_ruled_out_guess(game: GameSpec, tokenizer: Any, tmp_path: Path) -> None:
    _, disagree = split_after_q0(game)
    trace = scripted(game, ["Q0", g_text(game, disagree[0])], tokenizer, tmp_path)
    assert failure_cause(trace, game) == "ruled_out_guess"


def test_failure_cause_early_guess(game: GameSpec, tokenizer: Any, tmp_path: Path) -> None:
    agree, _ = split_after_q0(game)
    wrong = next(c for c in agree if c != game.target_id)
    trace = scripted(game, ["Q0", g_text(game, wrong)], tokenizer, tmp_path)
    assert failure_cause(trace, game) == "early_guess"


def test_failure_cause_move_limit(game: GameSpec, tokenizer: Any, tmp_path: Path) -> None:
    trace = scripted(game, ["Q0"] * game.max_moves, tokenizer, tmp_path)
    assert failure_cause(trace, game) == "move_limit"
    summary = game_summary(trace, game, eos_token_id=tokenizer.eos_token_id)
    assert summary["M"] == game.max_moves + 1
    assert summary["n_repeats"] == game.max_moves - 1


def test_mean_question_eig_is_nan_without_questions(
    game: GameSpec, tokenizer: Any, tmp_path: Path
) -> None:
    trace = scripted(game, [g_text(game, game.target_id)], tokenizer, tmp_path)
    row = game_summary(trace, game, eos_token_id=0)
    assert math.isnan(row["mean_question_eig"])
    assert "early_question_eig" in row and math.isnan(row["early_question_eig"])


def test_stop_rate_counts_actions_without_eos(
    game: GameSpec, tokenizer: Any, tmp_path: Path
) -> None:
    trace = scripted(game, ["Q0", "Q1", "Q2", "Q2", "Q3", "Q4"], tokenizer, tmp_path)
    trace.turns[0]["generated"]["token_ids"] = trace.turns[0]["generated"]["token_ids"][:-1]  # type: ignore[index]
    summary = game_summary(trace, game, eos_token_id=tokenizer.eos_token_id)
    assert summary["stop_rate"] == pytest.approx(5 / 6)


def test_question_share_counts_questions_among_valid_actions(
    game: GameSpec, tokenizer: Any, tmp_path: Path
) -> None:
    script = ["Q0", "Q1", "Q9", g_text(game, game.target_id)]  # Q9 is not in the catalog
    summary = game_summary(
        scripted(game, script, tokenizer, tmp_path), game, eos_token_id=tokenizer.eos_token_id
    )
    assert summary["n_valid"] == 3
    assert summary["question_share"] == pytest.approx(2 / 3)


def test_question_share_is_nan_without_valid_actions(
    game: GameSpec, tokenizer: Any, tmp_path: Path
) -> None:
    trace = scripted(game, ["Q9"] * game.max_moves, tokenizer, tmp_path)
    assert math.isnan(game_summary(trace, game, eos_token_id=0)["question_share"])


def test_summary_places_the_guess_against_the_answers_and_the_target(
    game: GameSpec, tokenizer: Any, tmp_path: Path
) -> None:
    agree, _ = split_after_q0(game)
    wrong = next(c for c in agree if c != game.target_id)
    trace = scripted(game, ["Q0", g_text(game, wrong)], tokenizer, tmp_path)
    summary = game_summary(trace, game, eos_token_id=tokenizer.eos_token_id)
    order = list(game.candidates)
    assert summary["guess_row"] == order.index(wrong)
    assert summary["target_row"] == order.index(game.target_id)
    assert summary["guess_survivors"] == len(agree)
    assert summary["n_candidates"] == len(order)


def test_summary_counts_new_questions_with_two_left_and_those_that_rule_nothing_out(
    tokenizer: Any, tmp_path: Path
) -> None:
    # Columns a, b, c: "a" leaves A2 and A3; "c" is true only for A0, so with A2 and A3 left
    # it rules nothing out; "b" then splits A2 from A3.
    rows: dict[str, dict[str, Scalar]] = {
        "A0": {"a": False, "b": False, "c": True},
        "A1": {"a": False, "b": True, "c": False},
        "A2": {"a": True, "b": False, "c": False},
        "A3": {"a": True, "b": True, "c": False},
    }
    game = GameSpec("two-left", rows, "A3", 8)
    script = ["Q0", "Q2", "Q2", "Q1", "G3"]  # a, c, c again (a repeat), b, then guess A3
    summary = game_summary(scripted(game, script, tokenizer, tmp_path), game, eos_token_id=0)
    assert summary["success"]
    assert [move["before"] for move in summary["moves"]] == [4, 2, 2, 2, 1]
    # The repeat is not a new question, so it counts in neither number.
    assert summary["questions_at_two_left"] == 2
    assert summary["zero_eig_at_two_left"] == 1
    assert summary["guess_survivors"] == 1


def test_summary_has_no_guess_when_the_game_ends_without_one(
    game: GameSpec, tokenizer: Any, tmp_path: Path
) -> None:
    trace = scripted(game, ["Q0"] * game.max_moves, tokenizer, tmp_path)
    summary = game_summary(trace, game, eos_token_id=tokenizer.eos_token_id)
    assert summary["guess_row"] is None and summary["guess_survivors"] is None
    assert summary["target_row"] == list(game.candidates).index(game.target_id)
    assert summary["question_share"] == 1.0


def test_play_behavior_compares_guesses_with_answers_and_targets() -> None:
    common = {"n_candidates": 16}
    rows: list[dict[str, Any]] = [
        # A first-move guess: no answers yet, so it fits them, and so would any guess.
        {**common, "question_share": 0.0, "success": False, "failure_cause": "early_guess",
         "guess_row": 0, "target_row": 9, "guess_survivors": 16},
        {**common, "question_share": 0.5, "success": True, "failure_cause": None,
         "guess_row": 9, "target_row": 9, "guess_survivors": 1},
        {**common, "question_share": 0.75, "success": False, "failure_cause": "ruled_out_guess",
         "guess_row": 3, "target_row": 12, "guess_survivors": 4},
        # No guess: counts for the question share only.
        {**common, "question_share": 1.0, "success": False, "failure_cause": "move_limit",
         "guess_row": None, "target_row": 2, "guess_survivors": None},
        # No valid action (question_share NaN, stored as None): skipped for the share.
        {**common, "question_share": None, "success": False, "failure_cause": "move_limit",
         "guess_row": None, "target_row": 4, "guess_survivors": None},
    ]  # fmt: skip
    numbers = play_behavior(rows)
    assert numbers["games"] == 5 and numbers["guesses"] == 3
    assert numbers["question_share"] == pytest.approx((0.0 + 0.5 + 0.75 + 1.0) / 4)
    assert numbers["guess_fit_share"] == pytest.approx(2 / 3)
    assert numbers["guess_fit_chance"] == pytest.approx((16 / 16 + 1 / 16 + 4 / 16) / 3)
    assert numbers["first_rows_guess_share"] == pytest.approx(2 / 3)  # rows 0 and 3
    assert numbers["first_rows_target_share"] == 0.0  # targets 9, 9, 12 of the same games
    assert numbers["first_rows_gap"] == pytest.approx(2 / 3)


def test_play_behavior_is_nan_without_guesses() -> None:
    row = {"n_candidates": 16, "question_share": 1.0, "success": False,
           "failure_cause": "move_limit", "guess_row": None, "target_row": 2,
           "guess_survivors": None}  # fmt: skip
    numbers = play_behavior([row])
    assert numbers["guesses"] == 0 and numbers["question_share"] == 1.0
    assert all(math.isnan(numbers[key]) for key in ("guess_fit_share", "first_rows_gap"))


def test_play_behavior_treats_nan_as_missing() -> None:
    """Rows read back through pandas hold NaN, not None, where a game made no guess."""
    rows: list[dict[str, Any]] = [
        {"n_candidates": 16, "question_share": 1.0, "success": False,
         "failure_cause": "move_limit", "guess_row": math.nan, "target_row": 2.0,
         "guess_survivors": math.nan},
        {"n_candidates": 16, "question_share": math.nan, "success": True,
         "failure_cause": math.nan, "guess_row": 1.0, "target_row": 1.0,
         "guess_survivors": 2.0},
    ]  # fmt: skip
    numbers = play_behavior(rows)
    assert numbers["guesses"] == 1 and numbers["question_share"] == 1.0
    assert numbers["guess_fit_share"] == 1.0 and numbers["guess_fit_chance"] == 2 / 16


def test_play_eval_games_is_deterministic(assets: Path, tokenizer: Any, tmp_path: Path) -> None:
    model = AutoModelForCausalLM.from_pretrained(assets)
    games = load_games(Path("tests/fixtures/animals.json"), seed=1, count=3, max_moves=4)
    catalog = catalog_from_candidates(games[0].candidates)
    runs = [
        play_eval_games(
            model,
            tokenizer,
            games,
            QuestionIDParser(catalog),
            catalog=catalog,
            max_action_tokens=2,
            max_context_tokens=2048,
            max_completion_tokens=512,
            turn_log=tmp_path / f"turns-{i}.jsonl",
            batch_size=2,
            label="dev",
        )  # fmt: skip
        for i in range(2)
    ]
    assert [t.action_texts for t in runs[0]] == [t.action_texts for t in runs[1]]
    assert [t.group_id for t in runs[0]] == [f"dev-{g.game_id}" for g in games]


def eval_setup(assets: Path) -> tuple[Any, list[GameSpec], list[Predicate]]:
    model = AutoModelForCausalLM.from_pretrained(assets)
    games = load_games(Path("tests/fixtures/animals.json"), seed=1, count=3, max_moves=4)
    return model, games, catalog_from_candidates(games[0].candidates)


def test_play_eval_games_refuses_a_completion_limit_below_the_worst_case(
    assets: Path, tokenizer: Any, tmp_path: Path
) -> None:
    model, games, catalog = eval_setup(assets)
    worst_completion, _ = check_token_limits(
        games, tokenizer, max_action_tokens=2, max_context_tokens=2048,
        max_completion_tokens=2048, catalog=catalog,
    )  # fmt: skip
    with pytest.raises(ValueError, match="completion limit"):
        play_eval_games(
            model, tokenizer, games, QuestionIDParser(catalog), catalog=catalog,
            max_action_tokens=2, max_context_tokens=2048,
            max_completion_tokens=worst_completion - 1, turn_log=tmp_path / "turns.jsonl",
            batch_size=2, label="dev",
        )  # fmt: skip


def test_play_eval_games_reads_each_token_once(
    assets: Path, tokenizer: Any, tmp_path: Path
) -> None:
    """Evaluation keeps each game's cache across moves, as training rollouts do.

    The model reads every token of a game once, except the last sampled token, which is
    never fed back because the game has ended.
    """
    model, games, catalog = eval_setup(assets)
    log = tmp_path / "turns.jsonl"
    traces = play_eval_games(
        model, tokenizer, games, QuestionIDParser(catalog), catalog=catalog,
        max_action_tokens=2, max_context_tokens=2048, max_completion_tokens=512,
        turn_log=log, batch_size=2, label="dev",
    )  # fmt: skip
    records = [json.loads(line) for line in log.read_text().splitlines()]
    waves = [record for record in records if record.get("event") == "rollout_wave"]
    read = sum(wave["fed_tokens"] - wave["blank_tokens"] for wave in waves)
    last_sampled = [max(i for i, m in enumerate(t.policy_mask) if m == 1) for t in traces]
    assert read == sum(
        len(t.prompt_ids) + last for t, last in zip(traces, last_sampled, strict=True)
    )


def test_play_eval_games_matches_the_reference_greedy_driver(
    assets: Path, tokenizer: Any, tmp_path: Path
) -> None:
    model, games, catalog = eval_setup(assets)
    cached = play_eval_games(
        model, tokenizer, games, QuestionIDParser(catalog), catalog=catalog,
        max_action_tokens=2, max_context_tokens=2048, max_completion_tokens=512,
        turn_log=tmp_path / "a.jsonl", batch_size=2, label="dev",
    )  # fmt: skip
    groups = [f"dev-{game.game_id}" for game in games]
    reference = play_games(
        games, TransformersPolicy(model, tokenizer, greedy=True), QuestionIDParser(catalog),
        tokenizer, group_ids=groups, rollout_ids=[f"{g}-0" for g in groups],
        max_action_tokens=2, max_context_tokens=2048, max_completion_tokens=512,
        turn_log=tmp_path / "b.jsonl", catalog=catalog,
    )  # fmt: skip
    assert [t.completion_ids for t in cached] == [t.completion_ids for t in reference]


def test_play_eval_games_can_show_the_candidates_still_possible(
    assets: Path, tokenizer: Any, tmp_path: Path
) -> None:
    model, games, catalog = eval_setup(assets)
    hidden, _ = check_token_limits(
        games, tokenizer, max_action_tokens=2, max_context_tokens=4096,
        max_completion_tokens=4096, catalog=catalog,
    )  # fmt: skip
    shown, _ = check_token_limits(
        games, tokenizer, max_action_tokens=2, max_context_tokens=4096,
        max_completion_tokens=4096, catalog=catalog, show_remaining=True,
    )  # fmt: skip
    # A limit that fits the hidden protocol is too small once the candidates are shown.
    with pytest.raises(ValueError, match="completion limit"):
        play_eval_games(
            model, tokenizer, games, QuestionIDParser(catalog), catalog=catalog,
            max_action_tokens=2, max_context_tokens=4096, max_completion_tokens=hidden,
            turn_log=tmp_path / "a.jsonl", batch_size=2, label="dev", show_remaining=True,
        )  # fmt: skip
    traces = play_eval_games(
        model, tokenizer, games, QuestionIDParser(catalog), catalog=catalog,
        max_action_tokens=2, max_context_tokens=4096, max_completion_tokens=shown,
        turn_log=tmp_path / "b.jsonl", batch_size=2, label="dev", show_remaining=True,
    )  # fmt: skip
    # The tiny tokenizer reads each listed label as one G token (except the last, which
    # carries the full stop), so a shown list puts G tokens into the environment's (mask 0)
    # part of every game that has feedback.
    g_ids = {tokenizer.convert_tokens_to_ids(f"G{i}") for i in range(32)}
    with_feedback = [t for t in traces if 0 in t.policy_mask]
    assert with_feedback
    for trace in with_feedback:
        environment_tokens = [
            token for token, mask in zip(trace.completion_ids, trace.policy_mask, strict=True)
            if mask == 0
        ]  # fmt: skip
        assert g_ids & set(environment_tokens)


def transition(k: int, eligible: bool, eig: float) -> Transition:
    return Transition(
        turn_index=1,
        feedback="",
        surviving_before=k,
        surviving_after=k,
        information_eligible=eligible,
        done=False,
        success=False,
        end_reason=None,
        entropy_before=0.0,
        entropy_after=0.0,
        expected_information_gain=eig,
    )


def test_early_question_eig_keeps_questions_with_more_than_two_left() -> None:
    moves = [
        transition(16, True, 0.9),
        transition(3, True, 0.5),
        transition(2, True, 0.0),
        transition(8, False, 0.0),
    ]
    assert early_question_eig(moves) == pytest.approx(0.7)


def test_early_question_eig_is_nan_without_such_questions() -> None:
    assert math.isnan(early_question_eig([transition(2, True, 1.0)]))
