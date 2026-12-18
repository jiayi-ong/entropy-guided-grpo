"""Inspection tables, charts and browsers, on games played by the real rollout code."""

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
from matplotlib.figure import Figure

from baselines_sft.catalog import catalog_from_candidates
from baselines_sft.controllers import GreedyController, play_controller_game
from contracts import (
    Action,
    GameSpec,
    GeneratedTurn,
    Observation,
    ParseAttempt,
    ParseResult,
    Predicate,
    Trajectory,
    Transition,
)
from parser.deterministic import QuestionIDParser
from reward_design.rewards import EIGReward, InformationReward, SpeedReward
from rl_pipeline.baseline import run_rollouts, summarize
from rl_pipeline.models import PolicyBackend
from visualization import plots
from visualization.browsers import GameBrowser, QuestionBrowser, show_game_move, show_question
from visualization.parser_audit_tables import (
    audit_table,
    interpretation_label,
    mismatch_counts,
    mismatch_kind,
    repeat_table,
    status_crosstab,
)
from visualization.rollout_tables import (
    arm_reward_terms,
    controller_moves,
    inspect_games,
    load_rollout_run,
    replay_survivors,
    reward_terms,
    text_parse_table,
)

MOVE_COST = 0.02
WEIGHT = 0.1
# One script per game, played in this order. The fixture table has 32 animals with five
# Boolean attributes, so Q0..Q4 are the catalog questions and G31 is the target.
SCRIPTS = {
    "won": ["Q0", "Q0", "G31"],  # question, repeated question, correct guess
    "lost": ["hello", "Q9", "G0"],  # invalid text, unsupported Q-ID, wrong guess
    "limit": ["Q1", "Q2", "Q3"],  # three questions, then the move limit
}


class ScriptedPolicy(PolicyBackend):
    """Return scripted action texts in order; only their count of tokens matters."""

    def __init__(self, texts: list[str]) -> None:
        self.texts = list(texts)

    def generate_batch(
        self, prefixes: list[list[int]], *, max_new_tokens: int, rollout_ids: list[str]
    ) -> list[GeneratedTurn]:
        return [GeneratedTurn(self.texts.pop(0), [5], [-0.5]) for _ in prefixes]


@pytest.fixture
def rows() -> dict[str, dict[str, Any]]:
    return json.loads((Path(__file__).parent / "fixtures" / "animals.json").read_text())


@pytest.fixture
def specs(rows: dict[str, dict[str, Any]]) -> list[GameSpec]:
    return [
        GameSpec("won", rows, "animal-31", 6),
        GameSpec("lost", rows, "animal-31", 6),
        GameSpec("limit", rows, "animal-31", 3),
    ]


@pytest.fixture
def run_dir(tmp_path: Path, tokenizer: Any, specs: list[GameSpec]) -> Path:
    """Play the scripted games with the real rollout code and save them as a run."""
    traces = run_rollouts(
        specs,
        ScriptedPolicy([text for spec in specs for text in SCRIPTS[spec.game_id]]),
        QuestionIDParser(),
        tokenizer,
        label="named",
        out_dir=tmp_path,
        batch_size=1,  # One game at a time, so the policy's script is consumed in order.
        max_action_tokens=1,
        max_context_tokens=2048,
        max_completion_tokens=1024,
    )
    summary = {
        "settings": {"MAX_MOVES": "6"},
        "game_ids": [spec.game_id for spec in specs],
        "summaries": {
            "named": summarize(traces, specs, move_cost=MOVE_COST, information_weight=WEIGHT)
        },
    }
    (tmp_path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return tmp_path


def transition(feedback: str, before: int, after: int, done: bool, success: bool) -> Transition:
    """Build one transition; only answered questions are information-eligible."""
    eligible = feedback in ("yes", "no")
    eig = 1.0 if eligible else 0.0
    end_reason = None
    if done:
        end_reason = {"correct": "correct_guess", "incorrect": "wrong_guess"}.get(
            feedback, "move_limit"
        )
    return Transition(
        0,
        feedback,
        before,
        after,
        eligible,
        done,
        success,
        end_reason,
        math.log2(before),
        math.log2(after),
        eig,
    )


@pytest.mark.parametrize(
    ("transitions", "end_reason"),
    [
        (
            [transition("yes", 32, 16, False, False), transition("correct", 16, 16, True, True)],
            "correct_guess",
        ),
        ([transition("incorrect", 32, 32, True, False)], "wrong_guess"),
        (
            [transition("no", 32, 16, False, False), transition("yes", 16, 8, True, False)],
            "move_limit",
        ),
        ([transition("invalid", 32, 32, False, False)], "token_limit"),
    ],
)
def test_reward_terms_add_up_to_the_game_reward(
    rows: dict[str, dict[str, Any]], transitions: list[Transition], end_reason: str
) -> None:
    spec = GameSpec("g", rows, "animal-31", 6)
    trajectory = Trajectory("g", "g", "g", transitions=transitions, end_reason=end_reason)
    terms = reward_terms(transitions, max_moves=6, move_cost=MOVE_COST, information_weight=WEIGHT)
    expected = EIGReward(move_cost=MOVE_COST, weight=WEIGHT).score(trajectory, spec).total
    assert sum(sum(term.values()) for term in terms) == pytest.approx(expected)
    assert all(term["outcome"] == 0.0 for term in terms[:-1])


@pytest.mark.parametrize(("weight", "discount"), [(0.2, 0.95), (0.2, 1.0), (0.0, 0.95)])
@pytest.mark.parametrize(
    "transitions",
    [
        [transition("yes", 32, 16, False, False), transition("correct", 16, 16, True, True)],
        [
            transition("invalid", 32, 32, False, False),
            transition("yes", 32, 8, False, False),
            transition("incorrect", 8, 8, True, False),
        ],
    ],  # fmt: skip
)
def test_arm_reward_terms_add_up_to_the_scorers(
    rows: dict[str, dict[str, Any]], transitions: list[Transition], weight: float, discount: float
) -> None:
    spec = GameSpec("g", rows, "animal-31", 6)
    trajectory = Trajectory("g", "g", "g", transitions=transitions)
    terms = arm_reward_terms(
        transitions,
        max_moves=6,
        move_cost=MOVE_COST,
        information_weight=weight,
        discount=discount,
        candidate_count=len(rows),
    )
    scorer = InformationReward(move_cost=MOVE_COST, weight=weight, discount=discount)
    assert sum(sum(term.values()) for term in terms) == pytest.approx(
        scorer.score(trajectory, spec).total
    )
    if weight == 0.0:
        speed = SpeedReward(move_cost=MOVE_COST).score(trajectory, spec).total
        assert sum(sum(term.values()) for term in terms) == pytest.approx(speed)


def test_inspect_games_checks_arm_terms(run_dir: Path, specs: list[GameSpec]) -> None:
    _, games = load_rollout_run(run_dir, {"named": specs}, {"MAX_MOVES": 6})
    catalog = catalog_from_candidates(specs[0].candidates)
    steps, table = inspect_games(
        games, catalog=catalog, move_cost=MOVE_COST, information_weight=0.2, discount=0.95
    )
    assert len(table) == len(games)
    assert {"r_move_cost", "r_information", "r_outcome"} <= set(steps.columns)


def test_saved_run_loads_and_matches_the_rollout_code(run_dir: Path, specs: list[GameSpec]) -> None:
    summary, games = load_rollout_run(run_dir, {"named": specs}, {"MAX_MOVES": 6})
    catalog = catalog_from_candidates(specs[0].candidates)
    steps, table = inspect_games(
        games, catalog=catalog, move_cost=MOVE_COST, information_weight=WEIGHT
    )
    kinds = {
        game_id: list(frame.sort_values("move")["action_type"])
        for game_id, frame in steps.groupby("game_id")
    }
    assert kinds == {
        "won": ["question", "repeated question", "correct guess"],
        "lost": ["invalid", "unanswerable question", "wrong guess"],
        "limit": ["question", "question", "question"],
    }
    assert list(table["end_reason"]) == ["correct_guess", "wrong_guess", "move_limit"]
    # The same mean EIG reward as the summary the rollout code computed.
    assert table["eig_reward"].mean() == pytest.approx(
        summary["summaries"]["named"]["mean_eig_reward"]
    )
    # The rebuilt survivor names agree with the logged survivor counts, and keep the target.
    for row in steps.itertuples():
        assert len(row.remaining_after.split(", ")) == row.survivors_after
        assert "animal-31" in row.remaining_after
    assert (
        steps.loc[steps["text"] == "Q9", "parse_message"].item() == "The attribute is not listed."
    )
    assert text_parse_table(steps)["count"].sum() == len(steps)


def test_loading_stops_on_a_different_setting_or_game_order(
    run_dir: Path, specs: list[GameSpec]
) -> None:
    with pytest.raises(AssertionError, match="Settings differ"):
        load_rollout_run(run_dir, {"named": specs}, {"MAX_MOVES": 20})
    with pytest.raises(AssertionError, match="not the saved run's games"):
        load_rollout_run(run_dir, {"named": specs[::-1]}, {})


def test_replay_stops_when_a_logged_transition_was_changed(
    run_dir: Path, specs: list[GameSpec]
) -> None:
    _, games = load_rollout_run(run_dir, {"named": specs}, {})
    moves = [dict(move) for move in games[0].moves]
    moves[0]["transition"] = {**moves[0]["transition"], "surviving_after": 7}
    with pytest.raises(AssertionError, match="differs from the logged one"):
        replay_survivors(games[0].spec, moves)


def test_controller_moves_use_the_ids_a_model_would_write(game: GameSpec) -> None:
    catalog = catalog_from_candidates(game.candidates)
    played = play_controller_game(GreedyController(catalog, 0), game)
    moves = controller_moves(played, game, catalog, "greedy-0")
    # The Q/G texts parse back to the controller's own actions with the Q-ID parser, which
    # reads only the candidate order from the observation.
    observation = Observation(game.game_id, game.candidates, (), game.max_moves)
    for move, action in zip(moves, played.actions, strict=True):
        reparsed = QuestionIDParser(catalog).parse_batch([move["text"]], [observation])[0]
        assert reparsed.action == action
    survivors = replay_survivors(game, moves)
    assert survivors[-1] == (game.target_id,)


def audit_record(
    category: str, expected: tuple[str, Predicate | None], actual: ParseResult, correct: bool
) -> dict[str, Any]:
    """Build one audit record in the shape the parser-audit notebook saves."""
    actual_predicate = None if actual.action is None else actual.action.predicate
    return {
        "id": f"dev-{category}",
        "category": category,
        "question": f"A {category} question?",
        "expected_status": expected[0],
        "expected_predicate": None if expected[1] is None else asdict(expected[1]),
        "actual_status": actual.status,
        "actual_predicate": None if actual_predicate is None else asdict(actual_predicate),
        "schema_valid": actual.status != "failed",
        "semantically_correct": correct,
        "error_cause": None if correct else "wrong_meaning",
        "author": "a",
        "reviewer": "b",
        "message": actual.message,
        "cache_hit": False,
        "attempts": [asdict(attempt) for attempt in actual.attempts],
    }


@pytest.fixture
def audit_records() -> list[dict[str, Any]]:
    legs = Predicate("legs", 0, negated=True)
    return [
        audit_record("legs", ("valid", legs), ParseResult("valid", Action(predicate=legs)), True),
        audit_record(
            "negation",
            ("valid", Predicate("hair", True, negated=True)),
            ParseResult("valid", Action(predicate=Predicate("hair", True))),
            False,
        ),
        audit_record(
            "paraphrase",
            ("valid", Predicate("legs", 0)),
            ParseResult("valid", Action(predicate=Predicate("legs", False))),
            False,
        ),
        audit_record(
            "unsupported",
            ("unsupported", None),
            ParseResult("valid", Action(predicate=Predicate("hair", True))),
            False,
        ),
        audit_record(
            "ambiguous",
            ("ambiguous", None),
            ParseResult(
                "failed",
                None,
                "timeout",
                attempts=(ParseAttempt(1, 30.0, "transport", error_code="timeout"),),
            ),
            False,
        ),
    ]


def test_mismatch_kinds_name_what_the_parser_got_wrong(
    audit_records: list[dict[str, Any]],
) -> None:
    # A Boolean False where the integer 0 was expected is a value difference.
    assert [mismatch_kind(record) for record in audit_records] == [
        "correct",
        "negation",
        "value",
        "wrong status",
        "parser failed",
    ]
    catalog = [Predicate("hair", True), Predicate("legs", 0)]
    table = audit_table(audit_records, catalog)
    assert table.loc[1, "expected"] == "valid: not Q0: hair = True"
    assert table.loc[1, "actual"] == "valid: Q0: hair = True"
    assert status_crosstab(audit_records).loc["total", "total"] == len(audit_records)
    assert mismatch_counts(table).loc["total", "total"] == 4
    labels = [
        interpretation_label(r["actual_status"], r["actual_predicate"], catalog)
        for r in audit_records
    ]
    repeats = repeat_table(audit_records, [labels, [*labels[:-1], "ambiguous"]])
    assert list(repeats["stable"]) == [True, True, True, True, False]


def test_charts_and_browsers_draw_a_selection(
    run_dir: Path, specs: list[GameSpec], audit_records: list[dict[str, Any]]
) -> None:
    _, games = load_rollout_run(run_dir, {"named": specs}, {})
    catalog = catalog_from_candidates(specs[0].candidates)
    steps, table = inspect_games(
        games, catalog=catalog, move_cost=MOVE_COST, information_weight=WEIGHT
    )
    for figure in (
        plots.plot_action_mix(steps),
        plots.plot_end_reasons(table),
        plots.plot_entropy(steps, table, 6),
        plots.plot_moves_used(table, "run"),
        plots.plot_game_entropy(steps[steps["game_id"] == "won"], 6, 2),
    ):
        assert isinstance(figure, Figure)
    browser = GameBrowser(steps, table, max_moves=6)
    browser.outcome.value = "lost"
    assert [value for _, value in browser.game.options] == ["lost", "limit"]
    browser.game.value = "limit"
    browser.move.value = 3
    assert browser.move.max == 3
    browser.render()
    show_game_move(steps, table, run="named", game_id="limit", move=3, max_moves=6)
    with pytest.raises(ValueError, match="has moves 1 to 3, not 4"):
        show_game_move(steps, table, run="named", game_id="limit", move=4, max_moves=6)
    with pytest.raises(ValueError, match="No game 'limit' in run 'other'"):
        show_game_move(steps, table, run="other", game_id="limit", move=1, max_moves=6)
    question_catalog = [Predicate("hair", True), Predicate("legs", 0)]
    questions = QuestionBrowser(
        audit_records,
        audit_table(audit_records, question_catalog),
        question_catalog,
        {"hair": "has hair", "legs": "has legs"},
    )
    questions.result.value = "wrong"
    assert len(questions.question.options) == 4
    questions.render()
    labels = [
        interpretation_label(r["actual_status"], r["actual_predicate"], question_catalog)
        for r in audit_records
    ]
    show_question(
        audit_records,
        audit_table(audit_records, question_catalog),
        question_id="dev-negation",
        catalog=question_catalog,
        definitions={"hair": "has hair", "legs": "has legs"},
        repeats=repeat_table(audit_records, [labels, labels]),
    )
    with pytest.raises(ValueError, match="No audit question 'dev-x'"):
        show_question(
            audit_records,
            audit_table(audit_records, question_catalog),
            question_id="dev-x",
            catalog=question_catalog,
            definitions={},
        )
