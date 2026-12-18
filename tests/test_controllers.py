"""Tests for the random and greedy controllers."""

import inspect
import json
from dataclasses import replace
from pathlib import Path

import pytest

from baselines_sft.catalog import catalog_from_candidates
from baselines_sft.controllers import (
    ControllerGame,
    EpsilonGreedyController,
    GreedyController,
    RandomController,
    play_controller_game,
)
from contracts import Action, GameSpec, Observation, ParseResult, Predicate, Scalar
from game_environment.environment import TableGameEnvironment
from game_environment.fixtures import load_games
from rl_pipeline.config import RunConfig
from rl_pipeline.train import load_training_games

CONTROLLERS = (RandomController, GreedyController)


@pytest.fixture
def four_table() -> GameSpec:
    # EIG: x = 1.0, y = 1.0, z = 0.811 bits, so greedy must pick x (earliest of the tie).
    rows: dict[str, dict[str, Scalar]] = {
        "a": {"x": True, "y": True, "z": False},
        "b": {"x": True, "y": False, "z": False},
        "c": {"x": False, "y": True, "z": False},
        "d": {"x": False, "y": False, "z": True},
    }
    return GameSpec("four", rows, "a", 6)


@pytest.fixture
def eight_table() -> GameSpec:
    # Three independent bits: every candidate is one combination.
    rows: dict[str, dict[str, Scalar]] = {
        f"c{i}": {"x": bool(i & 4), "y": bool(i & 2), "z": bool(i & 1)} for i in range(8)
    }
    return GameSpec("eight", rows, "c0", 6)


def test_greedy_picks_highest_eig_with_earliest_tie(four_table: GameSpec) -> None:
    controller = GreedyController(catalog_from_candidates(four_table.candidates), seed=0)
    observation = TableGameEnvironment().reset(four_table)
    controller.reset(observation)
    action = controller.act(observation).action
    assert action is not None
    assert action.predicate == Predicate("x", True)


def test_greedy_solves_balanced_eight_in_four_moves(eight_table: GameSpec) -> None:
    catalog = catalog_from_candidates(eight_table.candidates)
    for target in eight_table.candidates:
        result = play_controller_game(
            GreedyController(catalog, 0), replace(eight_table, target_id=target)
        )
        assert result.success
        assert result.actual_moves == 4
        assert result.failure_penalized_moves == 4


def test_greedy_is_deterministic_and_random_is_seed_reproducible(game: GameSpec) -> None:
    catalog = catalog_from_candidates(game.candidates)
    random_runs: dict[int, list[list[Action]]] = {0: [], 1: []}
    for target in game.candidates:
        spec = replace(game, target_id=target)
        first = play_controller_game(GreedyController(catalog, 0), spec).actions
        assert first == play_controller_game(GreedyController(catalog, 0), spec).actions
        for seed in random_runs:
            run = play_controller_game(RandomController(catalog, seed), spec).actions
            assert run == play_controller_game(RandomController(catalog, seed), spec).actions
            random_runs[seed].append(run)
    # Different seeds must change the behaviour on at least one target.
    assert random_runs[0] != random_runs[1]


def test_controllers_never_repeat_a_question(game: GameSpec) -> None:
    catalog = catalog_from_candidates(game.candidates)
    for controller_class in CONTROLLERS:
        for target in game.candidates:
            spec = replace(game, target_id=target, max_moves=20)
            result = play_controller_game(controller_class(catalog, 0), spec)
            asked = [a.predicate for a in result.actions if a.predicate]
            assert len(asked) == len(set(asked))


def test_controller_api_cannot_receive_target() -> None:
    for controller_class in CONTROLLERS:
        for name in ("reset", "act"):
            signature = inspect.signature(getattr(controller_class, name))
            assert list(signature.parameters) == ["self", "observation"]


def test_one_move_left_forces_a_guess(game: GameSpec) -> None:
    catalog = catalog_from_candidates(game.candidates)
    for controller_class in CONTROLLERS:
        result = play_controller_game(controller_class(catalog, 0), replace(game, max_moves=1))
        assert result.actions[0].guess_id is not None
        assert result.actual_moves == 1


def test_failure_penalized_moves_is_21_for_the_20_move_limit() -> None:
    # The work-plan case: a 20-move limit charges M = 21 to a game that did not win.
    lost = ControllerGame("g", actions=[], transitions=[], max_moves=20)
    assert not lost.success
    assert lost.failure_penalized_moves == 21


def test_failure_penalized_moves_is_max_moves_plus_one(game: GameSpec) -> None:
    catalog = catalog_from_candidates(game.candidates)
    spec = replace(game, max_moves=1)
    guessed = play_controller_game(RandomController(catalog, 0), spec).actions[0].guess_id
    wrong_target = next(c for c in game.candidates if c != guessed)
    result = play_controller_game(
        RandomController(catalog, 0), replace(spec, target_id=wrong_target)
    )
    assert not result.success
    assert result.actual_moves == 1
    assert result.max_moves == 1
    assert result.failure_penalized_moves == 2


def test_unexpected_feedback_fails_loudly(game: GameSpec) -> None:
    catalog = catalog_from_candidates(game.candidates)
    for controller_class in CONTROLLERS:
        controller = controller_class(catalog, 0)
        observation = TableGameEnvironment().reset(game)
        controller.reset(observation)
        action = controller.act(observation).action
        assert action is not None and action.predicate is not None
        bad = Observation(
            observation.game_id,
            observation.candidates,
            (f"{action!r}: unknown",),
            observation.moves_remaining - 1,
        )
        with pytest.raises(AssertionError):
            controller.act(bad)


def test_act_returns_valid_parse_result(game: GameSpec) -> None:
    controller = GreedyController(catalog_from_candidates(game.candidates), seed=0)
    observation = TableGameEnvironment().reset(game)
    controller.reset(observation)
    result = controller.act(observation)
    assert isinstance(result, ParseResult)
    assert result.status == "valid"


@pytest.fixture
def duplicate_table() -> GameSpec:
    # a and b are identical, so no question can ever tell them apart.
    rows: dict[str, dict[str, Scalar]] = {
        "a": {"x": True, "y": False},
        "b": {"x": True, "y": False},
        "c": {"x": False, "y": True},
    }
    return GameSpec("duplicates", rows, "a", 5)


def test_indistinguishable_survivors_are_guessed_not_asked(duplicate_table: GameSpec) -> None:
    """Once only the duplicates survive, both controllers make their one guess between them."""
    catalog = catalog_from_candidates(duplicate_table.candidates)
    outcomes: set[bool] = set()
    for controller_class in CONTROLLERS:
        for seed in range(8):
            for target in ("a", "b"):
                spec = replace(duplicate_table, target_id=target)
                result = play_controller_game(controller_class(catalog, seed), spec)
                # Exactly one question separates {a, b} from c; then the game's one guess.
                assert result.actual_moves == 2
                assert result.actions[0].predicate is not None
                guess = result.actions[1].guess_id
                assert guess in ("a", "b")
                # A guess ends the game, so the twin can never be tried after a miss.
                assert result.success == (guess == target)
                expected_reason = "correct_guess" if result.success else "wrong_guess"
                assert result.transitions[-1].end_reason == expected_reason
                outcomes.add(result.success)
    # The coin flip between twins must sometimes win and sometimes lose across seeds.
    assert outcomes == {True, False}


def test_controller_survivors_match_environment_every_step(game: GameSpec) -> None:
    """After reading feedback, the controller's survivor count equals the environment's."""
    catalog = catalog_from_candidates(game.candidates)
    for controller_class in CONTROLLERS:
        for target in game.candidates:
            environment = TableGameEnvironment()
            observation = environment.reset(replace(game, target_id=target, max_moves=20))
            controller = controller_class(catalog, 0)
            controller.reset(observation)
            expected_survivors = len(game.candidates)
            while True:
                result = controller.act(observation)
                # act has just read the previous feedback.
                assert len(controller.survivors) == expected_survivors
                step = environment.step(result)
                expected_survivors = step.transition.surviving_after
                observation = step.observation
                if step.transition.done:
                    break


def fixture_games(count: int = 20) -> list[GameSpec]:
    return load_games(Path("tests/fixtures/animals.json"), seed=5, count=count, max_moves=6)


def test_default_controllers_reproduce_recorded_dev_baseline(zoo_root: Path) -> None:
    run = RunConfig(
        dataset_path=str(zoo_root / "data/manifests/uci_zoo/games.jsonl"),
        profile_audit_path=str(zoo_root / "data/processed/uci_zoo/profile_audit.json"),
        split="dev",
        candidate_count=16,
        variant="anonymous",
        game_count=200,
        max_moves=20,
    )
    games, catalog, _ = load_training_games(run)
    assert catalog is not None
    greedy = [play_controller_game(GreedyController(catalog, 0), g) for g in games]
    assert sum(g.failure_penalized_moves for g in greedy) / len(greedy) == 5.03
    recorded = {
        row["game_id"]: row["failure_penalized_moves"]
        for row in map(json.loads, Path("results/controller-baselines-dev/rows.jsonl").open())
        if row["controller"] == "random" and row["seed"] == 0 and row["candidate_count"] == 16
    }
    replayed = {
        g.game_id: play_controller_game(RandomController(catalog, 0), g).failure_penalized_moves
        for g in games
    }
    assert replayed == recorded


def test_epsilon_zero_equals_greedy() -> None:
    games = fixture_games()
    catalog = catalog_from_candidates(games[0].candidates)
    for spec in games:
        greedy = play_controller_game(GreedyController(catalog, 1), spec)
        epsilon = play_controller_game(EpsilonGreedyController(catalog, 1, epsilon=0.0), spec)
        assert epsilon.actions == greedy.actions


def test_epsilon_one_differs_from_greedy_and_asks_only_splitting_questions(
    four_table: GameSpec,
) -> None:
    games = fixture_games(40)
    catalog = catalog_from_candidates(games[0].candidates)
    differ = 0
    for spec in games:
        greedy = play_controller_game(GreedyController(catalog, 1), spec)
        played = play_controller_game(EpsilonGreedyController(catalog, 1, epsilon=1.0), spec)
        differ += played.actions != greedy.actions
        for move in played.transitions:
            if move.information_eligible:
                assert move.surviving_after < move.surviving_before
    assert differ > 0
    # In the four-row table, z cannot split {a, b} after "x: yes"; it must never be asked.
    four_catalog = catalog_from_candidates(four_table.candidates)
    for seed in range(50):
        played = play_controller_game(
            EpsilonGreedyController(four_catalog, seed, epsilon=1.0), four_table
        )
        for move in played.transitions:
            if move.information_eligible:
                assert move.surviving_after < move.surviving_before


def test_epsilon_must_be_a_probability() -> None:
    with pytest.raises(ValueError, match="epsilon"):
        EpsilonGreedyController([Predicate("x", True)], 0, epsilon=1.5)


def test_guess_at_k_guesses_early() -> None:
    games = fixture_games(40)
    catalog = catalog_from_candidates(games[0].candidates)
    lost = 0
    for spec in games:
        played = play_controller_game(GreedyController(catalog, 2, guess_at=4), spec)
        assert played.transitions[-1].surviving_before <= 4 or len(played.transitions) == 6
        lost += not played.success
    assert lost > 0
