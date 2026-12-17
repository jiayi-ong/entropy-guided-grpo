"""The prompt's Q-numbers must be the parser's Q-numbers, and Zoo training must load them."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from baselines_sft.catalog import catalog_from_candidates, question_catalog
from contracts import GameSpec, Predicate, Scalar
from game_environment.environment import TableGameEnvironment
from game_environment.fixtures import load_games
from game_environment.manifests import DataProtocol, build_data
from parser.deterministic import QuestionIDParser
from rl_pipeline.config import RunConfig
from rl_pipeline.rollout import public_prompt
from rl_pipeline.train import load_training_games

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def mixed_game() -> GameSpec:
    # One Boolean and one numeric attribute, like Zoo's hair and legs.
    rows: dict[str, dict[str, Scalar]] = {
        "a": {"hair": True, "legs": 0},
        "b": {"hair": False, "legs": 4},
    }
    return GameSpec("mixed", rows, "a", 5)


MIXED_CATALOG = [Predicate("hair", True), Predicate("legs", 0), Predicate("legs", 4)]


def _question_lines(prompt: str) -> list[str]:
    """The lines under the prompt's "## Questions" header, up to the next blank line."""
    section = prompt.split("## Questions\n", 1)[1]
    return section.split("\n\n", 1)[0].splitlines()


def test_fixture_prompt_is_unchanged(game: GameSpec) -> None:
    """On the all-Boolean CI table the questions are exactly the column list, in order."""
    columns = list(next(iter(game.candidates.values())))
    expected = [f"Q{i}: is {c} true?" for i, c in enumerate(columns)]
    assert _question_lines(public_prompt(game)) == expected
    catalog = catalog_from_candidates(game.candidates)
    assert public_prompt(game, catalog=catalog) == public_prompt(game)


def test_catalog_questions_are_listed_in_catalog_order(mixed_game: GameSpec) -> None:
    prompt = public_prompt(mixed_game, catalog=MIXED_CATALOG)
    assert _question_lines(prompt) == ["Q0: is hair true?", "Q1: is legs 0?", "Q2: is legs 4?"]


def test_table_with_numbers_needs_a_catalog(mixed_game: GameSpec) -> None:
    """Without a catalog a Zoo-like table must fail loudly, not show the old numbering."""
    with pytest.raises(ValueError, match="question_catalog"):
        public_prompt(mixed_game)


def test_prompt_and_parser_mean_the_same_question(mixed_game: GameSpec) -> None:
    """Every Qi in the prompt parses to the catalog entry the prompt describes."""
    prompt = public_prompt(mixed_game, catalog=MIXED_CATALOG)
    listed = _question_lines(prompt)
    parser = QuestionIDParser(MIXED_CATALOG)
    observation = TableGameEnvironment().reset(mixed_game)
    for index, entry in enumerate(listed):
        q_id, text = entry.split(": ", 1)
        parsed = parser.parse_batch([q_id], [observation])[0]
        assert q_id == f"Q{index}"
        assert parsed.action is not None and parsed.action.predicate == MIXED_CATALOG[index]
        predicate = MIXED_CATALOG[index]
        assert predicate.attribute in text
        assert ("true" if predicate.value is True else str(predicate.value)) in text


def test_free_form_prompt_shows_definitions(mixed_game: GameSpec) -> None:
    definitions = {"hair": "has hair or fur", "legs": "number of legs"}
    prompt = public_prompt(mixed_game, free_form=True, definitions=definitions)
    assert "Attributes: hair: has hair or fur; legs: number of legs" in prompt
    assert "Questions: " not in prompt


def test_free_form_prompt_without_definitions_is_unchanged(mixed_game: GameSpec) -> None:
    """Free-form mode lists no Q-IDs, so it needs no catalog, even on a table with numbers."""
    prompt = public_prompt(mixed_game, free_form=True)
    assert "Ask one yes/no question." in prompt and "Attributes:" not in prompt


def test_free_form_definitions_must_cover_every_column(mixed_game: GameSpec) -> None:
    with pytest.raises(ValueError, match="legs"):
        public_prompt(mixed_game, free_form=True, definitions={"hair": "has hair or fur"})


def test_fixture_training_games_are_unchanged() -> None:
    run = RunConfig(dataset_path=str(ROOT / "tests/fixtures/animals.json"), game_count=3)
    games, catalog, definitions = load_training_games(run)
    expected = load_games(Path(run.dataset_path), seed=run.game_seed, count=3, max_moves=6)
    assert games == expected
    assert catalog is None and definitions is None


@pytest.fixture(scope="module")
def built_zoo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("zoo")
    for relative in ("configs/datasets/uci_zoo.json", "data/raw/zoo.data"):
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_bytes((ROOT / relative).read_bytes())
    protocol = DataProtocol(split_sizes={"train": 20, "dev": 10, "test": 10}, reserved_games=5)
    assert build_data(protocol, root)["checks_passed"]
    return root


def _zoo_run(root: Path, **changes: Any) -> RunConfig:
    run = RunConfig(
        dataset_path=str(root / "data/manifests/uci_zoo/games.jsonl"),
        profile_audit_path=str(root / "data/processed/uci_zoo/profile_audit.json"),
        game_count=5,
        max_moves=20,
    )
    return replace(run, **changes)


def test_zoo_training_games_carry_the_catalog(built_zoo: Path) -> None:
    from game_environment.profiles import load_audit

    run = _zoo_run(built_zoo)
    games, catalog, definitions = load_training_games(run)
    _, schema = load_audit(Path(str(run.profile_audit_path)))
    assert catalog == question_catalog(schema)
    assert definitions == {a.name: a.definition for a in schema.attributes}
    assert len(games) == 5
    assert all(g.game_id.startswith("train-c16-") and g.max_moves == 20 for g in games)
    assert all(len(g.candidates) == 16 for g in games)
    # The prompt now lists the catalog, including the legs questions.
    assert "\nQ12: is legs 0?\n" in public_prompt(games[0], catalog=catalog)


def test_zoo_training_games_respect_split_and_size(built_zoo: Path) -> None:
    games, _, _ = load_training_games(_zoo_run(built_zoo, split="dev", candidate_count=32))
    assert all(g.game_id.startswith("dev-c32-") and len(g.candidates) == 32 for g in games)


def test_zoo_needs_more_games_than_requested_fails(built_zoo: Path) -> None:
    with pytest.raises(ValueError, match="only 20"):
        load_training_games(_zoo_run(built_zoo, game_count=21))


def test_zoo_manifest_requires_the_profile_audit() -> None:
    with pytest.raises(ValueError, match="profile_audit_path"):
        RunConfig(dataset_path="data/manifests/uci_zoo/games.jsonl")


def test_unknown_variant_is_rejected() -> None:
    with pytest.raises(ValueError, match="variant"):
        RunConfig(variant="masked")
