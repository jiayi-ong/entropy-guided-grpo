"""Question catalog: the fixed equality-question language and its Q-numbering."""

from pathlib import Path

import pytest

from baselines_sft.catalog import (
    canonical_predicate,
    catalog_from_candidates,
    question_catalog,
    question_text,
)
from contracts import GameSpec, Predicate
from game_environment.dataset import Schema, load_dataset, load_spec
from game_environment.environment import TableGameEnvironment
from game_environment.manifests import DataProtocol, build_data, load_manifest, to_game_spec
from game_environment.profiles import load_audit
from parser.deterministic import QuestionIDParser

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "configs" / "datasets" / "uci_zoo.json"


@pytest.fixture(scope="module")
def zoo_schema() -> Schema:
    _, schema, _ = load_dataset(load_spec(SPEC), ROOT)
    return schema


@pytest.fixture(scope="module")
def zoo_spec(tmp_path_factory: pytest.TempPathFactory) -> GameSpec:
    """One anonymous Zoo game built the same way as in test_dataset.py."""
    root = tmp_path_factory.mktemp("built")
    for relative in ("configs/datasets/uci_zoo.json", "data/raw/zoo.data"):
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_bytes((ROOT / relative).read_bytes())
    protocol = DataProtocol(split_sizes={"train": 20, "dev": 10, "test": 10}, reserved_games=5)
    summary = build_data(protocol, root)
    assert summary["checks_passed"], summary["problems"]
    profiles, schema = load_audit(root / "data/processed/uci_zoo/profile_audit.json")
    game = load_manifest(root / "data/manifests/uci_zoo/games.jsonl")[0]
    return to_game_spec(game, profiles, schema, variant="anonymous", max_moves=20)


def test_zoo_catalog_has_21_questions_in_schema_order(zoo_schema: Schema) -> None:
    catalog = question_catalog(zoo_schema)
    assert len(catalog) == 21
    legs = [p.value for p in catalog if p.attribute == "legs"]
    assert legs == [0, 2, 4, 5, 6, 8] and all(type(v) is int for v in legs)
    assert [p.attribute for p in catalog if p.attribute != "legs"] == [
        n for n in zoo_schema.names if n != "legs"
    ]
    assert all(p.value is True for p in catalog if p.attribute != "legs")
    assert all(p.operator == "eq" and not p.negated for p in catalog)


def test_fixture_catalog_matches_column_numbering(game: GameSpec) -> None:
    assert catalog_from_candidates(game.candidates) == [
        Predicate(f"attribute_{i}", True) for i in range(5)
    ]


def test_catalog_from_candidates_rejects_numeric_columns() -> None:
    with pytest.raises(ValueError, match="question_catalog"):
        catalog_from_candidates({"a": {"legs": 4}, "b": {"legs": 0}})


def test_catalog_from_candidates_rejects_empty_table() -> None:
    with pytest.raises(ValueError, match="empty"):
        catalog_from_candidates({})


def test_catalog_from_candidates_rejects_rows_with_different_columns() -> None:
    with pytest.raises(ValueError, match="columns"):
        catalog_from_candidates({"a": {"x": True, "y": False}, "b": {"x": True, "z": False}})


@pytest.mark.parametrize(
    "given, expected",
    [
        (Predicate("hair", False), Predicate("hair", True, negated=True)),
        (Predicate("hair", False, negated=True), Predicate("hair", True)),
        (Predicate("hair", True, negated=True), Predicate("hair", True, negated=True)),
        (Predicate("legs", 0, negated=True), Predicate("legs", 0, negated=True)),
    ],
)
def test_canonical_predicate(given: Predicate, expected: Predicate) -> None:
    assert canonical_predicate(given) == expected


def test_question_text() -> None:
    defs = {"hair": "has hair or fur", "legs": "number of legs"}
    assert question_text(Predicate("legs", 4), defs) == "Does it have exactly 4 legs?"
    assert question_text(Predicate("hair", True), defs) == "Is it true that it has hair or fur?"


def test_question_text_rejects_negated_and_other_numeric() -> None:
    defs = {"hair": "has hair or fur", "tail": "has a tail"}
    with pytest.raises(ValueError, match="negated"):
        question_text(Predicate("hair", True, negated=True), defs)
    with pytest.raises(ValueError, match="legs"):
        question_text(Predicate("tail", 3), defs)


def test_q_id_for_four_legs_is_answered_correctly_on_zoo(
    zoo_spec: GameSpec, zoo_schema: Schema
) -> None:
    catalog = question_catalog(zoo_schema)
    q = catalog.index(Predicate("legs", 4))
    env = TableGameEnvironment()
    obs = env.reset(zoo_spec)
    parsed = QuestionIDParser(catalog).parse_batch([f"Q{q}"], [obs])[0]
    assert parsed.action is not None
    assert parsed.action.predicate == Predicate("legs", 4)
    expected = "yes" if zoo_spec.candidates[zoo_spec.target_id]["legs"] == 4 else "no"
    assert env.step(parsed).transition.feedback == expected


def test_q_id_out_of_range_is_unsupported(zoo_spec: GameSpec, zoo_schema: Schema) -> None:
    obs = TableGameEnvironment().reset(zoo_spec)
    parser = QuestionIDParser(question_catalog(zoo_schema))
    assert parser.parse_batch(["Q21"], [obs])[0].status == "unsupported"


def test_id_parser_without_catalog_refuses_zoo_table(zoo_spec: GameSpec) -> None:
    obs = TableGameEnvironment().reset(zoo_spec)
    with pytest.raises(ValueError, match="question_catalog"):
        QuestionIDParser().parse_batch(["Q0"], [obs])
