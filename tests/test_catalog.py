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

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "configs" / "datasets" / "uci_zoo.json"


@pytest.fixture(scope="module")
def zoo_schema() -> Schema:
    _, schema, _ = load_dataset(load_spec(SPEC), ROOT)
    return schema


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
