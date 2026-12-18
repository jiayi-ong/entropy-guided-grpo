"""Check the audit row format, the label rules, the overlap check and the scoring."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from baselines_sft.catalog import question_catalog
from contracts import Action, ParseAttempt, ParseResult, Predicate
from game_environment.dataset import Schema, load_dataset, load_spec
from parser.audit import (
    AUDIT_CATEGORIES,
    AUDIT_STATUSES,
    AuditRow,
    check_no_overlap,
    load_audit_rows,
    score_result,
    summarise,
    unreviewed_ids,
)

ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "data" / "parser_audit"
HAIR = {"attribute": "hair", "value": True, "operator": "eq", "negated": False}


@pytest.fixture(scope="module")
def catalog() -> list[Predicate]:
    _, schema, _ = load_dataset(load_spec(ROOT / "configs" / "datasets" / "uci_zoo.json"), ROOT)
    assert isinstance(schema, Schema)
    return question_catalog(schema)


def make_row(row_id: str = "dev-001", **changes: object) -> dict[str, object]:
    row: dict[str, object] = {
        "id": row_id,
        "question": "Does it have fur?",
        "expected_status": "valid",
        "expected_predicate": dict(HAIR),
        "category": "paraphrase",
        "author": "tester",
        "reviewer": None,
    }
    row.update(changes)
    return row


def write_rows(directory: Path, rows: list[dict[str, object]], name: str = "dev.jsonl") -> Path:
    path = directory / name
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_constants_match_the_guide() -> None:
    assert AUDIT_STATUSES == {"valid", "invalid", "unsupported", "ambiguous"}
    assert AUDIT_CATEGORIES == {
        "paraphrase",
        "negation",
        "legs",
        "unsupported",
        "ambiguous",
        "not-yes-no",
        "comparison",
        "guess-like",
        "combined",
    }


def test_loads_valid_and_non_valid_rows(tmp_path: Path, catalog: list[Predicate]) -> None:
    rows = [
        make_row("dev-001"),
        make_row(
            "dev-002",
            question="Is it a mammal?",
            expected_status="unsupported",
            expected_predicate=None,
            category="unsupported",
            reviewer="sam",
        ),
    ]
    loaded = load_audit_rows(write_rows(tmp_path, rows), catalog)
    assert loaded[0] == AuditRow(
        "dev-001",
        "Does it have fur?",
        "valid",
        Predicate("hair", True, "eq", False),
        "paraphrase",
        "tester",
        None,
    )
    assert loaded[1].expected_predicate is None and loaded[1].reviewer == "sam"


def test_negated_and_legs_predicates_are_legal(tmp_path: Path, catalog: list[Predicate]) -> None:
    rows = [
        make_row("dev-001", expected_predicate={**HAIR, "negated": True}),
        make_row(
            "dev-002",
            expected_predicate={"attribute": "legs", "value": 0, "operator": "eq", "negated": True},
            category="legs",
        ),
    ]
    loaded = load_audit_rows(write_rows(tmp_path, rows), catalog)
    assert loaded[0].expected_predicate == Predicate("hair", True, "eq", True)
    assert loaded[1].expected_predicate == Predicate("legs", 0, "eq", True)


def expect_error(
    tmp_path: Path, catalog: list[Predicate], rows: list[dict[str, object]], *fragments: str
) -> None:
    path = write_rows(tmp_path, rows)
    with pytest.raises(ValueError) as info:
        load_audit_rows(path, catalog)
    message = str(info.value)
    assert "dev.jsonl" in message
    for fragment in fragments:
        assert fragment in message


def test_invalid_json_names_file_and_line(tmp_path: Path, catalog: list[Predicate]) -> None:
    path = tmp_path / "dev.jsonl"
    path.write_text(json.dumps(make_row()) + "\n{not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"dev\.jsonl.*line 2"):
        load_audit_rows(path, catalog)


def test_blank_line_is_rejected(tmp_path: Path, catalog: list[Predicate]) -> None:
    path = tmp_path / "dev.jsonl"
    path.write_text(json.dumps(make_row()) + "\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        load_audit_rows(path, catalog)


def test_missing_field(tmp_path: Path, catalog: list[Predicate]) -> None:
    row = make_row()
    del row["author"]
    expect_error(tmp_path, catalog, [row], "line 1", "missing", "author")


def test_extra_field(tmp_path: Path, catalog: list[Predicate]) -> None:
    expect_error(tmp_path, catalog, [make_row(notes="x")], "line 1", "unexpected", "notes")


def test_unknown_category(tmp_path: Path, catalog: list[Predicate]) -> None:
    expect_error(tmp_path, catalog, [make_row(category="trivia")], "line 1", "category", "trivia")


def test_failed_is_not_an_audit_status(tmp_path: Path, catalog: list[Predicate]) -> None:
    row = make_row(expected_status="failed", expected_predicate=None)
    expect_error(tmp_path, catalog, [row], "line 1", "status", "failed")


def test_duplicate_id(tmp_path: Path, catalog: list[Predicate]) -> None:
    rows = [make_row("dev-001"), make_row("dev-001", question="Can it fly?")]
    expect_error(tmp_path, catalog, rows, "line 2", "duplicate", "dev-001")


@pytest.mark.parametrize(
    ("name", "row_id"),
    [("dev.jsonl", "final-001"), ("final.jsonl", "dev-001"), ("examples.jsonl", "dev-001")],
)
def test_id_prefix_must_match_file(
    tmp_path: Path, catalog: list[Predicate], name: str, row_id: str
) -> None:
    path = write_rows(tmp_path, [make_row(row_id)], name)
    with pytest.raises(ValueError, match=name):
        load_audit_rows(path, catalog)


@pytest.mark.parametrize(
    ("name", "row_id"),
    [("final.jsonl", "final-001"), ("examples.jsonl", "example-001")],
)
def test_matching_prefixes_load(
    tmp_path: Path, catalog: list[Predicate], name: str, row_id: str
) -> None:
    assert load_audit_rows(write_rows(tmp_path, [make_row(row_id)], name), catalog)


def test_unknown_file_name_is_rejected(tmp_path: Path, catalog: list[Predicate]) -> None:
    path = write_rows(tmp_path, [make_row("x-001")], "other.jsonl")
    with pytest.raises(ValueError, match="other.jsonl"):
        load_audit_rows(path, catalog)


def test_valid_row_needs_a_predicate(tmp_path: Path, catalog: list[Predicate]) -> None:
    expect_error(tmp_path, catalog, [make_row(expected_predicate=None)], "line 1", "predicate")


@pytest.mark.parametrize("status", ["invalid", "unsupported", "ambiguous"])
def test_non_valid_row_must_not_have_a_predicate(
    tmp_path: Path, catalog: list[Predicate], status: str
) -> None:
    expect_error(tmp_path, catalog, [make_row(expected_status=status)], "line 1", "predicate")


@pytest.mark.parametrize(
    "predicate",
    [
        {**HAIR, "value": False},  # must be written as value true with negated true
        {**HAIR, "operator": "gt"},
        {"attribute": "legs", "value": True, "operator": "eq", "negated": False},
        {"attribute": "legs", "value": 1, "operator": "eq", "negated": False},
        {"attribute": "legs", "value": 4.0, "operator": "eq", "negated": False},
        {"attribute": "hair", "value": 1, "operator": "eq", "negated": False},
        {**HAIR, "negated": "no"},
        {"attribute": "stripes", "value": True, "operator": "eq", "negated": False},
        {"attribute": "legs", "value": 3, "operator": "eq", "negated": False},
        {"attribute": "hair", "value": True, "operator": "eq"},
        {**HAIR, "extra": 1},
    ],
)
def test_bad_predicates_are_rejected(
    tmp_path: Path, catalog: list[Predicate], predicate: dict[str, object]
) -> None:
    expect_error(tmp_path, catalog, [make_row(expected_predicate=predicate)], "line 1")


def test_empty_question_is_rejected(tmp_path: Path, catalog: list[Predicate]) -> None:
    expect_error(tmp_path, catalog, [make_row(question="  ")], "line 1", "question")


def test_reviewer_must_be_text_or_null(tmp_path: Path, catalog: list[Predicate]) -> None:
    expect_error(tmp_path, catalog, [make_row(reviewer=3)], "line 1", "reviewer")


def row_with(row_id: str, question: str) -> AuditRow:
    return AuditRow(row_id, question, "ambiguous", None, "ambiguous", "t", None)


def test_overlap_ignores_case_and_spacing() -> None:
    dev = [row_with("dev-001", "Is it big?"), row_with("dev-002", "Can it fly?")]
    final = [row_with("final-001", "  is   IT big?  "), row_with("final-002", "Is it small?")]
    with pytest.raises(ValueError, match="dev-001.*final-001"):
        check_no_overlap(dev, final)


def test_no_overlap_passes() -> None:
    check_no_overlap([row_with("dev-001", "Is it big?")], [row_with("final-001", "Is it tiny?")])


def parsed_valid(predicate: Predicate) -> ParseResult:
    return ParseResult("valid", Action(predicate=predicate))


def valid_row() -> AuditRow:
    return AuditRow(
        "dev-001",
        "Does it have fur?",
        "valid",
        Predicate("hair", True, "eq", False),
        "paraphrase",
        "t",
        None,
    )


def failed(stage: str, code: str | None = None, status: int | None = None) -> ParseResult:
    attempt = ParseAttempt(1, 0.1, stage, code, status)
    return ParseResult("failed", message="x", attempts=(attempt,))


def test_score_correct_valid() -> None:
    record = score_result(valid_row(), parsed_valid(Predicate("hair", True, "eq", False)))
    assert record["schema_valid"] is True
    assert record["semantically_correct"] is True
    assert record["error_cause"] is None
    assert record["id"] == "dev-001" and record["category"] == "paraphrase"
    assert record["expected_status"] == record["actual_status"] == "valid"
    assert (
        record["expected_predicate"]
        == record["actual_predicate"]
        == {
            "attribute": "hair",
            "value": True,
            "operator": "eq",
            "negated": False,
        }
    )


def test_score_wrong_predicate_is_wrong_meaning() -> None:
    record = score_result(valid_row(), parsed_valid(Predicate("hair", True, "eq", True)))
    assert record["schema_valid"] is True
    assert record["semantically_correct"] is False
    assert record["error_cause"] == "wrong_meaning"


def test_score_wrong_status_is_wrong_meaning() -> None:
    record = score_result(valid_row(), ParseResult("ambiguous"))
    assert record["semantically_correct"] is False
    assert record["error_cause"] == "wrong_meaning"
    assert record["actual_predicate"] is None


def test_score_guess_action_is_not_a_correct_predicate() -> None:
    result = ParseResult("valid", Action(guess_id="G1"))
    record = score_result(valid_row(), result)
    assert record["semantically_correct"] is False
    assert record["actual_predicate"] is None


def test_score_matching_non_valid_status() -> None:
    row = AuditRow("dev-002", "Is it a mammal?", "unsupported", None, "unsupported", "t", None)
    record = score_result(row, ParseResult("unsupported"))
    assert record["semantically_correct"] is True and record["error_cause"] is None


@pytest.mark.parametrize(
    ("result", "cause"),
    [
        (failed("request", "not_found_error", 404), "http_or_config"),
        (failed("service", "rate_limit_error", 429), "timeout_or_rate_limit"),
        (failed("service", "overloaded_error", 529), "timeout_or_rate_limit"),
        (failed("transport", "ReadTimeout"), "timeout_or_rate_limit"),
        (failed("output_validation", "invalid_json", 200), "malformed_output"),
        (failed("output_validation", "schema_validation_error", 200), "malformed_output"),
        (failed("something_new", "odd"), "parser_failure"),
        (ParseResult("failed", message="no key"), "http_or_config"),
    ],
)
def test_score_failed_parser_causes(result: ParseResult, cause: str) -> None:
    record = score_result(valid_row(), result)
    assert record["schema_valid"] is False
    assert record["semantically_correct"] is False
    assert record["actual_status"] == "failed"
    assert record["error_cause"] == cause


def test_score_uses_the_last_attempt() -> None:
    first = ParseAttempt(1, 0.1, "service", "rate_limit_error", 429)
    last = ParseAttempt(2, 0.1, "output_validation", "invalid_json", 200)
    result = ParseResult("failed", message="x", attempts=(first, last))
    assert score_result(valid_row(), result)["error_cause"] == "malformed_output"


def record(
    category: str, correct: bool, schema_valid: bool = True, cause: str | None = None
) -> dict[str, object]:
    return {
        "category": category,
        "semantically_correct": correct,
        "schema_valid": schema_valid,
        "error_cause": cause,
    }


def test_summarise_counts_and_gate() -> None:
    records = [record("legs", True)] * 18 + [
        record("negation", False, cause="wrong_meaning"),
        record("negation", False, schema_valid=False, cause="malformed_output"),
    ]
    summary = summarise(records)
    assert summary["n"] == 20
    assert summary["schema_validity_rate"] == pytest.approx(0.95)
    assert summary["semantic_accuracy"] == pytest.approx(0.9)
    assert summary["per_category"] == {
        "legs": {"n": 18, "accuracy": 1.0},
        "negation": {"n": 2, "accuracy": 0.0},
    }
    assert summary["error_causes"] == {"wrong_meaning": 1, "malformed_output": 1}
    assert summary["passes_gate_g1"] is False


def test_summarise_gate_boundary_is_inclusive() -> None:
    records = [record("legs", True)] * 19 + [record("legs", False, cause="wrong_meaning")]
    assert summarise(records)["passes_gate_g1"] is True


def test_summarise_rejects_empty() -> None:
    with pytest.raises(ValueError, match="empty"):
        summarise([])


def test_examples_file_loads(catalog: list[Predicate]) -> None:
    rows = load_audit_rows(AUDIT_DIR / "examples.jsonl", catalog)
    assert len(rows) == 9
    assert {row.category for row in rows} == AUDIT_CATEGORIES


@pytest.mark.skipif(
    not (AUDIT_DIR / "dev.jsonl").exists(), reason="dev.jsonl has not been written yet"
)
def test_dev_file_loads(catalog: list[Predicate]) -> None:
    assert load_audit_rows(AUDIT_DIR / "dev.jsonl", catalog)


@pytest.mark.skipif(
    not (AUDIT_DIR / "final.jsonl").exists(), reason="final.jsonl has not been written yet"
)
def test_final_file_loads(catalog: list[Predicate]) -> None:
    assert load_audit_rows(AUDIT_DIR / "final.jsonl", catalog)


@pytest.mark.skipif(
    not (AUDIT_DIR / "dev.jsonl").exists() or not (AUDIT_DIR / "final.jsonl").exists(),
    reason="dev.jsonl and final.jsonl are both needed for the overlap check",
)
def test_dev_and_final_do_not_overlap(catalog: list[Predicate]) -> None:
    check_no_overlap(
        load_audit_rows(AUDIT_DIR / "dev.jsonl", catalog),
        load_audit_rows(AUDIT_DIR / "final.jsonl", catalog),
    )


def test_score_boolean_value_does_not_match_integer_legs() -> None:
    row = AuditRow(
        "dev-003",
        "Does it have no legs?",
        "valid",
        Predicate("legs", 0, "eq", False),
        "legs",
        "t",
        None,
    )
    record = score_result(row, parsed_valid(Predicate("legs", False, "eq", False)))
    assert record["semantically_correct"] is False
    assert record["error_cause"] == "wrong_meaning"


def test_request_stage_wins_over_timeout_like_code() -> None:
    record = score_result(valid_row(), failed("request", "http_408", 408))
    assert record["error_cause"] == "http_or_config"


def test_summarise_includes_failed_records_in_categories() -> None:
    records = [
        record("legs", True),
        record("legs", False, schema_valid=False, cause="timeout_or_rate_limit"),
        record("negation", True),
        record("negation", False, schema_valid=False, cause="malformed_output"),
        record("negation", False, schema_valid=False, cause="malformed_output"),
    ]
    summary = summarise(records)
    assert summary["per_category"] == {
        "legs": {"n": 2, "accuracy": 0.5},
        "negation": {"n": 3, "accuracy": pytest.approx(1 / 3)},
    }
    assert summary["error_causes"] == {"timeout_or_rate_limit": 1, "malformed_output": 2}
    assert summary["schema_validity_rate"] == pytest.approx(0.4)
    assert summary["semantic_accuracy"] == pytest.approx(0.4)


def test_unreviewed_ids_lists_missing_and_empty_reviewers(
    tmp_path: Path, catalog: list[Predicate]
) -> None:
    rows = [
        make_row("dev-001", reviewer="second-person"),
        make_row("dev-002", question="Is it hairy?", reviewer=None),
    ]
    loaded = load_audit_rows(write_rows(tmp_path, rows), catalog)
    # The loader rejects an empty reviewer, so build that row directly.
    loaded.append(replace(loaded[1], id="dev-003", reviewer=""))
    assert unreviewed_ids(loaded) == ["dev-002", "dev-003"]
    assert unreviewed_ids(loaded[:1]) == []
