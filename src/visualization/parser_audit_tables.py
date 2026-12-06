"""Tables for reading parser-audit results, overall and one question at a time.

The input is the list of audit records the parser-audit notebook builds: the output of
`parser.audit.score_result` for each question, plus these keys added by the notebook:
`question`, `author`, `reviewer`, `message` (the parser's message), `cache_hit` and
`attempts` (the parser's API attempts, each a dict of `contracts.ParseAttempt` fields).

Scoring stays in `parser.audit`; this module only rearranges its records for reading.
"""

from dataclasses import replace
from typing import Any

import pandas as pd

from baselines_sft.catalog import question_text
from contracts import Predicate
from visualization.rollout_tables import predicate_label

# The predicate fields compared when a valid question was read with the wrong meaning,
# with the name used for each in the mismatch kind.
PREDICATE_FIELD_NAMES: dict[str, str] = {
    "attribute": "attribute",
    "value": "value",
    "operator": "operator",
    "negated": "negation",
}


def _as_predicate(saved: dict[str, Any] | None) -> Predicate | None:
    """Rebuild a predicate from its saved dict, or return None."""
    return None if saved is None else Predicate(**saved)


def interpretation_label(
    status: str, predicate: dict[str, Any] | None, catalog: list[Predicate]
) -> str:
    """Write one parser interpretation as short text.

    Args:
        status: The parse status.
        predicate: The predicate as a dict, or None.
        catalog: The question catalog, for the Q-numbers.

    Returns:
        "valid: Q7: legs = 0" for a question, otherwise the status alone.
    """
    parsed = _as_predicate(predicate)
    return status if parsed is None else f"{status}: {predicate_label(parsed, catalog)}"


def mismatch_kind(record: dict[str, Any]) -> str:
    """Say how a parser answer differs from its label.

    Args:
        record: One audit record.

    Returns:
        "correct"; "parser failed" (no answer at all); "wrong status" (for example
        "valid" where "unsupported" was expected); or, when both statuses are "valid",
        the predicate fields that differ joined by "+", such as "value" or
        "attribute+value". A value of a different type (True where 1 was expected) is
        a value difference, as in `parser.audit`.
    """
    if record["semantically_correct"]:
        return "correct"
    if record["actual_status"] == "failed":
        return "parser failed"
    if record["actual_status"] != record["expected_status"]:
        return "wrong status"
    expected, actual = record["expected_predicate"], record["actual_predicate"]
    assert expected is not None and actual is not None, record["id"]
    different = []
    for field, name in PREDICATE_FIELD_NAMES.items():
        same_type = type(expected[field]) is type(actual[field])
        if not same_type or expected[field] != actual[field]:
            different.append(name)
    assert different, f"{record['id']} is marked wrong but its predicates are equal."
    return "+".join(different)


def audit_table(records: list[dict[str, Any]], catalog: list[Predicate]) -> pd.DataFrame:
    """One row per audit question, with expected and actual interpretations as text.

    Args:
        records: The audit records.
        catalog: The question catalog, for the Q-numbers.

    Returns:
        Columns: id, category, question, expected, actual, correct, mismatch,
        error_cause, message, cache_hit, attempts (the number of API attempts).
    """
    return pd.DataFrame(
        [
            {
                "id": record["id"],
                "category": record["category"],
                "question": record["question"],
                "expected": interpretation_label(
                    record["expected_status"], record["expected_predicate"], catalog
                ),
                "actual": interpretation_label(
                    record["actual_status"], record["actual_predicate"], catalog
                ),
                "correct": record["semantically_correct"],
                "mismatch": mismatch_kind(record),
                "error_cause": record["error_cause"],
                "message": record["message"],
                "cache_hit": record["cache_hit"],
                "attempts": len(record["attempts"]),
            }
            for record in records
        ]
    )


def status_crosstab(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Count questions by expected status (rows) and the parser's status (columns).

    Correct answers sit on the diagonal. A "valid" to "valid" cell counts every valid
    answer, including ones with the wrong predicate; `mismatch_counts` separates those.

    Args:
        records: The audit records.

    Returns:
        The counts, with row and column totals.
    """
    frame = pd.DataFrame(records)
    return pd.crosstab(
        frame["expected_status"].rename("expected"),
        frame["actual_status"].rename("parser"),
        margins=True,
        margins_name="total",
    )


def mismatch_counts(table: pd.DataFrame) -> pd.DataFrame:
    """Count wrong answers by category (rows) and kind of mismatch (columns).

    This is the table for the second half of gate G1: a systematic error on the "legs"
    or "negation" categories shows up as a concentrated row here.

    Args:
        table: The output of `audit_table`.

    Returns:
        The counts of wrong answers only, with row and column totals. Empty when every
        answer is correct.
    """
    wrong = table[~table["correct"]]
    if wrong.empty:
        return pd.DataFrame()
    return pd.crosstab(wrong["category"], wrong["mismatch"], margins=True, margins_name="total")


def question_detail(
    record: dict[str, Any], catalog: list[Predicate], definitions: dict[str, str]
) -> pd.DataFrame:
    """Expected against actual interpretation of one audit question.

    Args:
        record: One audit record.
        catalog: The question catalog, for the Q-numbers.
        definitions: Attribute name to its definition, for the catalog wording.

    Returns:
        Rows "status", "predicate" and "catalog question" (the wording of the positive
        catalog question, with "NOT" in front for a negated predicate); columns
        "expected" and "parser".
    """
    columns = {}
    for column, status, saved in (
        ("expected", record["expected_status"], record["expected_predicate"]),
        ("parser", record["actual_status"], record["actual_predicate"]),
    ):
        predicate = _as_predicate(saved)
        wording = ""
        if predicate is not None:
            positive = replace(predicate, negated=False)
            if positive in catalog:
                wording = ("NOT: " if predicate.negated else "") + question_text(
                    positive, definitions
                )
        columns[column] = {
            "status": status,
            "predicate": "" if predicate is None else predicate_label(predicate, catalog),
            "catalog question": wording,
        }
    return pd.DataFrame(columns)


def repeat_table(records: list[dict[str, Any]], run_labels: list[list[str]]) -> pd.DataFrame:
    """Every question's interpretation in each repeat run.

    Args:
        records: The audit records, in question order.
        run_labels: One list per repeat run, holding `interpretation_label` text for each
            question in the same order as `records`.

    Returns:
        One row per question: id, category, question, run_1, run_2, ..., and `stable`
        (True when every run gave the same interpretation).
    """
    for labels in run_labels:
        assert len(labels) == len(records), "Each repeat run must cover every question."
    rows = []
    for index, record in enumerate(records):
        row = {"id": record["id"], "category": record["category"], "question": record["question"]}
        answers = [labels[index] for labels in run_labels]
        for number, answer in enumerate(answers, start=1):
            row[f"run_{number}"] = answer
        row["stable"] = len(set(answers)) == 1
        rows.append(row)
    return pd.DataFrame(rows)
