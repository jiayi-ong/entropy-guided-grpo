"""Parser audit: load labelled questions, check their format, and score parser output.

The audit rows are written by people (see `data/parser_audit/README.md`). This module
only checks that the rows follow the format and label rules, and scores a parser's
answers against them. It never calls an API.
"""

import json
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from baselines_sft.catalog import canonical_predicate
from contracts import ParseResult, Predicate

AUDIT_CATEGORIES: frozenset[str] = frozenset(
    {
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
)
# A label is never "failed": that status only describes a parser that could not answer.
AUDIT_STATUSES: frozenset[str] = frozenset({"valid", "invalid", "unsupported", "ambiguous"})
AUDIT_FIELDS: frozenset[str] = frozenset(
    {"id", "question", "expected_status", "expected_predicate", "category", "author", "reviewer"}
)
PREDICATE_FIELDS: frozenset[str] = frozenset({"attribute", "value", "operator", "negated"})
# The id prefix that each file name must use, so a dev row can never sit in the final file.
ID_PREFIX_BY_FILE_STEM: dict[str, str] = {
    "dev": "dev-",
    "final": "final-",
    "examples": "example-",
}
# Gate G1: the share of audit questions the parser must interpret correctly.
GATE_G1_ACCURACY = 0.95


@dataclass(frozen=True)
class AuditRow:
    """One labelled audit question.

    Attributes:
        id: Unique id whose prefix matches the file (`dev-001`, `final-001`, ...).
        question: The question text exactly as a player would type it.
        expected_status: The correct parse status (one of `AUDIT_STATUSES`).
        expected_predicate: The correct canonical predicate when the status is valid,
            otherwise None.
        category: The kind of question (one of `AUDIT_CATEGORIES`).
        author: Who wrote the question.
        reviewer: Who checked the label, or None if nobody has yet.
    """

    id: str
    question: str
    expected_status: str
    expected_predicate: Predicate | None
    category: str
    author: str
    reviewer: str | None


def _catalog_has(catalog: list[Predicate], predicate: Predicate) -> bool:
    """Return whether the catalog holds this predicate, comparing value types exactly.

    The exact type comparison keeps True from matching the integer 1 (or the reverse).
    """
    return any(
        entry.attribute == predicate.attribute
        and type(entry.value) is type(predicate.value)
        and entry.value == predicate.value
        for entry in catalog
    )


def _parse_predicate(raw: object, catalog: list[Predicate]) -> Predicate:
    """Turn the JSON predicate of a valid row into a checked canonical Predicate.

    Args:
        raw: The decoded `expected_predicate` value.
        catalog: The executable questions (positive form only).

    Returns:
        The predicate.

    Raises:
        ValueError: If the object has missing or extra fields, a wrong type, an operator
            other than "eq", is not in canonical form, or its positive form is not in
            the catalog. Negated predicates are legal.
    """
    if not isinstance(raw, dict):
        raise ValueError(f"expected_predicate must be an object, got {raw!r}")
    fields = set(raw)
    if fields != PREDICATE_FIELDS:
        raise ValueError(
            f"expected_predicate has missing fields {sorted(PREDICATE_FIELDS - fields)} "
            f"and unexpected fields {sorted(fields - PREDICATE_FIELDS)}"
        )
    if not isinstance(raw["attribute"], str):
        raise ValueError(f"expected_predicate attribute must be text, got {raw['attribute']!r}")
    if type(raw["negated"]) is not bool:
        raise ValueError(
            f"expected_predicate negated must be true or false, got {raw['negated']!r}"
        )
    if raw["operator"] != "eq":
        raise ValueError(f"expected_predicate operator must be 'eq', got {raw['operator']!r}")
    predicate = Predicate(raw["attribute"], raw["value"], raw["operator"], raw["negated"])
    if canonical_predicate(predicate) != predicate:
        raise ValueError(
            f"expected_predicate is not canonical: write value true with negated true "
            f"instead of value false ({raw})"
        )
    if not _catalog_has(catalog, replace(predicate, negated=False)):
        raise ValueError(f"expected_predicate is not a catalog question: {raw}")
    return predicate


def _parse_row(raw: object, catalog: list[Predicate]) -> AuditRow:
    """Check one decoded JSON line and build its AuditRow (id rules are checked later).

    Args:
        raw: The decoded JSON value of one line.
        catalog: The executable questions.

    Returns:
        The row.

    Raises:
        ValueError: If the row breaks the format or label rules.
    """
    if not isinstance(raw, dict):
        raise ValueError(f"row must be a JSON object, got {type(raw).__name__}")
    fields = set(raw)
    if fields != AUDIT_FIELDS:
        raise ValueError(
            f"row has missing fields {sorted(AUDIT_FIELDS - fields)} "
            f"and unexpected fields {sorted(fields - AUDIT_FIELDS)}"
        )
    for name in ("id", "question", "author"):
        if not isinstance(raw[name], str) or not raw[name].strip():
            raise ValueError(f"{name} must be non-empty text, got {raw[name]!r}")
    if raw["reviewer"] is not None and (
        not isinstance(raw["reviewer"], str) or not raw["reviewer"].strip()
    ):
        raise ValueError(f"reviewer must be non-empty text or null, got {raw['reviewer']!r}")
    if raw["category"] not in AUDIT_CATEGORIES:
        raise ValueError(
            f"unknown category {raw['category']!r}; allowed: {sorted(AUDIT_CATEGORIES)}"
        )
    if raw["expected_status"] not in AUDIT_STATUSES:
        raise ValueError(
            f"unknown expected_status {raw['expected_status']!r}; allowed: {sorted(AUDIT_STATUSES)}"
        )
    is_valid = raw["expected_status"] == "valid"
    if is_valid != (raw["expected_predicate"] is not None):
        raise ValueError(
            "expected_predicate must be present exactly when expected_status is 'valid' "
            f"(status {raw['expected_status']!r}, predicate {raw['expected_predicate']!r})"
        )
    predicate = _parse_predicate(raw["expected_predicate"], catalog) if is_valid else None
    return AuditRow(
        raw["id"],
        raw["question"],
        raw["expected_status"],
        predicate,
        raw["category"],
        raw["author"],
        raw["reviewer"],
    )


def load_audit_rows(path: Path, catalog: list[Predicate]) -> list[AuditRow]:
    """Read an audit JSONL file and check every row against the question-writing rules.

    Args:
        path: A `dev.jsonl`, `final.jsonl` or `examples.jsonl` file. The file name
            decides which id prefix is required.
        catalog: The executable questions (positive form), for example
            `question_catalog(schema)`.

    Returns:
        The rows in file order.

    Raises:
        ValueError: If the file name is not one of the three known names, or if any line
            is blank, is not valid JSON, breaks the format or label rules, repeats an id,
            or has an id prefix that does not match the file. The message names the file
            and the line number.
    """
    prefix = ID_PREFIX_BY_FILE_STEM.get(path.stem)
    if prefix is None:
        raise ValueError(
            f"{path.name}: unknown audit file; expected one of "
            f"{sorted(f'{stem}.jsonl' for stem in ID_PREFIX_BY_FILE_STEM)}"
        )
    rows: list[AuditRow] = []
    seen_ids: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        where = f"{path.name} line {line_number}"
        if not line.strip():
            raise ValueError(f"{where}: blank line")
        try:
            row = _parse_row(json.loads(line), catalog)
        except json.JSONDecodeError as error:
            raise ValueError(f"{where}: not valid JSON ({error})") from error
        except ValueError as error:
            raise ValueError(f"{where}: {error}") from error
        if row.id in seen_ids:
            raise ValueError(f"{where}: duplicate id {row.id!r}")
        if not row.id.startswith(prefix):
            raise ValueError(f"{where}: id {row.id!r} must start with {prefix!r} in {path.name}")
        seen_ids.add(row.id)
        rows.append(row)
    return rows


def _normalise(question: str) -> str:
    """Lowercase a question and collapse runs of whitespace, for overlap comparison."""
    return " ".join(question.lower().split())


def check_no_overlap(dev: list[AuditRow], final: list[AuditRow]) -> None:
    """Check that no question text appears in both the dev and the final set.

    Questions are compared after lowercasing and collapsing whitespace. Near-copies
    with different wording are not detected; the reviewer must look for those.

    Args:
        dev: The dev rows.
        final: The final rows.

    Raises:
        ValueError: If any question appears in both sets. The message lists the id pairs.
    """
    dev_ids_by_question: dict[str, list[str]] = {}
    for row in dev:
        dev_ids_by_question.setdefault(_normalise(row.question), []).append(row.id)
    shared = [
        f"{dev_id} / {row.id} ({row.question!r})"
        for row in final
        for dev_id in dev_ids_by_question.get(_normalise(row.question), [])
    ]
    if shared:
        raise ValueError("Questions appear in both dev and final: " + "; ".join(shared))


def unreviewed_ids(rows: list[AuditRow]) -> list[str]:
    """List the rows whose label nobody has checked yet.

    Args:
        rows: Loaded audit rows.

    Returns:
        The ids, in row order, whose `reviewer` is None or an empty string. An audit run
        must not score labels that no second person has checked.
    """
    return [row.id for row in rows if not row.reviewer]


def _predicate_dict(result: ParseResult) -> dict[str, object] | None:
    """Return the question predicate a parse result would ask, or None if it has none."""
    if result.action is None or result.action.predicate is None:
        return None
    return asdict(result.action.predicate)


def _same_predicate(actual: Predicate | None, expected: Predicate | None) -> bool:
    """Compare two predicates field by field with an exact type check on the value.

    Python treats False as equal to 0 and True as equal to 1, so plain equality would let
    a Boolean legs value match an integer one. The type check removes that.

    Args:
        actual: The predicate the parser returned, or None.
        expected: The labelled predicate, or None.

    Returns:
        True only if both exist and every field matches, with identical value types.
    """
    if actual is None or expected is None:
        return False
    return (
        actual.attribute == expected.attribute
        and type(actual.value) is type(expected.value)
        and actual.value == expected.value
        and actual.operator == expected.operator
        and actual.negated == expected.negated
    )


def _failure_cause(result: ParseResult) -> str:
    """Name why the parser itself failed, from its last attempt.

    Args:
        result: A result whose status is "failed".

    Returns:
        "http_or_config" (request stage, or no attempt at all, such as a missing key),
        "timeout_or_rate_limit" (service or transport stage, or an error code with
        "rate", "timeout" or "429"), "malformed_output" (output_validation stage), or
        "parser_failure" when the stage is not one of these. The stage is checked
        first, so a request-stage failure with a timeout-like code (for example
        "http_408") is "http_or_config", not "timeout_or_rate_limit".
    """
    if not result.attempts:
        return "http_or_config"
    last = result.attempts[-1]
    code = (last.error_code or "").lower()
    if last.stage == "request":
        return "http_or_config"
    if last.stage in {"service", "transport"} or any(
        word in code for word in ("rate", "timeout", "429")
    ):
        return "timeout_or_rate_limit"
    if last.stage == "output_validation":
        return "malformed_output"
    return "parser_failure"


def score_result(row: AuditRow, result: ParseResult) -> dict[str, object]:
    """Compare one parser result with its label.

    Schema validity and semantic correctness are reported separately: a result can be
    well formed but mean the wrong thing.

    Args:
        row: The labelled question.
        result: What the parser returned for `row.question`.

    Returns:
        A JSON-friendly record with `id`, `category`, `expected_status`, `actual_status`,
        `expected_predicate`, `actual_predicate` (dicts or None), `schema_valid` (the
        parser did not fail), `semantically_correct` (status matches and, for valid, the
        predicate is exactly the expected one), and `error_cause` (None when correct,
        a parser-failure cause when the parser failed, otherwise "wrong_meaning").
    """
    actual_predicate = _predicate_dict(result)
    expected_predicate = None if row.expected_predicate is None else asdict(row.expected_predicate)
    actual_object = None if result.action is None else result.action.predicate
    correct = result.status == row.expected_status and (
        row.expected_status != "valid" or _same_predicate(actual_object, row.expected_predicate)
    )
    if correct:
        cause = None
    elif result.status == "failed":
        cause = _failure_cause(result)
    else:
        cause = "wrong_meaning"
    return {
        "id": row.id,
        "category": row.category,
        "expected_status": row.expected_status,
        "actual_status": result.status,
        "expected_predicate": expected_predicate,
        "actual_predicate": actual_predicate,
        "schema_valid": result.status != "failed",
        "semantically_correct": correct,
        "error_cause": cause,
    }


def summarise(records: list[dict[str, object]]) -> dict[str, object]:
    """Aggregate scored records into the audit table.

    Gate G1 has two halves. The accuracy half (`passes_gate_g1`, accuracy of at least
    0.95) is computed here. The other half, "no systematic legs or negation error", is
    a human judgement made by reading `per_category` and the wrong records; it is not
    computed.

    Args:
        records: Output of `score_result`, one per question.

    Returns:
        A dict with `n`, `schema_validity_rate`, `semantic_accuracy`, `per_category`
        (category to `{"n", "accuracy"}`), `error_causes` (cause to count, correct
        records excluded) and `passes_gate_g1`.

    Raises:
        ValueError: If `records` is empty.
    """
    if not records:
        raise ValueError("Cannot summarise an empty list of records")
    n = len(records)
    accuracy = sum(bool(r["semantically_correct"]) for r in records) / n
    by_category: dict[str, list[bool]] = {}
    for r in records:
        by_category.setdefault(str(r["category"]), []).append(bool(r["semantically_correct"]))
    causes = Counter(str(r["error_cause"]) for r in records if r["error_cause"] is not None)
    return {
        "n": n,
        "schema_validity_rate": sum(bool(r["schema_valid"]) for r in records) / n,
        "semantic_accuracy": accuracy,
        "per_category": {
            name: {"n": len(flags), "accuracy": sum(flags) / len(flags)}
            for name, flags in sorted(by_category.items())
        },
        "error_causes": dict(causes),
        "passes_gate_g1": accuracy >= GATE_G1_ACCURACY,
    }
