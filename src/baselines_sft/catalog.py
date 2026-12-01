"""Fixed equality-question catalog shared by the parser, controllers, and SFT data.

The order of the list returned by `question_catalog` defines the Q-numbers: Q0 is the
first entry, Q1 the second, and so on. Boolean attributes come first-to-last in schema
order with one `eq True` question each. A numeric attribute (legs) contributes one
`eq <value>` question per domain value, in ascending order, at the position of the
attribute in the schema. Changing this order changes every Q-number, so do not reorder.
"""

from dataclasses import replace

from contracts import Predicate, Scalar
from game_environment.dataset import Schema

# Question wording for each numeric attribute that may appear in the catalog.
NUMERIC_QUESTION_TEMPLATES: dict[str, str] = {"legs": "Does it have exactly {value} legs?"}


def question_catalog(schema: Schema) -> list[Predicate]:
    """Build the ordered question list for a schema.

    Args:
        schema: Dataset schema with Boolean and integer-valued numeric attributes.

    Returns:
        One `Predicate(name, True)` per Boolean attribute and one `Predicate(name, k)`
        per domain value `k` of each numeric attribute, in schema order.

    Raises:
        ValueError: If an attribute has a type other than boolean or numeric.
    """
    catalog: list[Predicate] = []
    for attribute in schema.attributes:
        if attribute.type == "boolean":
            catalog.append(Predicate(attribute.name, True))
        elif attribute.type == "numeric":
            for value in sorted(attribute.domain):
                assert float(value).is_integer(), f"{attribute.name} has non-integer value {value}"
                catalog.append(Predicate(attribute.name, int(value)))
        else:
            raise ValueError(f"Unsupported attribute type {attribute.type!r} for {attribute.name}")
    return catalog


def catalog_from_candidates(candidates: dict[str, dict[str, Scalar]]) -> list[Predicate]:
    """Build the catalog for a table that has no Schema (the CI fixture).

    Args:
        candidates: Candidate ID to attribute values. Columns are numbered in the order
            they appear in the first row.

    Returns:
        One `Predicate(column, True)` per column.

    Raises:
        ValueError: If the table is empty, if any row has different column names (or a
            different column order) than the first row, or if any value is not a bool.
    """
    if not candidates:
        raise ValueError("Cannot build a catalog from an empty candidate table")
    first_row = next(iter(candidates.values()))
    expected_columns = list(first_row)
    for candidate_id, row in candidates.items():
        if list(row) != expected_columns:
            raise ValueError(
                f"Row {candidate_id!r} has columns {list(row)}, "
                f"but the first row has columns {expected_columns}"
            )
    for row in candidates.values():
        if not all(type(value) is bool for value in row.values()):
            raise ValueError("Only all-Boolean tables are allowed; use question_catalog(schema)")
    return [Predicate(column, True) for column in first_row]


def canonical_predicate(predicate: Predicate) -> Predicate:
    """Rewrite `eq False` as `eq True` with the negation flag flipped.

    "Does it not have hair?" and "Does it have hair?" with negation are the same
    question, so both are stored in one form. Any other predicate is returned unchanged.

    Args:
        predicate: The predicate to put into canonical form.

    Returns:
        A new predicate with value True and the negation flag flipped if the input was
        `eq False`; otherwise the input predicate itself.
    """
    if type(predicate.value) is bool and predicate.value is False:
        return replace(predicate, value=True, negated=not predicate.negated)
    return predicate


def question_text(predicate: Predicate, definitions: dict[str, str]) -> str:
    """Render a positive catalog question as English text.

    Args:
        predicate: A catalog predicate (not negated).
        definitions: Attribute name to its plain-English definition.

    Returns:
        The question sentence.

    Raises:
        ValueError: If the predicate is negated, is `eq False`, or is a numeric
            question on an attribute that has no entry in NUMERIC_QUESTION_TEMPLATES.
            Controllers only ask positive catalog questions.
    """
    if predicate.negated:
        raise ValueError(f"Cannot render a negated predicate: {predicate}")
    if type(predicate.value) is bool:
        if predicate.value is not True:
            raise ValueError(f"Cannot render an eq False predicate: {predicate}")
        return f"Is it true that it {definitions[predicate.attribute]}?"
    template = NUMERIC_QUESTION_TEMPLATES.get(predicate.attribute)
    if template is None:
        raise ValueError(
            f"No question template for numeric attribute {predicate.attribute!r}; "
            f"templates exist for: {sorted(NUMERIC_QUESTION_TEMPLATES)}"
        )
    return template.format(value=predicate.value)
