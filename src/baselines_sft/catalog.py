"""Fixed equality-question catalog shared by the parser, controllers, and SFT data.

The order of the list returned by `question_catalog` defines the Q-numbers: Q1 is the
first entry, Q2 the second, and so on. Boolean attributes come first-to-last in schema
order with one `eq True` question each. A numeric attribute (legs) contributes one
`eq <value>` question per domain value, in ascending order, at the position of the
attribute in the schema. Changing this order changes every Q-number, so do not reorder.
"""

from dataclasses import replace

from contracts import Predicate, Scalar
from game_environment.dataset import Schema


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
        ValueError: If any value in any row is not a bool.
    """
    for row in candidates.values():
        if not all(type(value) is bool for value in row.values()):
            raise ValueError("Only all-Boolean tables are allowed; use question_catalog(schema)")
    first_row = next(iter(candidates.values()))
    return [Predicate(column, True) for column in first_row]


def canonical_predicate(predicate: Predicate) -> Predicate:
    """Rewrite `eq False` as `eq True` with the negation flag flipped.

    "Does it not have hair?" and "Does it have hair?" with negation are the same
    question, so both are stored in one form. Any other predicate is returned unchanged.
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
            question on an attribute other than legs. Controllers only ask positive
            catalog questions.
    """
    if predicate.negated:
        raise ValueError(f"Cannot render a negated predicate: {predicate}")
    if type(predicate.value) is bool:
        if predicate.value is not True:
            raise ValueError(f"Cannot render an eq False predicate: {predicate}")
        return f"Is it true that it {definitions[predicate.attribute]}?"
    if predicate.attribute == "legs":
        return f"Does it have exactly {predicate.value} legs?"
    raise ValueError(f"Only legs has a numeric question, got {predicate.attribute}")
