"""ID language: Qi asks catalog question i, Gi guesses candidate i (see baselines_sft.catalog)."""

import re

from baselines_sft.catalog import catalog_from_candidates
from contracts import Action, Observation, ParseResult, Predicate
from parser.base import QuestionParser


def parse_id(
    text: str, context: Observation, catalog: list[Predicate] | None = None
) -> ParseResult | None:
    """Return None for free-form text so the API parser can interpret it.

    Args:
        text: The model output, for example "Q3" or "G7".
        context: The current observation; its candidates define the G-IDs.
        catalog: The questions that Q-IDs index. None means one Boolean question per
            column, which `catalog_from_candidates` allows only for all-Boolean tables.
    """
    value = text.strip()
    if re.fullmatch(r"G\d+", value):
        candidates = list(context.candidates)
        index = int(value[1:])
        if index < len(candidates):
            candidate = candidates[index]
            return ParseResult("valid", Action(guess_id=candidate))
        return ParseResult("invalid", message="The guess ID is not listed.")
    if re.fullmatch(r"Q\d+", value):
        if catalog is None:
            catalog = catalog_from_candidates(context.candidates)
        index = int(value[1:])
        if index < len(catalog):
            return ParseResult("valid", Action(predicate=catalog[index]))
        return ParseResult("unsupported", message="The attribute is not listed.")
    return None


class QuestionIDParser(QuestionParser):
    """A fully local parser for CI. Free-form language is deliberately unsupported.

    Args:
        catalog: The questions that Q-IDs index. Required for Zoo games (use
            `question_catalog(schema)`); None only works on all-Boolean tables.
    """

    def __init__(self, catalog: list[Predicate] | None = None) -> None:
        self.catalog = catalog

    def parse_batch(self, texts: list[str], contexts: list[Observation]) -> list[ParseResult]:
        return [
            parse_id(text, context, self.catalog)
            or ParseResult("invalid", message="Use a Q or G ID.")
            for text, context in zip(texts, contexts, strict=True)
        ]
