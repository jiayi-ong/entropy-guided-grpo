"""One small frontier API adapter: Anthropic Messages with local validation.

Other providers should implement QuestionParser and return the same records.
Keep provider request/response details out of the game and trainer.
"""

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import httpx

from baselines_sft.catalog import canonical_predicate, catalog_from_candidates, question_text
from contracts import Action, Observation, ParseAttempt, ParseResult, Predicate
from game_environment.dataset import OPS_BY_TYPE
from integration.artifacts import fingerprint, load_json, write_json
from parser.base import QuestionParser
from parser.deterministic import parse_id

# Bump this whenever the prompt text or its inputs change, so cached replies made with an
# older prompt are never reused.
PARSER_PROMPT_VERSION = "equality-parser-v2"
# Request settings that are frozen with the prompt version.
# No temperature is sent. Claude 4.7 and later models reject a non-default temperature with
# HTTP 400, so replies use the API's default sampling. Temperature 0 never guaranteed identical
# replies either; repeatability is measured by the repeat runs in 05_parser_audit instead.
# Thinking is turned off so the reply is only the short JSON object: thinking tokens count
# toward max_tokens and would use up the 192-token limit. The chosen parser model, Claude
# Haiku 5.5, accepts this. Models whose thinking cannot be turned off, such as Claude Opus 5.5,
# reject it with HTTP 400.
PARSER_THINKING: dict[str, str] = {"type": "disabled"}
PARSER_MAX_OUTPUT_TOKENS = 192
# Stop reasons that leave no usable answer: the reply was cut off at the output limit, or the
# model declined to answer. Sending the same request again would most likely stop the same way,
# so these are recorded under their own error code and not retried.
UNUSABLE_STOP_REASONS = frozenset({"max_tokens", "refusal"})
# Comparisons are recognized but not executable: decision D2, docs/PERSON_B_DECISIONS.md.
COMPARISON_OPERATORS = frozenset(OPS_BY_TYPE["numeric"]) - {"eq"}
# Shown in the prompt instead of a definition nobody supplied, so none is ever invented.
NO_DEFINITION = "(no definition supplied)"
PROMPT_RULES = """You turn one player question about an animal into a structured question.
You see only the public table, never the hidden animal.

Return only JSON in this shape:
{"status": "valid", "predicate": {"attribute": "hair", "operator": "eq", "value": true,
"negated": false}}

Rules:
- Return "valid" only for an exact equality question about a listed attribute, worded
  positively or negatively. Boolean attributes use the value true. Numeric attributes such
  as legs use a JSON integer, never true or false.
- Negative wording sets "negated": true. "Can it not fly?" is airborne true with negated true.
  "Does it have no legs?" is legs 0 with negated false. "Does it have legs?" means legs 0
  with negated true, so for that question return exactly:
  {"status": "valid", "predicate": {"attribute": "legs", "operator": "eq", "value": 0, "negated": true}}
- A comparison such as "more than 4 legs?" is {"status": "invalid"}, and so is a question
  that is not yes/no, such as "how many legs?".
- A concept that is not a listed attribute, such as "is it a mammal?", is
  {"status": "unsupported"}. Do not invent attributes.
- A guess written as a sentence, such as "Is it the frog?", is {"status": "invalid"}.
  Guesses must use the listed G-numbers, which do not go through you.
- A question that asks about more than one attribute at once, such as "Does it have hair
  and lay eggs?", is {"status": "invalid"}.
- A question whose meaning is unclear is {"status": "ambiguous"}.
- "aquatic" means the animal's habitat (lives in or around water), not whether it can swim.
- Never answer the question and never choose an animal."""


def system_prompt(catalog: list[Predicate], definitions: dict[str, str]) -> str:
    """Build the parser's system prompt for one question catalog.

    The prompt holds the fixed rules, then each attribute with its definition, then each
    catalog question with the attribute and value it means.

    Args:
        catalog: The executable questions, in catalog order. Boolean entries are
            `Predicate(name, True)`; numeric entries are `Predicate(name, integer)`.
        definitions: Attribute name to its plain-English definition. An empty mapping
            means no definitions are available (the CI fixture): each attribute is then
            listed by name with the text "(no definition supplied)", and no Boolean
            question sentence is written, because `question_text` needs a definition.
            Numeric questions do not need one and are still written out.

    Returns:
        The full system prompt text.

    Raises:
        ValueError: If `definitions` is not empty but lacks one or more catalog
            attributes (the message lists them, sorted).
        ValueError: If `question_text` cannot render a catalog entry.
    """
    # Check once up front so the error names every gap, not just the first one hit.
    missing = sorted({p.attribute for p in catalog} - set(definitions)) if definitions else []
    if missing:
        raise ValueError(f"definitions has no entry for catalog attributes: {missing}")
    # A numeric attribute appears once per value in the catalog but once in this list.
    attribute_lines: dict[str, str] = {}
    question_lines: list[str] = []
    for predicate in catalog:
        if predicate.attribute not in attribute_lines:
            definition = definitions[predicate.attribute] if definitions else NO_DEFINITION
            attribute_lines[predicate.attribute] = f"- {predicate.attribute}: {definition}"
        is_boolean = type(predicate.value) is bool
        if definitions or not is_boolean:
            text = question_text(predicate, definitions)
        else:
            text = NO_DEFINITION
        value = "true" if is_boolean else json.dumps(predicate.value)
        question_lines.append(f'- {text} -> attribute "{predicate.attribute}", value {value}')
    return (
        f"{PROMPT_RULES}\n\nAttributes and what they mean:\n"
        + "\n".join(attribute_lines.values())
        + "\n\nQuestions the game can run (match the player's question to one of these):\n"
        + "\n".join(question_lines)
    )


@dataclass(frozen=True)
class ApiParserConfig:
    """Limits apply per worker. Divide the shared account budget across workers."""

    model: str
    cache_dir: str
    max_concurrency: int = 2
    requests_per_minute: float = 30
    timeout_seconds: float = 30
    max_attempts: int = 2
    retry_seconds: float = 1
    max_retry_seconds: float = 60
    endpoint: str = "https://api.anthropic.com/v1/messages"
    api_key_env: str = "ANTHROPIC_API_KEY"

    def __post_init__(self) -> None:
        if not self.model or min(self.max_concurrency, self.max_attempts) < 1:
            raise ValueError("Set a model ID and positive concurrency/attempt limits.")
        if min(self.requests_per_minute, self.timeout_seconds) <= 0:
            raise ValueError("Request rate and timeout must be positive.")


def validate_payload(
    payload: object, context: Observation, catalog: list[Predicate] | None = None
) -> ParseResult:
    """Validate model output. Unsupported input differs from malformed output.

    Args:
        payload: The decoded JSON from the model.
        context: The public table the question refers to.
        catalog: The executable questions. None means one Boolean question per column,
            which `catalog_from_candidates` allows only for all-Boolean tables.

    Returns:
        A ParseResult. Comparison operators give "invalid" (decision D2). A well-formed
        value that is not in the catalog (for example legs == 3) gives "unsupported".
        A valid result always holds the canonical form (`eq False` becomes `eq True`
        with the negation flipped).

    Raises:
        ValueError: If the payload is malformed, so the caller can retry.
    """
    if catalog is None:
        catalog = catalog_from_candidates(context.candidates)
    if not isinstance(payload, dict):
        raise ValueError("The parser response must be a JSON object.")
    status = payload.get("status")
    if status in {"unsupported", "ambiguous", "invalid"}:
        return ParseResult(status, message="The API parser could not execute this question.")
    if status != "valid" or not isinstance(payload.get("predicate"), dict):
        raise ValueError("Missing status or predicate.")
    item = payload["predicate"]
    operator = item.get("operator")
    if operator in COMPARISON_OPERATORS:
        return ParseResult(
            "invalid", message="Comparison questions are not allowed; ask about an exact value."
        )
    if operator != "eq":
        raise ValueError("Only equality questions are executable.")
    attribute = item.get("attribute")
    if not isinstance(attribute, str) or any(
        attribute not in row for row in context.candidates.values()
    ):
        raise ValueError("The parser invented an attribute.")
    if type(item.get("negated")) is not bool:
        raise ValueError("Negation must be an explicit Boolean.")
    value = item.get("value")
    # bool is a subclass of int, so compare exact types to keep True out of integer legs.
    # `Predicate(attribute, True) in catalog` would also match Predicate(attribute, 1),
    # because True == 1, so the entry's value type is checked explicitly.
    is_boolean_attribute = any(
        entry.attribute == attribute and type(entry.value) is bool for entry in catalog
    )
    if type(value) is not (bool if is_boolean_attribute else int):
        raise ValueError(f"Wrong value type for {attribute}.")
    predicate = canonical_predicate(Predicate(attribute, value, "eq", item["negated"]))
    if not any(
        (predicate.attribute, predicate.value) == (entry.attribute, entry.value)
        and type(predicate.value) is type(entry.value)
        for entry in catalog
    ):
        return ParseResult(
            "unsupported", message=f"{attribute} == {value} is not a catalog question."
        )
    return ParseResult("valid", Action(predicate=predicate))


def canonical_payload(payload: dict[str, Any], result: ParseResult) -> dict[str, Any]:
    """Return the payload to cache: a valid answer is stored in canonical form.

    Args:
        payload: The JSON object the API returned, already decoded.
        result: The outcome of validating that payload.

    Returns:
        The original payload if the result is not a valid action with a predicate.
        Otherwise a new payload with status "valid" and the validated predicate
        (attribute, operator, value, negated), so equivalent answers share one cache
        entry.
    """
    if result.action is None or result.action.predicate is None:
        return payload
    predicate = result.action.predicate
    return {
        "status": "valid",
        "predicate": {
            "attribute": predicate.attribute,
            "operator": predicate.operator,
            "value": predicate.value,
            "negated": predicate.negated,
        },
    }


class ApiQuestionParser(QuestionParser):
    """Concurrent HTTP parsing with bounded retries and a persistent semantic cache."""

    def __init__(
        self,
        config: ApiParserConfig,
        *,
        transport: httpx.BaseTransport | None = None,
        catalog: list[Predicate] | None = None,
        definitions: dict[str, str] | None = None,
    ) -> None:
        """Create the parser.

        Args:
            config: Model, cache, rate, and retry settings.
            transport: HTTP transport; tests pass a mock, None uses the network.
            catalog: The executable questions. None means each request builds one Boolean
                question per column of its own table (all-Boolean tables only).
            definitions: Attribute name to plain-English definition, shown in the prompt.
                None is stored as an empty mapping, which makes the prompt say "(no
                definition supplied)" for every attribute instead of guessing. Required
                (not None, not empty) whenever `catalog` has a Boolean entry.

        Raises:
            ValueError: If `catalog` has a Boolean entry but `definitions` is None or
                empty. Without definitions the prompt cannot write the Boolean question
                sentences, so it would differ from the audited prompt.
            ValueError: If `definitions` lacks a catalog attribute (from `system_prompt`).
        """
        if (
            catalog is not None
            and not definitions
            and any(type(entry.value) is bool for entry in catalog)
        ):
            raise ValueError("pass definitions= with a catalog; the audited prompt includes them")
        self.config = config
        self.transport = transport
        self.catalog = catalog
        self.definitions: dict[str, str] = {} if definitions is None else definitions
        # With a fixed catalog the prompt never changes, so build it once.
        self._prompt = None if catalog is None else system_prompt(catalog, self.definitions)
        # Part of every cache key, so a changed prompt never reuses an older reply. With no
        # catalog the prompt is built only after the cache check (a hit must stay cheap), so
        # the rules text stands in for it: the rules plus the request's own table (already in
        # the key) and the definitions (in the key) fully determine that prompt.
        self._prompt_fingerprint = fingerprint(
            PROMPT_RULES if self._prompt is None else self._prompt
        )
        self._rate_lock = threading.Lock()
        self._next_request = 0.0

    def _wait_for_rate(self) -> None:
        with self._rate_lock:
            delay = max(0.0, self._next_request - time.monotonic())
            self._next_request = max(time.monotonic(), self._next_request) + (
                60 / self.config.requests_per_minute
            )
        if delay:
            time.sleep(delay)

    def parse_batch(self, texts: list[str], contexts: list[Observation]) -> list[ParseResult]:
        pairs = list(zip(texts, contexts, strict=True))
        with httpx.Client(timeout=self.config.timeout_seconds, transport=self.transport) as client:
            with ThreadPoolExecutor(max_workers=self.config.max_concurrency) as executor:
                return list(executor.map(lambda pair: self._parse_one(client, *pair), pairs))

    def _parse_one(self, client: httpx.Client, text: str, context: Observation) -> ParseResult:
        direct = parse_id(text, context, self.catalog)
        if direct is not None:
            return direct
        key = fingerprint(
            {
                "text": text,
                "context": context,
                "model": self.config.model,
                # The version label is for people; the fingerprint and settings are what
                # actually separate cache entries.
                "prompt": PARSER_PROMPT_VERSION,
                "prompt_fingerprint": self._prompt_fingerprint,
                "thinking": PARSER_THINKING,
                "max_output_tokens": PARSER_MAX_OUTPUT_TOKENS,
                "catalog": self.catalog,
                "definitions": self.definitions,
                "endpoint": self.config.endpoint,
            }
        )
        cache = Path(self.config.cache_dir) / f"{key}.json"
        if cache.exists():
            result = validate_payload(load_json(cache), context, self.catalog)
            return replace(result, cache_hit=True)
        api_key = os.environ.get(self.config.api_key_env)
        if not api_key:
            return ParseResult("failed", message=f"Set {self.config.api_key_env} for API parsing.")
        # Built only now, so a cache hit never pays for it.
        prompt = self._prompt or system_prompt(
            catalog_from_candidates(context.candidates), self.definitions
        )
        attempts: list[ParseAttempt] = []
        for number in range(1, self.config.max_attempts + 1):
            self._wait_for_rate()
            started = time.monotonic()
            status = None
            request_id = None
            stage = "transport"
            code = None
            retry = False
            delay = self.config.retry_seconds * 2 ** (number - 1)
            input_tokens = output_tokens = 0
            try:
                response = client.post(
                    self.config.endpoint,
                    headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
                    json={
                        "model": self.config.model,
                        "max_tokens": PARSER_MAX_OUTPUT_TOKENS,
                        "thinking": PARSER_THINKING,
                        "system": prompt,
                        "messages": [
                            {
                                "role": "user",
                                "content": json.dumps(
                                    {
                                        "question": text,
                                        "public_context": {
                                            "candidates": context.candidates,
                                            "history": context.history,
                                        },
                                        "repair_schema": number > 1,
                                    }
                                ),
                            }
                        ],
                    },
                )
                status = response.status_code
                request_id = response.headers.get("request-id")
                if response.is_error:
                    stage = "service" if status >= 500 or status == 429 else "request"
                    try:
                        body = response.json()
                    except ValueError:
                        body = {}
                    code = str(body.get("error", {}).get("type", f"http_{status}"))
                    retry = status >= 500 or status == 429
                    if any(
                        term in response.text.lower() for term in ("spend cap", "credit balance")
                    ):
                        retry = False
                    try:
                        delay = max(delay, float(response.headers.get("retry-after", "0")))
                    except ValueError:
                        pass
                    if delay > self.config.max_retry_seconds:
                        retry = False
                else:
                    stage = "output_validation"
                    body = response.json()
                    usage = body.get("usage", {})
                    input_tokens = int(usage.get("input_tokens", 0))
                    output_tokens = int(usage.get("output_tokens", 0))
                    # Checked before the text is read, so a cut-off or declined reply is
                    # recorded as what it is instead of as invalid JSON.
                    if body["stop_reason"] in UNUSABLE_STOP_REASONS:
                        code, retry = body["stop_reason"], False
                    else:
                        content = "".join(item.get("text", "") for item in body["content"])
                        payload = json.loads(content)
                        result = validate_payload(payload, context, self.catalog)
                        attempts.append(
                            ParseAttempt(
                                number,
                                time.monotonic() - started,
                                "success",
                                None,
                                status,
                                request_id,
                                input_tokens,
                                output_tokens,
                            )
                        )
                        # A cache file is complete before another process may read it.
                        cache.parent.mkdir(parents=True, exist_ok=True)
                        with self._rate_lock:
                            write_json(cache, canonical_payload(payload, result))
                        return replace(result, attempts=tuple(attempts))
            except httpx.TransportError as error:
                code, retry = type(error).__name__, True
            except (ValueError, KeyError, TypeError) as error:
                code = (
                    "invalid_json"
                    if isinstance(error, json.JSONDecodeError)
                    else "schema_validation_error"
                )
                retry = True
            attempts.append(
                ParseAttempt(
                    number,
                    time.monotonic() - started,
                    stage,
                    code,
                    status,
                    request_id,
                    input_tokens,
                    output_tokens,
                )
            )
            if not retry or number == self.config.max_attempts:
                break
            time.sleep(delay)
        return ParseResult(
            "failed", message=f"Parser operation failed: {code}.", attempts=tuple(attempts)
        )
