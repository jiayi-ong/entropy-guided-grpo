"""Exercise provider errors with an in-memory HTTP transport."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest

from baselines_sft.catalog import question_catalog, question_text
from contracts import GameSpec, Observation, ParseResult, Predicate
from game_environment.dataset import Schema, load_dataset, load_spec
from game_environment.environment import TableGameEnvironment
from parser.api import (
    PARSER_PROMPT_VERSION,
    ApiParserConfig,
    ApiQuestionParser,
    system_prompt,
    validate_payload,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("first_response", ["rate_limit", "invalid_schema"])
def test_retry_records_both_attempts_and_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    game: GameSpec,
    first_response: str,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    responses = json.loads((Path(__file__).parent / "fixtures/parser_responses.json").read_text())
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        key = first_response if len(requests) == 1 else "valid"
        code = 429 if key == "rate_limit" else 200
        return httpx.Response(
            code, json=responses[key], headers={"request-id": f"req-{len(requests)}"}
        )

    parser = ApiQuestionParser(
        ApiParserConfig(
            "chosen-model",
            str(tmp_path),
            requests_per_minute=1e9,
            retry_seconds=0,
        ),
        transport=httpx.MockTransport(handler),
    )
    context = TableGameEnvironment().reset(game)
    parsed = parser.parse_batch(["Does it have attribute zero?"], [context])[0]
    assert parsed.status == "valid" and len(parsed.attempts) == 2
    assert parsed.attempts[1].request_id == "req-2"
    again = parser.parse_batch(["Does it have attribute zero?"], [context])[0]
    assert again.cache_hit and not again.attempts and len(requests) == 2
    assert "target_id" not in requests[0].content.decode()


def test_404_is_not_retried_or_a_policy_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    game: GameSpec,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    parser = ApiQuestionParser(
        ApiParserConfig("missing", str(tmp_path)),
        transport=httpx.MockTransport(
            lambda request: httpx.Response(404, json={"error": {"type": "not_found_error"}})
        ),
    )
    result = parser.parse_batch(["Can it fly?"], [TableGameEnvironment().reset(game)])[0]
    assert result.status == "failed"
    assert len(result.attempts) == 1
    assert result.attempts[0].stage == "request"
    assert result.attempts[0].http_status == 404


def test_html_404_is_still_not_retried(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    game: GameSpec,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    parser = ApiQuestionParser(
        ApiParserConfig("missing", str(tmp_path)),
        transport=httpx.MockTransport(lambda request: httpx.Response(404, text="not found")),
    )
    result = parser.parse_batch(["Can it fly?"], [TableGameEnvironment().reset(game)])[0]
    assert result.status == "failed" and len(result.attempts) == 1


@pytest.mark.parametrize(
    ("stop_reason", "content"),
    [
        # Cut off at the output limit partway through the JSON.
        ("max_tokens", [{"type": "text", "text": '{"status": "val'}]),
        # Declined by the model, with no text at all.
        ("refusal", []),
    ],
)
def test_unusable_stop_reason_is_recorded_and_not_retried(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    game: GameSpec,
    stop_reason: str,
    content: list[dict[str, str]],
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"content": content, "stop_reason": stop_reason})

    parser = ApiQuestionParser(
        ApiParserConfig("chosen-model", str(tmp_path), requests_per_minute=1e9, retry_seconds=0),
        transport=httpx.MockTransport(handler),
    )
    result = parser.parse_batch(["Can it fly?"], [TableGameEnvironment().reset(game)])[0]
    assert result.status == "failed" and len(requests) == 1
    assert [(a.stage, a.error_code) for a in result.attempts] == [
        ("output_validation", stop_reason)
    ]
    # A failed parse is never cached.
    assert not list(tmp_path.glob("*.json"))


def test_cache_changes_with_context(tmp_path: Path, game: GameSpec) -> None:
    from integration.artifacts import fingerprint

    observation = TableGameEnvironment().reset(game)
    assert fingerprint(observation) != fingerprint(replace(observation, history=("yes",)))


# A small Zoo-like table: one Boolean column and one integer column.
ZOO_CONTEXT = Observation(
    "zoo-like",
    {"c0": {"hair": True, "legs": 4}, "c1": {"hair": False, "legs": 0}},
    (),
    5,
)
ZOO_CATALOG = [Predicate("hair", True), Predicate("legs", 0), Predicate("legs", 4)]


def payload(
    attribute: str, value: object, operator: str = "eq", negated: bool = False
) -> dict[str, object]:
    predicate = {
        "attribute": attribute,
        "operator": operator,
        "value": value,
        "negated": negated,
    }
    return {"status": "valid", "predicate": predicate}


def check(item: dict[str, object]) -> ParseResult:
    return validate_payload(item, ZOO_CONTEXT, ZOO_CATALOG)


def test_integer_legs_valid() -> None:
    result = check(payload("legs", 4))
    assert result.status == "valid" and result.action is not None
    assert result.action.predicate == Predicate("legs", 4)


def test_bool_is_not_an_integer_legs_value() -> None:
    with pytest.raises(ValueError):
        check(payload("legs", True))


def test_int_is_not_a_boolean_value() -> None:
    with pytest.raises(ValueError):
        check(payload("hair", 1))


def test_legs_outside_domain_is_unsupported() -> None:
    assert check(payload("legs", 3)).status == "unsupported"


@pytest.mark.parametrize("operator", ["gt", "ge", "lt", "le"])
def test_comparison_is_invalid(operator: str) -> None:
    assert check(payload("legs", 4, operator)).status == "invalid"


def test_false_value_is_canonicalized() -> None:
    result = check(payload("hair", False))
    assert result.action is not None
    assert result.action.predicate == Predicate("hair", True, negated=True)


def test_has_legs_is_negated_zero() -> None:
    result = check(payload("legs", 0, negated=True))
    assert result.action is not None
    assert result.action.predicate == Predicate("legs", 0, negated=True)


def test_unknown_operator_is_malformed() -> None:
    with pytest.raises(ValueError):
        check(payload("legs", 4, "contains"))


def test_catalog_defaults_to_boolean_columns() -> None:
    boolean_table = Observation("b", {"c0": {"a": True}, "c1": {"a": False}}, (), 5)
    result = validate_payload(payload("a", False), boolean_table)
    assert result.action is not None
    assert result.action.predicate == Predicate("a", True, negated=True)


def test_cached_false_value_returns_canonical_predicate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    reply = {
        "content": [{"type": "text", "text": json.dumps(payload("hair", False))}],
        "stop_reason": "end_turn",
    }
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=reply)

    parser = ApiQuestionParser(
        ApiParserConfig("chosen-model", str(tmp_path), requests_per_minute=1e9),
        transport=httpx.MockTransport(handler),
        catalog=ZOO_CATALOG,
        definitions={"hair": "has hair", "legs": "number of legs"},
    )
    expected = Predicate("hair", True, negated=True)
    first = parser.parse_batch(["Is it hairless?"], [ZOO_CONTEXT])[0]
    again = parser.parse_batch(["Is it hairless?"], [ZOO_CONTEXT])[0]
    assert first.action is not None and first.action.predicate == expected
    assert again.cache_hit and again.action is not None and again.action.predicate == expected
    assert len(requests) == 1
    cached = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert cached["predicate"]["value"] is True and cached["predicate"]["negated"] is True


def test_q_id_uses_parser_catalog_without_http(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("A Q-ID must not reach the API.")

    parser = ApiQuestionParser(
        ApiParserConfig("chosen-model", str(tmp_path)),
        transport=httpx.MockTransport(handler),
        catalog=ZOO_CATALOG,
        definitions={"hair": "has hair", "legs": "number of legs"},
    )
    result = parser.parse_batch(["Q2"], [ZOO_CONTEXT])[0]
    assert result.action is not None and result.action.predicate == ZOO_CATALOG[2]


# Prompt v2: definitions and catalog

NO_DEFINITION = "(no definition supplied)"


@pytest.fixture(scope="module")
def zoo_schema() -> Schema:
    _, schema, _ = load_dataset(load_spec(ROOT / "configs" / "datasets" / "uci_zoo.json"), ROOT)
    return schema


def zoo_definitions(schema: Schema) -> dict[str, str]:
    return {attribute.name: attribute.definition for attribute in schema.attributes}


def sent_requests(
    tmp_path: Path,
    parser_kwargs: dict[str, object],
    context: Observation,
    text: str = "Can it fly?",
    answer: dict[str, object] | None = None,
) -> list[httpx.Request]:
    """Run one parse against a mock API and return the requests it received."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        reply = {
            "content": [{"type": "text", "text": json.dumps(answer or payload("legs", 4))}],
            "stop_reason": "end_turn",
        }
        return httpx.Response(200, json=reply)

    parser = ApiQuestionParser(
        ApiParserConfig("chosen-model", str(tmp_path), requests_per_minute=1e9),
        transport=httpx.MockTransport(handler),
        **parser_kwargs,  # type: ignore[arg-type]
    )
    parser.parse_batch([text], [context])
    return requests


def test_prompt_version_is_v2() -> None:
    assert PARSER_PROMPT_VERSION == "equality-parser-v2"


def test_request_prompt_lists_every_catalog_question_and_definition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, zoo_schema: Schema
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    catalog = question_catalog(zoo_schema)
    definitions = zoo_definitions(zoo_schema)
    requests = sent_requests(
        tmp_path, {"catalog": catalog, "definitions": definitions}, ZOO_CONTEXT
    )
    body = json.loads(requests[0].content)
    assert body["max_tokens"] == 192 and body["thinking"] == {"type": "disabled"}
    # Claude 4.7 and later reject a non-default temperature, so none is sent.
    assert "temperature" not in body
    for predicate in catalog:
        assert question_text(predicate, definitions) in body["system"]
    assert definitions["aquatic"] in body["system"]
    assert body["system"] == system_prompt(catalog, definitions)


def test_definitions_change_the_cache_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, zoo_schema: Schema
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    catalog = question_catalog(zoo_schema)
    definitions = zoo_definitions(zoo_schema)
    changed = {**definitions, "aquatic": "can swim"}
    first, second = tmp_path / "a", tmp_path / "b"
    for directory, chosen in ((first, definitions), (second, changed)):
        sent_requests(directory, {"catalog": catalog, "definitions": chosen}, ZOO_CONTEXT)
    # Same cache directory, so a shared key would be a hit instead of a second request.
    shared = tmp_path / "shared"
    for chosen in (definitions, changed):
        sent_requests(shared, {"catalog": catalog, "definitions": chosen}, ZOO_CONTEXT)
    assert len(list(shared.glob("*.json"))) == 2
    assert next(first.glob("*.json")).name != next(second.glob("*.json")).name


def test_catalog_changes_the_cache_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    for catalog in (ZOO_CATALOG, ZOO_CATALOG[:2]):
        sent_requests(
            tmp_path, {"catalog": catalog, "definitions": {"hair": "x", "legs": "y"}}, ZOO_CONTEXT
        )
    assert len(list(tmp_path.glob("*.json"))) == 2


@pytest.mark.parametrize(
    "rule",
    [
        "equality",
        "negated",
        "legs",
        "does it have legs",
        "more than 4 legs",
        "how many legs",
        "invalid",
        "mammal",
        "unsupported",
        "ambiguous",
        "habitat",
        "swimming",
        "never answer",
        "choose an animal",
        "integer",
        "true",
        "do not invent",
    ],
)
def test_prompt_states_each_rule(zoo_schema: Schema, rule: str) -> None:
    prompt = system_prompt(question_catalog(zoo_schema), zoo_definitions(zoo_schema)).lower()
    assert rule in prompt


def test_prompt_maps_has_legs_to_negated_zero(zoo_schema: Schema) -> None:
    prompt = system_prompt(question_catalog(zoo_schema), zoo_definitions(zoo_schema))
    assert '"attribute": "legs", "operator": "eq", "value": 0, "negated": true' in prompt


def test_request_hides_the_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, game: GameSpec
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    context = TableGameEnvironment().reset(game)
    requests = sent_requests(tmp_path, {"definitions": {}}, context)
    assert "target_id" not in requests[0].content.decode()
    # Candidate IDs are public and sit in the user message, but the prompt never names the target.
    assert game.target_id not in json.loads(requests[0].content)["system"]


def test_missing_definitions_are_named_not_invented(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, game: GameSpec
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    context = TableGameEnvironment().reset(game)
    requests = sent_requests(tmp_path, {}, context)
    system = json.loads(requests[0].content)["system"]
    columns = list(next(iter(context.candidates.values())))
    assert system.count(NO_DEFINITION) >= len(columns)
    assert all(column in system for column in columns)


def test_prompt_rejects_sentence_guesses(zoo_schema: Schema) -> None:
    prompt = system_prompt(question_catalog(zoo_schema), zoo_definitions(zoo_schema))
    assert 'such as "Is it the frog?", is {"status": "invalid"}' in prompt
    assert "G-numbers" in prompt


def test_prompt_rejects_combined_questions(zoo_schema: Schema) -> None:
    prompt = system_prompt(question_catalog(zoo_schema), zoo_definitions(zoo_schema))
    assert "more than one attribute at once" in prompt
    assert "Does it have hair" in prompt


def test_missing_definitions_name_every_gap(zoo_schema: Schema) -> None:
    catalog = question_catalog(zoo_schema)
    partial = {k: v for k, v in zoo_definitions(zoo_schema).items() if k not in ("tail", "fins")}
    with pytest.raises(ValueError, match=r"\['fins', 'tail'\]"):
        system_prompt(catalog, partial)
    with pytest.raises(ValueError, match="fins"):
        ApiQuestionParser(ApiParserConfig("m", "unused"), catalog=catalog, definitions=partial)


def test_cache_hit_does_not_build_the_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, game: GameSpec
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    context = TableGameEnvironment().reset(game)
    reply = {
        "content": [{"type": "text", "text": json.dumps(payload("attribute_0", True))}],
        "stop_reason": "end_turn",
    }
    parser = ApiQuestionParser(
        ApiParserConfig("chosen-model", str(tmp_path), requests_per_minute=1e9),
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=reply)),
    )
    parser.parse_batch(["Does it have attribute zero?"], [context])
    built: list[int] = []
    real = system_prompt

    def counting(*args: Any) -> str:
        built.append(1)
        return real(*args)

    monkeypatch.setattr("parser.api.system_prompt", counting)
    again = parser.parse_batch(["Does it have attribute zero?"], [context])[0]
    assert again.cache_hit and built == []


# Final-review fixes: definitions required, prompt in the cache key, exact Boolean check


def test_catalog_with_boolean_entry_requires_definitions() -> None:
    with pytest.raises(ValueError, match="pass definitions= with a catalog"):
        ApiQuestionParser(ApiParserConfig("m", "unused"), catalog=ZOO_CATALOG)


def test_catalog_with_definitions_is_accepted() -> None:
    ApiQuestionParser(
        ApiParserConfig("m", "unused"),
        catalog=ZOO_CATALOG,
        definitions={"hair": "has hair", "legs": "number of legs"},
    )


def test_no_catalog_and_no_definitions_still_works() -> None:
    ApiQuestionParser(ApiParserConfig("m", "unused"))


@pytest.mark.parametrize("with_catalog", [True, False])
def test_prompt_rules_text_changes_the_cache_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, game: GameSpec, with_catalog: bool
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    if with_catalog:
        context = ZOO_CONTEXT
        kwargs: dict[str, object] = {
            "catalog": ZOO_CATALOG,
            "definitions": {"hair": "x", "legs": "y"},
        }
    else:
        context = TableGameEnvironment().reset(game)
        kwargs = {}
    # One shared cache directory: a shared key would be a hit, leaving a single file.
    answer = payload("legs", 4) if with_catalog else payload("attribute_0", True)
    sent_requests(tmp_path, kwargs, context, answer=answer)
    monkeypatch.setattr("parser.api.PROMPT_RULES", "Different rules text.")
    sent_requests(tmp_path, kwargs, context, answer=answer)
    assert len(list(tmp_path.glob("*.json"))) == 2


@pytest.mark.parametrize(
    ("constant", "value"),
    [("PARSER_THINKING", {"type": "adaptive"}), ("PARSER_MAX_OUTPUT_TOKENS", 1)],
)
def test_request_settings_change_the_cache_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, constant: str, value: object
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    kwargs: dict[str, object] = {
        "catalog": ZOO_CATALOG,
        "definitions": {"hair": "x", "legs": "y"},
    }
    sent_requests(tmp_path, kwargs, ZOO_CONTEXT)
    monkeypatch.setattr(f"parser.api.{constant}", value)
    sent_requests(tmp_path, kwargs, ZOO_CONTEXT)
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_numeric_value_one_is_not_confused_with_true() -> None:
    catalog = [Predicate("legs", 0), Predicate("legs", 1), Predicate("hair", True)]
    context = Observation(
        "legs-one",
        {"c0": {"hair": True, "legs": 1}, "c1": {"hair": False, "legs": 0}},
        (),
        5,
    )
    result = validate_payload(payload("legs", 1), context, catalog)
    assert result.action is not None and result.action.predicate == Predicate("legs", 1)
    with pytest.raises(ValueError):
        validate_payload(payload("legs", True), context, catalog)
