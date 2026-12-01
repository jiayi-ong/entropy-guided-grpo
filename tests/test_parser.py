"""Exercise provider errors with an in-memory HTTP transport."""

import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from contracts import GameSpec, Observation, ParseResult, Predicate
from game_environment.environment import TableGameEnvironment
from parser.api import ApiParserConfig, ApiQuestionParser, validate_payload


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
    reply = {"content": [{"type": "text", "text": json.dumps(payload("hair", False))}]}
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=reply)

    parser = ApiQuestionParser(
        ApiParserConfig("chosen-model", str(tmp_path), requests_per_minute=1e9),
        transport=httpx.MockTransport(handler),
        catalog=ZOO_CATALOG,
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
    )
    result = parser.parse_batch(["Q2"], [ZOO_CONTEXT])[0]
    assert result.action is not None and result.action.predicate == ZOO_CATALOG[2]
