"""The web game's API (src/web_game/app.py).

The crab game (dev-c16-00003): its animals start scorpion, toad, swan, crab (display index 3).
Hair (no), aquatic (yes), airborne (no) leave toad, crab, seasnake, frog and starfish; legs = 4
(yes) leaves toad, crab and frog; backbone (no) leaves only the crab. The greedy algorithm's
recorded game asks eggs, backbone, aquatic and legs = 4, then guesses the crab on move 5.
"""

import json
import math
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pytest import approx

from web_game.app import create_app
from web_game.pool import load_pool

POOL = load_pool(Path("webapp/data/dev_c16_pool.json"))
CRAB_ID = "dev-c16-00003"
CRAB_INDEX = 3


def q(attribute: str, value: bool | int = True) -> int:
    """The catalog index of one question."""
    return next(
        i for i, p in enumerate(POOL.catalog) if (p.attribute, p.value) == (attribute, value)
    )


CRAB_WIN = [q("hair"), q("aquatic"), q("airborne"), q("legs", 4), q("backbone")]


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(create_app(Path("."), rng=random.Random(0)))


def play(client: TestClient, moves: list[dict[str, int]], game_id: str = CRAB_ID) -> Any:
    response = client.post(
        "/api/play", json={"game_id": game_id, "opponent": "greedy", "moves": moves}
    )
    assert response.status_code == 200, response.text
    return response.json()


def asks(*indices: int) -> list[dict[str, int]]:
    return [{"ask": i} for i in indices]


def test_opponents_lists_the_configured_opponents(client: TestClient) -> None:
    body = client.get("/api/opponents").json()
    assert [o["id"] for o in body] == ["sft-3440aa4", "greedy"]
    assert set(body[0]) == {"id", "label", "short_name", "description"}


def test_new_game_hides_the_answer(client: TestClient) -> None:
    response = client.post("/api/game", json={"opponent": "greedy", "game_id": None})
    body = response.json()
    assert set(body) == {
        "game_id",
        "opponent",
        "max_moves",
        "settings",
        "questions",
        "animals",
    }
    assert body["game_id"] in POOL.games and body["max_moves"] == 20
    assert len(body["animals"]) == 16 and len(body["questions"]) == 21
    assert "target" not in response.text and "replay" not in response.text


def test_resume_returns_the_same_game(client: TestClient) -> None:
    body = client.post("/api/game", json={"opponent": "greedy", "game_id": CRAB_ID}).json()
    assert [a["name"] for a in body["animals"]][:4] == ["scorpion", "toad", "swan", "crab"]
    assert (
        body["animals"][CRAB_INDEX]["icon"] == f"img/icons/{POOL.animals['crab'].profile_id}.webp"
    )
    assert body["questions"][0] == {
        "index": q("hair"),
        "label": "Has hair or fur?",
        "definition": POOL.definitions["hair"],
        "group": "body",
    }


def test_animals_use_display_names_and_mark_surprising_facts(client: TestClient) -> None:
    body = client.post("/api/game", json={"opponent": "greedy", "game_id": CRAB_ID}).json()
    crab = {f["label"]: f for f in body["animals"][CRAB_INDEX]["facts"]}
    assert crab["Legs"] == {"label": "Legs", "value": 4, "surprising": True}
    assert crab["Breathes air"] == {"label": "Breathes air", "value": "no", "surprising": True}
    assert crab["Tail"]["surprising"] is False
    frog_game = next(gid for gid, g in POOL.games.items() if "frog (2)" in g.candidates)
    names = [
        a["name"]
        for a in client.post("/api/game", json={"opponent": "greedy", "game_id": frog_game}).json()[
            "animals"
        ]
    ]
    assert "poison frog" in names and "frog (2)" not in names


@pytest.mark.parametrize(
    "body",
    [
        {"opponent": "nobody", "game_id": None},
        {"opponent": "greedy", "game_id": "dev-c16-99999"},
        {"opponent": "greedy"},
    ],
    ids=["unknown-opponent", "unknown-game", "missing-game-id"],
)
def test_bad_new_game_requests_are_400(client: TestClient, body: dict[str, Any]) -> None:
    response = client.post("/api/game", json=body)
    assert response.status_code == 400 and "error" in response.json()


def test_play_reveals_nothing_before_the_end(client: TestClient) -> None:
    response = client.post(
        "/api/play",
        json={"game_id": CRAB_ID, "opponent": "greedy", "moves": asks(*CRAB_WIN[:3])},
    )
    body = response.json()
    assert set(body) == {"moves_used", "answers", "done", "remaining", "tracker", "result"}
    assert body["result"] is None and not body["done"]
    assert "best" not in response.text and "rows" not in response.text


def test_play_tracker_matches_the_crab_numbers(client: TestClient) -> None:
    body = play(client, asks(*CRAB_WIN[:3]))
    assert body["answers"] == ["no", "yes", "no"] and body["moves_used"] == 3
    # toad, crab, seasnake, frog and starfish are left.
    assert len(body["remaining"]) == 5 and CRAB_INDEX in body["remaining"]
    tracker = body["tracker"]
    assert tracker["animals_left"] == 5
    assert tracker["bits_left"] == approx(math.log2(5), abs=0.01)
    assert tracker["last_expected"] == approx(0.86, abs=0.01)  # H(2/7)
    assert tracker["last_actual"] == approx(math.log2(7 / 5), abs=0.01)


def test_greying_off_sends_no_remaining_or_tracker(tmp_path: Path) -> None:
    data = json.loads(Path("configs/web_game.json").read_text(encoding="utf-8"))
    data["grey_out_ruled_out"] = False
    config = tmp_path / "web_game.json"
    config.write_text(json.dumps(data), encoding="utf-8")
    client = TestClient(create_app(Path("."), config_path=str(config)))
    body = play(client, asks(*CRAB_WIN[:3]))
    assert body["remaining"] is None and body["tracker"] is None


def test_repeat_answers_already_asked(client: TestClient) -> None:
    body = play(client, asks(q("hair"), q("hair")))
    assert body["answers"] == ["no", "already asked"] and body["moves_used"] == 2


def test_twentieth_question_ends_out_of_moves_and_reveals(client: TestClient) -> None:
    body = play(client, asks(*range(20)))
    assert body["done"]
    result = body["result"]
    assert result["end_reason"] == "move_limit" and result["message"] == "Out of moves!"
    assert result["answer"]["name"] == "crab" and result["answer"]["index"] == CRAB_INDEX
    assert result["player"]["won"] is False and result["player"]["moves"] == 20
    assert len(result["opponent"]["rows"]) == result["opponent"]["moves"] == 5
    assert result["verdict"] == "opponent"


def test_right_guess_result_and_verdict(client: TestClient) -> None:
    body = play(client, [*asks(*CRAB_WIN), {"guess": CRAB_INDEX}])
    result = body["result"]
    assert result["message"] == "Congrats! You've guessed it right!"
    assert result["player"]["won"] and result["player"]["moves"] == 6
    assert result["opponent"]["won"] and result["opponent"]["moves"] == 5
    assert result["verdict"] == "opponent"
    assert result["verdict_text"] == "The greedy algorithm beat you!"
    rows = result["player"]["rows"]
    assert rows[0] == {
        "move": 1,
        "text": "Has hair or fur?",
        "answer": "no",
        "before": 16,
        "after": 10,
        "expected": round(-(6 / 16) * math.log2(6 / 16) - (10 / 16) * math.log2(10 / 16), 2),
        "actual": round(math.log2(16 / 10), 2),
        "best": 1.0,
        "flag": None,
    }
    assert rows[5]["text"] == "Guess: crab" and rows[5]["best"] is None
    # On the page a legs button reads "4" under "Has exactly … legs?"; a log row has no heading.
    assert rows[3]["text"] == "Has exactly 4 legs?"
    assert result["opponent"]["rows"][3]["text"] == "Has exactly 4 legs?"
    assert result["opponent"]["summary"]["wasted"] == 0
    assert result["player"]["summary"]["total_bits"] == approx(4.0, abs=0.01)


def test_wrong_guess_and_flags_in_the_player_log(client: TestClient) -> None:
    body = play(client, [*asks(q("hair"), q("hair"), q("legs", 8)), {"guess": 0}])
    result = body["result"]
    assert result["message"] == "Ooops, better luck next time!"
    assert [row["flag"] for row in result["player"]["rows"]] == [
        None,
        "already asked",
        None,
        None,
    ]
    assert result["player"]["summary"]["wasted"] == 1
    assert result["verdict"] == "opponent"


@pytest.mark.parametrize(
    "body",
    [
        {"game_id": CRAB_ID, "opponent": "greedy", "moves": [{"guess": 3}, {"ask": 0}]},
        {"game_id": CRAB_ID, "opponent": "greedy", "moves": [{"ask": 0}] * 21},
        {"game_id": CRAB_ID, "opponent": "greedy", "moves": [{"ask": 21}]},
        {"game_id": CRAB_ID, "opponent": "greedy", "moves": [{"guess": -1}]},
        {"game_id": CRAB_ID, "opponent": "greedy", "moves": [{"ask": 0, "guess": 1}]},
        {"game_id": CRAB_ID, "opponent": "greedy", "moves": [{}]},
        {"game_id": CRAB_ID, "opponent": "greedy", "moves": [{"ask": "0"}]},
        {"game_id": CRAB_ID, "opponent": "greedy", "moves": [{"ask": True}]},
        {"game_id": CRAB_ID, "opponent": "greedy", "moves": [], "extra": 1},
        {"game_id": "nope", "opponent": "greedy", "moves": []},
        {"game_id": CRAB_ID, "opponent": "nobody", "moves": []},
    ],
    ids=[
        "move-after-guess",
        "21-moves",
        "ask-out-of-range",
        "guess-negative",
        "ask-and-guess",
        "empty-move",
        "string-index",
        "bool-index",
        "extra-field",
        "unknown-game",
        "unknown-opponent",
    ],
)
def test_bad_play_requests_are_400(client: TestClient, body: dict[str, Any]) -> None:
    response = client.post("/api/play", json=body)
    assert response.status_code == 400, response.text
    assert set(response.json()) == {"error"}


def test_non_json_body_is_400(client: TestClient) -> None:
    response = client.post(
        "/api/play", content=b"not json", headers={"content-type": "application/json"}
    )
    assert response.status_code == 400 and "error" in response.json()


def test_oversized_body_is_413(client: TestClient) -> None:
    big = {"game_id": CRAB_ID, "opponent": "greedy", "moves": [], "pad": "x" * 5000}
    assert client.post("/api/play", json=big).status_code == 413


def test_oversized_streamed_body_without_a_length_is_413(client: TestClient) -> None:
    def chunks() -> Iterator[bytes]:
        for _ in range(10):
            yield b"x" * 1000

    response = client.post(
        "/api/play", content=chunks(), headers={"content-type": "application/json"}
    )
    assert response.status_code == 413


@pytest.mark.parametrize("path", ["/api/opponents", "/"])
def test_security_headers_on_api_and_static(client: TestClient, path: str) -> None:
    response = client.get(path)
    assert response.status_code == 200
    assert response.headers["content-security-policy"] == (
        "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; "
        "frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
    )
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["referrer-policy"] == "no-referrer"


@pytest.mark.parametrize(
    "path", ["/", "/js/app.js", "/js/render.js", "/css/site.css", "/api/opponents"]
)
def test_responses_ask_browsers_to_check_for_a_newer_version(client: TestClient, path: str) -> None:
    # Without this, browsers reused old page files for a while after a redeploy.
    assert client.get(path).headers["cache-control"] == "no-cache"


def test_an_unchanged_static_file_is_not_sent_again(client: TestClient) -> None:
    # What keeps "no-cache" cheap: the browser's check returns 304 with no body.
    first = client.get("/js/app.js")
    again = client.get("/js/app.js", headers={"if-none-match": first.headers["etag"]})
    assert again.status_code == 304
    assert again.content == b""


def test_api_docs_are_not_served(client: TestClient) -> None:
    # FastAPI's docs page loads scripts from a CDN, which the policy forbids.
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404


@pytest.mark.parametrize(
    "path,content_type",
    [
        ("/img/background.webp", "image/webp"),
        (f"/img/icons/{POOL.animals['crab'].profile_id}.webp", "image/webp"),
        ("/js/app.js", "text/javascript"),
    ],
)
def test_static_files_have_their_content_type(
    client: TestClient, path: str, content_type: str
) -> None:
    # The nosniff header makes browsers trust the declared type, and Python's type table
    # differs between platforms (Windows reads it from the registry).
    response = client.get(path)
    assert response.status_code == 200
    assert response.headers["content-type"].split(";")[0] == content_type


def test_info_popup_states_the_question_bound_as_an_average(client: TestClient) -> None:
    # The bound log2(16) = 4 is on the expected number of questions: a lucky game can find
    # the animal in fewer, as the page's own "Actual" column can show.
    page = client.get("/").text
    assert "So 16 animals need <b>at least 4 questions</b> on average, plus a guess." in page


def test_sft_opponent_reveals_its_recorded_game(client: TestClient) -> None:
    # The SFT replay's crab game (see its file): 10 questions, then a wrong guess.
    body = client.post(
        "/api/play",
        json={"opponent": "sft-3440aa4", "game_id": CRAB_ID, "moves": [{"guess": CRAB_INDEX}]},
    ).json()
    opponent = body["result"]["opponent"]
    assert not opponent["won"] and opponent["moves"] == 11
    assert opponent["rows"][-1]["text"].startswith("Guess: ")
    assert body["result"]["verdict_text"] == "You beat the model!"
