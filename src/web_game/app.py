"""The web game's server: a small, stateless API plus the static page.

The server keeps no game state. Each request carries the player's moves so far, and the
server re-plays them through the environment (web_game.play). So nothing is stored about a
player, and a restart loses nothing.

The reveal rule: until the player's game ends, no response contains the hidden animal, any
opponent move or result, or any "best question" value. The page only learns them with the
result.

Run locally (from the repository root):
    uv run --locked --extra cpu uvicorn --factory web_game.app:app_from_env --app-dir src
"""

import json
import math
import mimetypes
import os
import random
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StrictInt
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from contracts import GameSpec
from web_game.config import OpponentConfig, SiteConfig, load_site_config
from web_game.play import LogRow, PlayedGame, PlayerMove, outcome, play_actions, player_action
from web_game.play import verdict as game_verdict
from web_game.pool import GamePool, load_pool
from web_game.replay_files import Replay, load_replay

MAX_BODY_BYTES = 4096  # The longest valid body (20 moves) is under 1 KB.
SECURITY_HEADERS = {
    "content-security-policy": (
        "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; "
        "frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
    ),
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
}
# Browsers must check for a newer version before reusing a saved copy, so a redeploy reaches
# returning players at once, never as old page files talking to a new server. An unchanged
# file costs only a 304 reply with no body (its ETag still matches).
CACHE_HEADERS = {"cache-control": "no-cache"}
ANSWER_WORDS = {
    "yes": "yes",
    "no": "no",
    "repeated": "already asked",
    "correct": "right!",
    "incorrect": "wrong",
}
NO_ANSWER = "no answer"  # For a move the environment could not read (model replays only).
MESSAGES = {
    "correct_guess": "Congrats! You've guessed it right!",
    "wrong_guess": "Ooops, better luck next time!",
    "move_limit": "Out of moves!",
}


class GameRequest(BaseModel):
    """Start a game (game_id null) or resume one."""

    model_config = ConfigDict(extra="forbid")
    opponent: str
    game_id: str | None


class MoveRequest(BaseModel):
    """One move: {"ask": catalog index} or {"guess": display index}."""

    model_config = ConfigDict(extra="forbid")
    ask: StrictInt | None = None
    guess: StrictInt | None = None


class PlayRequest(BaseModel):
    """The player's moves so far in one game."""

    model_config = ConfigDict(extra="forbid")
    game_id: str
    opponent: str
    moves: list[MoveRequest] = Field(max_length=20)


class BodyLimit:
    """Answer 413 to a request body over the limit, whether or not it declares a length.

    The body is read in full before the app sees it (it is at most MAX_BODY_BYTES), then
    handed on unchanged.
    """

    def __init__(self, app: ASGIApp, limit: int) -> None:
        self.app = app
        self.limit = limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        declared = dict(scope["headers"]).get(b"content-length")
        if declared is not None and declared.isdigit() and int(declared) > self.limit:
            await too_large(scope, receive, send)
            return
        chunks: list[bytes] = []
        size = 0
        more = True
        while more:
            message = await receive()
            if message["type"] != "http.request":
                return  # The client went away.
            size += len(message.get("body", b""))
            if size > self.limit:
                await too_large(scope, receive, send)
                return
            chunks.append(message.get("body", b""))
            more = message.get("more_body", False)
        body = b"".join(chunks)
        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


async def too_large(scope: Scope, receive: Receive, send: Send) -> None:
    response = JSONResponse({"error": "The request is too large."}, status_code=413)
    await response(scope, receive, send)


class ResponseHeaders:
    """Add the security and cache headers to every response, the API's and the static files'."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                added = SECURITY_HEADERS | CACHE_HEADERS
                headers += [(k.encode(), v.encode()) for k, v in added.items()]
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_with_headers)


def bad_request(message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=400)


def bits(value: float) -> float:
    """Round a bit count for the page; the server keeps full precision."""
    return round(value, 2)


class WebGame:
    """The loaded pool, configuration and replays, and the responses built from them."""

    def __init__(
        self, pool: GamePool, config: SiteConfig, replays: dict[str, Replay], rng: random.Random
    ) -> None:
        self.pool = pool
        self.config = config
        self.replays = replays
        self.rng = rng
        self.opponents = {opponent.id: opponent for opponent in config.opponents}
        self.catalog_index = {(p.attribute, p.value): i for i, p in enumerate(pool.catalog)}
        # A legs button reads "4" under the page's "Has exactly … legs?" heading; a log row has
        # no heading, so it gets the whole question.
        self.log_text = {
            (q.attribute, q.value): f"Has exactly {q.label} legs?" if q.group == "legs" else q.label
            for q in config.question_labels
        }

    def display_name(self, name: str) -> str:
        return self.config.display_names.get(name, name)

    def icon(self, name: str) -> str:
        return f"img/icons/{self.pool.animals[name].profile_id}.webp"

    def opponent_view(self, opponent: OpponentConfig) -> dict[str, str]:
        return {
            "id": opponent.id,
            "label": opponent.label,
            "short_name": opponent.short_name,
            "description": opponent.description,
        }

    def facts(self, name: str) -> list[dict[str, Any]]:
        facts = []
        for attribute, value in self.pool.animals[name].facts.items():
            shown = ("yes" if value else "no") if isinstance(value, bool) else value
            facts.append(
                {
                    "label": self.config.fact_labels[attribute],
                    "value": shown,
                    "surprising": (name, attribute) in self.config.surprising_facts,
                }
            )
        return facts

    def game_view(self, game: GameSpec, opponent: OpponentConfig) -> dict[str, Any]:
        """Everything the page needs to draw a game. It holds no target and no replay."""
        return {
            "game_id": game.game_id,
            "opponent": self.opponent_view(opponent),
            "max_moves": game.max_moves,
            "settings": {
                "grey_out_ruled_out": self.config.grey_out_ruled_out,
                "ruled_out_clickable": self.config.ruled_out_clickable,
                "show_timer": self.config.show_timer,
            },
            "questions": [
                {
                    "index": self.catalog_index[(q.attribute, q.value)],
                    "label": q.label,
                    "definition": self.pool.definitions[q.attribute],
                    "group": q.group,
                }
                for q in self.config.question_labels
            ],
            "animals": [
                {
                    "index": index,
                    "name": self.display_name(name),
                    "icon": self.icon(name),
                    "facts": self.facts(name),
                }
                for index, name in enumerate(game.candidates)
            ],
        }

    def row_view(self, row: LogRow) -> dict[str, Any]:
        if row.kind == "question":
            assert row.question is not None
            text = self.log_text[(row.question.attribute, row.question.value)]
        elif row.kind == "guess":
            assert row.guess is not None
            text = f"Guess: {self.display_name(row.guess)}"
        else:
            text = f"Unreadable reply: {row.text}" if row.text else "Unreadable reply"
        flag = (
            "already asked"
            if row.repeated
            else "ruled out no one"
            if row.ruled_out_no_one
            else None
        )
        return {
            "move": row.move,
            "text": text,
            "answer": ANSWER_WORDS.get(row.feedback, NO_ANSWER),
            "before": row.before,
            "after": row.after,
            "expected": bits(row.expected_bits),
            "actual": bits(row.actual_bits),
            "best": None if row.best_bits is None else bits(row.best_bits),
            "flag": flag,
        }

    def side_view(self, played: PlayedGame) -> dict[str, Any]:
        """One player's finished game for the result and the details page."""
        won, moves = outcome(played)
        wasted = sum(
            row.repeated or row.ruled_out_no_one or row.kind == "invalid" for row in played.rows
        )
        return {
            "won": won,
            "moves": moves,
            "rows": [self.row_view(row) for row in played.rows],
            "summary": {
                "moves": moves,
                "won": won,
                "total_bits": bits(sum(row.actual_bits for row in played.rows)),
                "wasted": wasted,
            },
        }

    def result_view(
        self, game: GameSpec, opponent: OpponentConfig, player: PlayedGame
    ) -> dict[str, Any]:
        """The reveal: the answer, both games and the verdict."""
        replay = self.replays[opponent.id]
        rival = play_actions(
            game, replay.actions[game.game_id], self.pool.catalog, replay.texts[game.game_id]
        )
        winner = game_verdict(outcome(player), outcome(rival))
        name = opponent.short_name
        verdict_text = {
            "player": f"You beat {name}!",
            "opponent": f"{name[0].upper() + name[1:]} beat you!",
            "tie": "It's a tie!",
        }[winner]
        assert player.end_reason is not None
        return {
            "end_reason": player.end_reason,
            "message": MESSAGES[player.end_reason],
            "answer": {
                "index": list(game.candidates).index(game.target_id),
                "name": self.display_name(game.target_id),
                "icon": self.icon(game.target_id),
            },
            "player": self.side_view(player),
            "opponent": self.side_view(rival),
            "verdict": winner,
            "verdict_text": verdict_text,
        }

    def play_view(
        self, game: GameSpec, opponent: OpponentConfig, played: PlayedGame
    ) -> dict[str, Any]:
        """The player's game so far. Greying and stats are sent only if greying is on."""
        show = self.config.grey_out_ruled_out or played.done
        names = list(game.candidates)
        last = played.rows[-1] if played.rows else None
        tracker = {
            "bits_left": bits(math.log2(len(played.remaining))),
            "animals_left": len(played.remaining),
            "last_actual": None if last is None else bits(last.actual_bits),
            "last_expected": None if last is None else bits(last.expected_bits),
        }
        return {
            "moves_used": len(played.rows),
            "answers": [ANSWER_WORDS.get(row.feedback, NO_ANSWER) for row in played.rows],
            "done": played.done,
            "remaining": [names.index(name) for name in played.remaining] if show else None,
            "tracker": tracker if show else None,
            "result": self.result_view(game, opponent, played) if played.done else None,
        }


def create_app(
    root: Path, *, config_path: str = "configs/web_game.json", rng: random.Random | None = None
) -> FastAPI:
    """Load everything once and build the app.

    Args:
        root: The folder holding the config, the pool, the replays and the static files.
        config_path: The config file, relative to root.
        rng: Picks new games. By default it is seeded from the operating system, so a
            restarted server does not deal the same games in the same order. This is a
            game, not an experiment: no result depends on which game a player gets.

    Raises:
        ValueError: If the config, the pool or a replay fails its checks.
    """
    # Static file types come from Python's type table, which differs between platforms
    # (Windows reads it from the registry). With nosniff, the browser trusts them, so the
    # site's own types are set here.
    mimetypes.add_type("image/webp", ".webp")
    mimetypes.add_type("text/javascript", ".js")
    config_file = root / config_path
    pool = load_pool(root / json.loads(config_file.read_text(encoding="utf-8"))["pool"])
    config = load_site_config(config_file, pool, root)
    replays = {}
    for opponent in config.opponents:
        replay = load_replay(root / opponent.replay, pool)
        if replay.opponent_id != opponent.id:
            raise ValueError(f"{opponent.replay} is the replay of {replay.opponent_id}.")
        replays[opponent.id] = replay
    web = WebGame(pool, config, replays, rng or random.Random())

    # No /docs or /openapi.json: the docs page loads scripts from a CDN.
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
        first = error.errors()[0] if error.errors() else {}
        where = ".".join(str(part) for part in first.get("loc", ()))
        return bad_request(f"Invalid request at {where}: {first.get('msg', 'invalid')}.")

    @app.get("/api/opponents")
    def opponents() -> list[dict[str, str]]:
        return [web.opponent_view(opponent) for opponent in config.opponents]

    @app.post("/api/game", response_model=None)
    def new_game(body: GameRequest) -> dict[str, Any] | JSONResponse:
        opponent = web.opponents.get(body.opponent)
        if opponent is None:
            return bad_request("Unknown opponent.")
        game_id = body.game_id if body.game_id is not None else web.rng.choice(list(pool.games))
        if game_id not in pool.games:
            return bad_request("Unknown game.")
        return web.game_view(pool.games[game_id], opponent)

    @app.post("/api/play", response_model=None)
    def play(body: PlayRequest) -> dict[str, Any] | JSONResponse:
        opponent = web.opponents.get(body.opponent)
        game = pool.games.get(body.game_id)
        if opponent is None or game is None:
            return bad_request("Unknown game or opponent.")
        try:
            moves = [PlayerMove(ask=move.ask, guess=move.guess) for move in body.moves]
            actions = [player_action(move, game, pool.catalog) for move in moves]
            played = play_actions(game, actions, pool.catalog)
        except ValueError as error:
            return bad_request(str(error))
        return web.play_view(game, opponent, played)

    app.mount("/", StaticFiles(directory=root / config.static_dir, html=True), name="static")
    # The last middleware added runs first: the headers wrap every response, the 413s too.
    app.add_middleware(BodyLimit, limit=MAX_BODY_BYTES)
    app.add_middleware(ResponseHeaders)
    return app


def app_from_env() -> FastAPI:
    """The entry point for uvicorn --factory. WEB_GAME_ROOT is the data folder (default .)."""
    return create_app(Path(os.environ.get("WEB_GAME_ROOT", ".")))
