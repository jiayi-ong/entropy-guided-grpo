"""Replay files: the opponents' pre-recorded games (src/web_game/replay_files.py)."""

import json
import subprocess
import sys
import zipfile
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
from pytest import approx

from contracts import Action, ParseResult, Predicate
from game_environment.environment import TableGameEnvironment
from integration.artifacts import append_json, write_json
from web_game.make_replays import e3_differences, model_replay_record
from web_game.play import PlayerMove, player_action
from web_game.pool import load_pool
from web_game.replay_files import (
    Replay,
    load_replay,
    parse_from_dict,
    parse_to_dict,
    replay_record,
    replay_summary,
)

POOL = load_pool(Path("webapp/data/dev_c16_pool.json"))
GREEDY = Path("results/web-replays/greedy-dev-c16.json")
CRAB_ID = "dev-c16-00003"


def write_changed(tmp_path: Path, change: Callable[[dict[str, Any]], None]) -> Path:
    """Copy the greedy replay with one change applied to its JSON."""
    data = json.loads(GREEDY.read_text(encoding="utf-8"))
    change(data)
    path = tmp_path / "replay.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_greedy_replay_reproduces_the_recorded_dev_result() -> None:
    replay = load_replay(GREEDY, POOL)
    summary = replay_summary(replay, POOL, list(POOL.games))
    assert summary["games"] == 200 and summary["wins"] == 200
    assert summary["mean_M"] == approx(5.03, abs=0.005)
    assert summary["repeats"] == 0 and summary["invalid"] == 0
    assert replay.opponent_id == "greedy" and replay.provenance["seed"] == 0


@pytest.mark.parametrize(
    "result",
    [
        ParseResult("valid", Action(predicate=Predicate("legs", 4))),
        ParseResult("valid", Action(guess_id="crab")),
        ParseResult("invalid", None, "The guess ID is not listed."),
    ],
    ids=["question", "guess", "invalid"],
)
def test_parse_round_trip(result: ParseResult) -> None:
    assert parse_from_dict(json.loads(json.dumps(parse_to_dict(result)))) == result


def test_summary_counts_repeats_invalid_moves_and_move_limit_losses() -> None:
    crab = POOL.games[CRAB_ID]
    ask_hair = player_action(PlayerMove(ask=0), crab, POOL.catalog)
    won = [
        ask_hair,
        ask_hair,
        ParseResult("invalid", None, "x"),
        ParseResult("valid", Action(guess_id="crab")),
    ]
    lost = [player_action(PlayerMove(ask=i), crab, POOL.catalog) for i in range(20)]
    replay = Replay(
        "test",
        {},
        {CRAB_ID: won, "dev-c16-00000": lost},
        {CRAB_ID: [None] * 4, "dev-c16-00000": [None] * 20},
    )
    summary = replay_summary(replay, POOL, [CRAB_ID, "dev-c16-00000"])
    # Won in 4 moves; lost on the move limit, charged 20 + 1 = 21.
    assert summary == {
        "games": 2,
        "wins": 1,
        "mean_M": approx((4 + 21) / 2),
        "repeats": 1,
        "games_with_repeats": 1,
        "invalid": 1,
        "move_limit": 1,
        "games_at_limit": 1,
    }


def test_load_replay_rejects_tampered_feedback(tmp_path: Path) -> None:
    def flip(data: dict[str, Any]) -> None:
        feedback = data["games"][CRAB_ID]["feedback"]
        feedback[0] = "no" if feedback[0] == "yes" else "yes"

    with pytest.raises(ValueError, match=CRAB_ID):
        load_replay(write_changed(tmp_path, flip), POOL)


def test_load_replay_rejects_a_missing_game(tmp_path: Path) -> None:
    def drop(data: dict[str, Any]) -> None:
        del data["games"][CRAB_ID]

    with pytest.raises(ValueError, match=CRAB_ID):
        load_replay(write_changed(tmp_path, drop), POOL)


def test_load_replay_rejects_an_unfinished_game(tmp_path: Path) -> None:
    def cut(data: dict[str, Any]) -> None:
        game = data["games"][CRAB_ID]
        for key in ("parses", "texts", "feedback"):
            game[key] = game[key][:1]
        game["end_reason"], game["moves_used"] = None, 1

    with pytest.raises(ValueError, match=f"{CRAB_ID}.*does not end"):
        load_replay(write_changed(tmp_path, cut), POOL)


def test_load_replay_rejects_another_format(tmp_path: Path) -> None:
    def rename(data: dict[str, Any]) -> None:
        data["format"] = "web-replay-v0"

    with pytest.raises(ValueError, match="web-replay-v1"):
        load_replay(write_changed(tmp_path, rename), POOL)


def write_turn_log(path: Path, replay: Replay) -> None:
    """Write a turn log in play_eval_games's format, playing the replay's actions."""
    append_json(path, {"event": "rollout_wave", "active_games": 200})
    for game_id, actions in replay.actions.items():
        environment = TableGameEnvironment(show_remaining=True)
        environment.reset(POOL.games[game_id])
        for index, parsed in enumerate(actions, start=1):
            step = environment.step(parsed)
            text = f"G{index}" if parsed.action and parsed.action.guess_id else f"Q{index}"
            append_json(
                path,
                {
                    "game_id": game_id,
                    "group_id": f"web-{game_id}",
                    "rollout_id": f"web-{game_id}-0",
                    "turn_index": index,
                    "generated": {"text": text, "token_ids": [1], "logprobs": [0.0]},
                    "input_tokens": 1,
                    "parse": asdict(parsed),
                    "transition": asdict(step.transition),
                },
            )


def test_model_replay_record_converts_a_turn_log(tmp_path: Path) -> None:
    log = tmp_path / "eval_turns.jsonl"
    write_turn_log(log, load_replay(GREEDY, POOL))
    record = model_replay_record(log, "test-model", {"opponent": "test"}, POOL)
    write_json(tmp_path / "replay.json", record)
    replay = load_replay(tmp_path / "replay.json", POOL)
    assert replay_summary(replay, POOL, list(POOL.games))["wins"] == 200
    assert replay.opponent_id == "test-model"
    assert replay.texts[CRAB_ID][0] == "Q1"


def test_model_replay_record_rejects_a_log_whose_answers_differ(tmp_path: Path) -> None:
    log = tmp_path / "eval_turns.jsonl"
    write_turn_log(log, load_replay(GREEDY, POOL))
    lines = log.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        record = json.loads(line)
        if record.get("game_id") == CRAB_ID:
            transition = record["transition"]
            transition["feedback"] = "no" if transition["feedback"] == "yes" else "yes"
            lines[i] = json.dumps(record)
            break
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=CRAB_ID):
        model_replay_record(log, "test-model", {}, POOL)


def test_e3_differences_names_each_number_that_differs() -> None:
    # The greedy algorithm's first 128 games: 128 wins, mean M about 5.05, no repeats and no
    # 20-move games. Only its move-limit losses (0) agree with E3's SFT model.
    differences = e3_differences(load_replay(GREEDY, POOL), POOL)
    assert set(differences) == {"wins", "mean_M", "repeats", "games_with_repeats", "games_at_limit"}


def test_convert_script_refuses_a_replay_that_misses_e3(tmp_path: Path) -> None:
    log = tmp_path / "eval_turns.jsonl"
    write_turn_log(log, load_replay(GREEDY, POOL))
    zip_path = tmp_path / "run.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.write(log, "eval_turns.jsonl")
        archive.writestr("provenance.json", json.dumps({"opponent": "test"}))
    out = tmp_path / "out.json"
    result = subprocess.run(
        [sys.executable, "scripts/convert_model_replay.py", "--zip", str(zip_path),
         "--opponent-id", "test-model", "--out", str(out)],
        capture_output=True,
        text=True,
    )  # fmt: skip
    assert result.returncode == 1, result.stderr
    assert "E3 check failed" in result.stdout
    assert not out.exists()


def test_convert_script_writes_accepted_differences_into_the_provenance(tmp_path: Path) -> None:
    log = tmp_path / "eval_turns.jsonl"
    write_turn_log(log, load_replay(GREEDY, POOL))
    zip_path = tmp_path / "run.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.write(log, "eval_turns.jsonl")
        archive.writestr("provenance.json", json.dumps({"opponent": "test"}))
    out = tmp_path / "out.json"
    result = subprocess.run(
        [sys.executable, "scripts/convert_model_replay.py", "--zip", str(zip_path),
         "--opponent-id", "test-model", "--out", str(out),
         "--accept-e3-differences", "A test of the override."],
        capture_output=True,
        text=True,
    )  # fmt: skip
    assert result.returncode == 0, result.stdout + result.stderr
    assert "E3 check failed" in result.stdout and "accepted" in result.stdout
    check = load_replay(out, POOL).provenance["e3_check"]
    assert check["passed"] is False
    assert check["accepted_because"] == "A test of the override."
    expected = e3_differences(load_replay(GREEDY, POOL), POOL)
    assert check["differences"] == {
        key: {"observed": observed, "e3": e3} for key, (observed, e3) in expected.items()
    }
    # The rest of the provenance is the run's own.
    assert load_replay(out, POOL).provenance["opponent"] == "test"


def test_replay_record_refuses_a_missing_game() -> None:
    others = [game_id for game_id in POOL.games if game_id != CRAB_ID]
    with pytest.raises(ValueError, match=rf"missing \['{CRAB_ID}'\]"):
        replay_record("x", {}, POOL, {g: [] for g in others}, {g: [] for g in others})
