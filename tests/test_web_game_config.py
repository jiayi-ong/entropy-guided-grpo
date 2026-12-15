"""The web game's site configuration (src/web_game/config.py, configs/web_game.json)."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from web_game.config import load_site_config
from web_game.pool import load_pool

POOL = load_pool(Path("webapp/data/dev_c16_pool.json"))
CONFIG = Path("configs/web_game.json")
ROOT = Path(".")


def test_shipped_config_loads() -> None:
    config = load_site_config(CONFIG, POOL, ROOT)
    assert [opponent.id for opponent in config.opponents] == ["sft-3440aa4", "greedy"]
    assert config.grey_out_ruled_out and config.ruled_out_clickable and config.show_timer
    assert len(config.question_labels) == 21
    assert [q.group for q in config.question_labels] == ["body"] * 7 + ["life"] * 8 + ["legs"] * 6
    assert config.display_names["frog (2)"] == "poison frog"
    assert ("crab", "legs") in config.surprising_facts
    assert config.fact_labels["catsize"] == "Cat-sized or bigger"


def drop_question(data: dict[str, Any]) -> None:
    data["question_labels"].pop()


def repeat_question(data: dict[str, Any]) -> None:
    data["question_labels"][-1] = dict(data["question_labels"][0])


def unknown_display_name(data: dict[str, Any]) -> None:
    data["display_names"]["dragon"] = "dragon"


def unknown_surprising_animal(data: dict[str, Any]) -> None:
    data["surprising_facts"].append(["dragon", "legs"])


def unknown_surprising_attribute(data: dict[str, Any]) -> None:
    data["surprising_facts"].append(["crab", "wings"])


def missing_fact_label(data: dict[str, Any]) -> None:
    del data["fact_labels"]["legs"]


def repeated_opponent(data: dict[str, Any]) -> None:
    data["opponents"].append(dict(data["opponents"][0]))


def missing_replay(data: dict[str, Any]) -> None:
    data["opponents"][0]["replay"] = "results/web-replays/nope.json"


def unknown_top_key(data: dict[str, Any]) -> None:
    data["hard_mode"] = True


def unknown_opponent_key(data: dict[str, Any]) -> None:
    data["opponents"][0]["colour"] = "red"


def switch_not_a_bool(data: dict[str, Any]) -> None:
    data["show_timer"] = "yes"


@pytest.mark.parametrize(
    "change,message",
    [
        (drop_question, "question_labels"),
        (repeat_question, "question_labels"),
        (unknown_display_name, "dragon"),
        (unknown_surprising_animal, "dragon"),
        (unknown_surprising_attribute, "wings"),
        (missing_fact_label, "fact_labels"),
        (repeated_opponent, "greedy"),
        (missing_replay, "nope.json"),
        (unknown_top_key, "hard_mode"),
        (unknown_opponent_key, "colour"),
        (switch_not_a_bool, "show_timer"),
    ],
)
def test_config_errors_are_refused(
    tmp_path: Path, change: Callable[[dict[str, Any]], None], message: str
) -> None:
    data = json.loads(CONFIG.read_text(encoding="utf-8"))
    change(data)
    path = tmp_path / "web_game.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_site_config(path, POOL, ROOT)
