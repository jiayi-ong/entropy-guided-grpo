"""The web game's site configuration: difficulty switches, opponents and display text.

configs/web_game.json is checked against the pool when the server starts, so a typo (an
animal or question that does not exist, a missing replay file, an unknown key) stops the
server at once instead of showing a broken page.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from contracts import Scalar
from web_game.pool import GamePool

GROUPS = ("body", "life", "legs")
TOP_KEYS = {
    "pool",
    "static_dir",
    "grey_out_ruled_out",
    "ruled_out_clickable",
    "show_timer",
    "opponents",
    "display_names",
    "question_labels",
    "fact_labels",
    "surprising_facts",
}
SWITCHES = ("grey_out_ruled_out", "ruled_out_clickable", "show_timer")
OPPONENT_KEYS = {"id", "label", "short_name", "description", "replay"}
QUESTION_KEYS = {"attribute", "value", "label", "group"}


@dataclass(frozen=True)
class OpponentConfig:
    """One opponent the player can choose."""

    id: str
    label: str  # Shown in the drop-down, for example "Greedy algorithm".
    short_name: str  # Used in sentences, for example "the greedy algorithm".
    description: str
    replay: str  # The replay file, relative to the repository root.


@dataclass(frozen=True)
class QuestionLabel:
    """How one catalog question is shown."""

    attribute: str
    value: Scalar
    label: str
    group: Literal["body", "life", "legs"]


@dataclass(frozen=True)
class SiteConfig:
    """The validated site configuration."""

    pool: str
    static_dir: str
    # Difficulty: grey out the animals the answers have ruled out, and whether a greyed
    # animal can still be guessed. With greying off, the page gets no "animals left" counts.
    grey_out_ruled_out: bool
    ruled_out_clickable: bool
    show_timer: bool  # Stress: show the timer during the game.
    opponents: list[OpponentConfig]
    display_names: dict[str, str]  # Data name to the name shown, where they differ.
    question_labels: list[QuestionLabel]  # In display order.
    fact_labels: dict[str, str]  # Attribute to its short label in the facts list.
    surprising_facts: list[tuple[str, str]]  # (animal, attribute) pairs to highlight.


def check_keys(data: dict[str, Any], expected: set[str], where: str) -> None:
    """Raise ValueError if a JSON object has unknown or missing keys."""
    unknown = sorted(set(data) - expected)
    missing = sorted(expected - set(data))
    if unknown or missing:
        raise ValueError(f"{where}: unknown keys {unknown}, missing keys {missing}.")


def load_site_config(path: Path, pool: GamePool, root: Path) -> SiteConfig:
    """Load and check the site configuration.

    Args:
        path: The config file.
        pool: The pool the config describes.
        root: The folder the config's paths are relative to.

    Returns:
        The configuration.

    Raises:
        ValueError: If a key is unknown or missing, a switch is not true or false, the
            question labels do not cover the catalog exactly once each, a named animal or
            attribute is not in the pool, the fact labels differ from the attributes,
            opponent IDs repeat, or a replay file is missing.
    """
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    check_keys(data, TOP_KEYS, str(path))
    for switch in SWITCHES:
        if not isinstance(data[switch], bool):
            raise ValueError(f"{switch} must be true or false.")

    opponents = []
    for entry in data["opponents"]:
        check_keys(entry, OPPONENT_KEYS, f"opponent {entry.get('id')}")
        if not (root / entry["replay"]).is_file():
            raise ValueError(f"Opponent {entry['id']}: replay {entry['replay']} does not exist.")
        opponents.append(OpponentConfig(**entry))
    ids = [opponent.id for opponent in opponents]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError(f"Opponent IDs must be present and different: {ids}.")

    questions = []
    for entry in data["question_labels"]:
        check_keys(entry, QUESTION_KEYS, f"question label {entry.get('label')}")
        if entry["group"] not in GROUPS:
            raise ValueError(f"Question label {entry['label']}: unknown group {entry['group']}.")
        questions.append(QuestionLabel(**entry))
    labelled = [(q.attribute, q.value) for q in questions]
    catalog = {(p.attribute, p.value) for p in pool.catalog}
    if len(set(labelled)) != len(labelled) or set(labelled) != catalog:
        raise ValueError("question_labels must name every catalog question exactly once.")

    attributes = set(pool.definitions)
    if set(data["fact_labels"]) != attributes:
        raise ValueError("fact_labels must name every attribute exactly once.")
    for name in data["display_names"]:
        if name not in pool.animals:
            raise ValueError(f"display_names: {name} is not an animal in the pool.")
    surprising = [(animal, attribute) for animal, attribute in data["surprising_facts"]]
    for animal, attribute in surprising:
        if animal not in pool.animals or attribute not in attributes:
            raise ValueError(f"surprising_facts: {animal}, {attribute} is not in the pool.")

    return SiteConfig(
        pool=data["pool"],
        static_dir=data["static_dir"],
        grey_out_ruled_out=data["grey_out_ruled_out"],
        ruled_out_clickable=data["ruled_out_clickable"],
        show_timer=data["show_timer"],
        opponents=opponents,
        display_names=dict(data["display_names"]),
        question_labels=questions,
        fact_labels=dict(data["fact_labels"]),
        surprising_facts=surprising,
    )
