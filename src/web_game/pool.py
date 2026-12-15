"""The web game's pool: the dev games the site plays, saved in one self-contained file.

The pool file holds the manifest rows (with their private targets), the profiles those games
use and the schema. The server needs nothing else from data/, so the deployed container never
holds the full manifest. The pool is public in practice: the manifests can be rebuilt from the
repository, which the design accepts (section 4.5).
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from baselines_sft.catalog import question_catalog
from contracts import GameSpec, Predicate, Scalar
from game_environment.dataset import Schema
from game_environment.manifests import load_manifest, to_game_spec
from game_environment.profiles import name_for
from integration.artifacts import write_json

POOL_FORMAT = "web-pool-v1"
# The site shows animal names, as the model's prompt did (the named variant).
VARIANT = "named"


@dataclass(frozen=True)
class Animal:
    """One animal (profile) as the site shows it."""

    profile_id: str
    name: str  # The data's display name, for example "frog (2)".
    facts: dict[str, Scalar]  # Attribute to value, in schema order.


@dataclass(frozen=True)
class GamePool:
    """The games the site plays, with what is needed to render and score them."""

    games: dict[str, GameSpec]  # Game ID to game, in manifest order. Targets are private.
    animals: dict[str, Animal]  # Display name to animal, for every animal in the games.
    catalog: list[Predicate]  # The question catalog; Q-numbers are positions in it.
    definitions: dict[str, str]  # Attribute to its plain-English definition.
    manifests_sha256: str


def build_pool_file(
    manifest_path: Path,
    audit_path: Path,
    out_path: Path,
    *,
    manifests_sha256: str,
    split: str = "dev",
    candidate_count: int = 16,
    max_moves: int = 20,
) -> None:
    """Write the pool file for one split and candidate count.

    Args:
        manifest_path: games.jsonl written by build_data.
        audit_path: profile_audit.json written by build_data.
        out_path: Where to write the pool file.
        manifests_sha256: The manifests' recorded hash, kept for provenance.
        split: The manifest split to take the games from.
        candidate_count: The number of candidates per game.
        max_moves: The move limit stored with the games.

    Raises:
        ValueError: If no game matches the split and candidate count.
    """
    rows = [
        row
        for row in load_manifest(manifest_path)
        if row["split"] == split and row["candidate_count"] == candidate_count
    ]
    if not rows:
        raise ValueError(f"The manifest has no {split} games with {candidate_count} candidates.")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    used = {profile_id for row in rows for profile_id in row["roster_profile_ids"]}
    profiles = {p["profile_id"]: p for p in audit["profiles"] if p["profile_id"] in used}
    write_json(
        out_path,
        {
            "format": POOL_FORMAT,
            "split": split,
            "candidate_count": candidate_count,
            "max_moves": max_moves,
            "manifests_sha256": manifests_sha256,
            "schema": audit["schema"],
            "profiles": profiles,
            "games": rows,
        },
    )


def load_pool(path: Path) -> GamePool:
    """Load a pool file and build its games.

    Args:
        path: A file written by build_pool_file.

    Returns:
        The pool, with games built by to_game_spec in the named variant.

    Raises:
        ValueError: If the file has another format.
    """
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if data.get("format") != POOL_FORMAT:
        raise ValueError(f"{path} is not a {POOL_FORMAT} file.")
    schema = Schema.from_dict(data["schema"])
    profiles: dict[str, dict[str, Any]] = data["profiles"]
    games = {
        row["game_id"]: to_game_spec(
            row, profiles, schema, variant=VARIANT, max_moves=data["max_moves"]
        )
        for row in data["games"]
    }
    animals: dict[str, Animal] = {}
    for profile_id, profile in profiles.items():
        name = name_for(profile, VARIANT)
        # Facts use the same conversion as the games, so the two can never disagree.
        any_game = next(g for g in games.values() if name in g.candidates)
        animals[name] = Animal(profile_id, name, dict(any_game.candidates[name]))
    return GamePool(
        games=games,
        animals=animals,
        catalog=question_catalog(schema),
        definitions={attribute.name: attribute.definition for attribute in schema.attributes},
        manifests_sha256=data["manifests_sha256"],
    )
