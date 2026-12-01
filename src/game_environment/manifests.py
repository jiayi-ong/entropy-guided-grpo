"""Game manifests: generate, check, build, and load them, and convert rows to GameSpec.

Owner: person A. Manifest rows hold each game's private target; never render them into
prompts. to_game_spec turns a row into the shared GameSpec record, so these games enter
the existing environment and rollout code unchanged.
"""

import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from contracts import GameSpec, Scalar
from game_environment.dataset import (
    MANIFEST_VERSION,
    Audit,
    Manifests,
    Schema,
    load_dataset,
    load_spec,
)
from game_environment.profiles import audit_profiles, name_for, write_variant_tables


def _roster_key(profile_ids: list[str]) -> str:
    return ",".join(sorted(profile_ids))


def generate_manifests(
    audit: Audit,
    *,
    seed: int,
    dataset_hash: str,
    n_reserved: int,
    split_sizes: dict[str, int],
    candidate_counts: list[int],
    reserved_games: int,
    reserved_candidate_count: int,
) -> Manifests:
    """Build the reserved-profile set and train/dev/test/reserved game manifests.

    Manifests reference profile IDs only, so the same games serve every name variant and
    named-versus-anonymous comparisons are exactly paired. Unordered rosters are unique
    across all games, which prevents a train roster from reappearing in dev or test.
    Targets are uniform within a roster; display order is a fresh shuffle per game.
    """
    assert set(split_sizes) == {"train", "dev", "test"}, "split_sizes needs train, dev, and test."
    eligible = sorted(p["profile_id"] for p in audit["profiles"] if p["eligible"])
    if n_reserved >= len(eligible):
        raise ValueError(
            f"n_reserved={n_reserved} leaves no ordinary profiles ({len(eligible)} eligible)."
        )
    rng = random.Random(seed)
    reserved = sorted(rng.sample(eligible, n_reserved)) if n_reserved else []
    reserved_set = set(reserved)
    ordinary = [p for p in eligible if p not in reserved_set]
    used: set[str] = set()
    games: list[dict[str, Any]] = []

    def make(split: str, pool: list[str], k: int, n: int) -> None:
        if n and k > len(pool):
            raise ValueError(f"{split}: candidate count {k} exceeds pool of {len(pool)} profiles.")
        made = attempts = 0
        while made < n:
            attempts += 1
            if attempts > 1000 * n:
                raise RuntimeError(f"{split}/c{k}: not enough unique rosters; lower the count.")
            # One sub-seed per game keeps each game reproducible on its own.
            game_seed = rng.getrandbits(32)
            game_rng = random.Random(game_seed)
            roster = sorted(game_rng.sample(pool, k))
            key = _roster_key(roster)
            if key in used:
                continue
            used.add(key)
            order = roster[:]
            game_rng.shuffle(order)
            games.append(
                {
                    "game_id": f"{split}-c{k:02d}-{made:05d}",
                    "split": split,
                    "candidate_count": k,
                    "roster_profile_ids": roster,
                    "displayed_row_order": order,
                    "display_ids": {pid: f"c{i + 1:02d}" for i, pid in enumerate(order)},
                    "target_profile_id": game_rng.choice(roster),  # Private.
                    "manifest_seed": game_seed,
                    "dataset_name": audit["dataset_name"],
                    "dataset_hash": dataset_hash,
                    "schema_version": audit["schema_version"],
                    "manifest_version": MANIFEST_VERSION,
                }
            )
            made += 1

    for k in candidate_counts:
        for split in ("train", "dev", "test"):
            make(split, ordinary, k, split_sizes[split])
    if reserved_games:
        make("reserved", reserved, reserved_candidate_count, reserved_games)
    return {
        "seed": seed,
        "dataset_name": audit["dataset_name"],
        "dataset_hash": dataset_hash,
        "schema_version": audit["schema_version"],
        "manifest_version": MANIFEST_VERSION,
        "reserved_profile_ids": reserved,
        "ordinary_profile_ids": ordinary,
        "games": games,
    }


def check_manifests(manifests: Manifests, audit: Audit) -> list[str]:
    """Return every problem found. An empty list means all checks passed."""
    problems = []
    profiles = {p["profile_id"]: p for p in audit["profiles"]}
    reserved = set(manifests["reserved_profile_ids"])
    roster_split: dict[str, str] = {}
    for game in manifests["games"]:
        game_id, roster = game["game_id"], game["roster_profile_ids"]
        if len(set(roster)) != len(roster) or len(roster) != game["candidate_count"]:
            problems.append(f"{game_id}: roster size/duplicates wrong")
        if any(p not in profiles for p in roster):
            problems.append(f"{game_id}: unknown profile id")
            continue
        if game["target_profile_id"] not in roster:
            problems.append(f"{game_id}: target not in roster")
        if sorted(game["displayed_row_order"]) != sorted(roster):
            problems.append(f"{game_id}: display order is not a permutation of the roster")
        if any(not profiles[p]["eligible"] for p in roster):
            problems.append(f"{game_id}: ineligible profile in roster")
        if game["schema_version"] != audit["schema_version"]:
            problems.append(f"{game_id}: schema version mismatch")
        if game["split"] == "reserved":
            if not set(roster) <= reserved:
                problems.append(f"{game_id}: reserved game uses ordinary profiles")
        elif set(roster) & reserved:
            problems.append(f"{game_id}: reserved profile in {game['split']} game")
        attributes = [tuple(profiles[p]["attributes"].values()) for p in roster]
        if len(set(attributes)) != len(attributes):
            problems.append(f"{game_id}: indistinguishable profiles in roster")
        key = _roster_key(roster)
        if key in roster_split and roster_split[key] != game["split"]:
            problems.append(f"{game_id}: roster also used in split {roster_split[key]}")
        roster_split.setdefault(key, game["split"])
    ids = [g["game_id"] for g in manifests["games"]]
    if len(ids) != len(set(ids)):
        problems.append("duplicate game ids")
    return problems


def manifests_digest(manifests: Manifests) -> str:
    return hashlib.sha256(json.dumps(manifests, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class DataProtocol:
    """Shared data settings. Values marked DRAFT must be agreed and frozen before main runs."""

    spec_path: str = "configs/datasets/uci_zoo.json"
    excluded_row_ids: tuple[str, ...] = ()  # Default keeps "girl" (r030); see DATA_DECISIONS.
    excluded_profile_ids: tuple[str, ...] = ()
    anonymous_seed: int = 20261125
    manifest_seed: int = 20261124
    n_reserved_profiles: int = 16
    split_sizes: dict[str, int] = field(
        default_factory=lambda: {"train": 2000, "dev": 200, "test": 500}
    )
    candidate_counts: tuple[int, ...] = (16, 32)  # DRAFT: the pilot chooses one main size.
    reserved_games: int = 100
    reserved_candidate_count: int = 8


def build_data(protocol: DataProtocol, root: Path) -> dict[str, Any]:
    """Run the whole data pipeline and write its outputs under root/data.

    Writes, for dataset <name>:
        data/processed/<name>/schema.json, profile_audit.json, profiles_named.csv,
        profiles_anonymous.csv, and data/manifests/<name>/games.jsonl (private: contains
        targets) plus splits.json (counts, hashes, and check results).

    Returns:
        The summary that is also saved as splits.json. Check summary["checks_passed"].
    """
    spec = load_spec(root / protocol.spec_path)
    rows, schema, dataset_hash = load_dataset(spec, root)
    audit = audit_profiles(
        rows,
        schema,
        excluded_row_ids=list(protocol.excluded_row_ids),
        excluded_profile_ids=list(protocol.excluded_profile_ids),
        flag_names=list(spec["flag_names"]),
        anonymous_seed=protocol.anonymous_seed,
    )
    audit["dataset_sha256"] = dataset_hash
    settings: dict[str, Any] = dict(
        seed=protocol.manifest_seed,
        dataset_hash=dataset_hash,
        n_reserved=protocol.n_reserved_profiles,
        split_sizes=dict(protocol.split_sizes),
        candidate_counts=list(protocol.candidate_counts),
        reserved_games=protocol.reserved_games,
        reserved_candidate_count=protocol.reserved_candidate_count,
    )
    manifests = generate_manifests(audit, **settings)
    problems = check_manifests(manifests, audit)
    if manifests_digest(generate_manifests(audit, **settings)) != manifests_digest(manifests):
        problems.append("manifest generation is not deterministic")

    processed = root / "data" / "processed" / schema.dataset_name
    manifest_dir = root / "data" / "manifests" / schema.dataset_name
    processed.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    schema_record = {**schema.to_dict(), "schema_version": schema.version}
    (processed / "schema.json").write_text(json.dumps(schema_record, indent=1), encoding="utf-8")
    (processed / "profile_audit.json").write_text(json.dumps(audit, indent=1), encoding="utf-8")
    write_variant_tables(audit, processed)
    with (manifest_dir / "games.jsonl").open("w", encoding="utf-8") as handle:
        for game in manifests["games"]:
            handle.write(json.dumps(game) + "\n")
    counts = Counter((g["split"], g["candidate_count"]) for g in manifests["games"])
    summary = {
        "dataset_name": schema.dataset_name,
        "dataset_sha256": dataset_hash,
        "schema_version": schema.version,
        "attribute_types": dict(Counter(a.type for a in schema.attributes)),
        "n_attributes": len(schema.attributes),
        "seed": manifests["seed"],
        "manifest_version": manifests["manifest_version"],
        "protocol": asdict(protocol),
        "n_rows": audit["n_rows"],
        "n_profiles": audit["n_profiles"],
        "n_eligible_profiles": audit["n_eligible_profiles"],
        "reserved_profile_ids": manifests["reserved_profile_ids"],
        "ordinary_profile_ids": manifests["ordinary_profile_ids"],
        "game_counts": {f"{s}/c{k}": n for (s, k), n in sorted(counts.items())},
        "manifests_sha256": manifests_digest(manifests),
        "checks_passed": not problems,
        "problems": problems[:50],
    }
    (manifest_dir / "splits.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def load_manifest(path: Path) -> list[dict[str, Any]]:
    """Load games.jsonl. Rows contain the private target; never render them into prompts."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def to_game_spec(
    game: dict[str, Any],
    profiles: dict[str, dict[str, Any]],
    schema: Schema,
    *,
    variant: str,
    max_moves: int,
) -> GameSpec:
    """Convert one manifest row into the shared GameSpec used by the environment and rollouts.

    Candidates are keyed by the variant's name and inserted in the manifest's display
    order, because the rollout prompt numbers rows G0, G1, ... in dict order. Boolean
    attributes become Python bools so that equality predicates on True/False behave as the
    shared parser expects; 0/1 integers would also compare equal to True/False, but explicit
    bools keep the rendered table unambiguous.

    Args:
        game: One row of games.jsonl, including its private target.
        profiles: Audited profiles by ID, from load_audit.
        schema: The schema the manifest was built with.
        variant: Which names to show: "named" or "anonymous".
        max_moves: Move limit for the game.

    Returns:
        The game as a shared GameSpec. Its target_id is private.

    Raises:
        ValueError: If the manifest and schema versions differ, or variant is unknown.
        AssertionError: If displayed names repeat or the target is not in the roster.
    """
    if game["schema_version"] != schema.version:
        raise ValueError(f"{game['game_id']}: manifest and audit schema versions differ.")
    kinds = {a.name: a.type for a in schema.attributes}
    candidates: dict[str, dict[str, Scalar]] = {}
    target_name = ""
    for profile_id in game["displayed_row_order"]:
        profile = profiles[profile_id]
        name = name_for(profile, variant)
        assert name not in candidates, f"{game['game_id']}: duplicate displayed name {name!r}."
        candidates[name] = {
            attribute: bool(value) if kinds[attribute] == "boolean" else value
            for attribute, value in profile["attributes"].items()
        }
        if profile_id == game["target_profile_id"]:
            target_name = name
    assert target_name, f"{game['game_id']}: target is not in the displayed roster."
    return GameSpec(game["game_id"], candidates, target_name, max_moves)
