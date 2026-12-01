"""Dataset spec, schema inference, profile audit, name variants, and game manifests.

Owner: person A. Nothing here hard-codes UCI Zoo. A dataset is described by a small
JSON spec (configs/datasets/*.json). The attribute schema is inferred from the data,
with optional per-column overrides.

Attribute types:
    boolean      values 0/1, true/false, or yes/no. Predicates: eq true or false.
    numeric      integers or floats. Predicates: eq/gt/ge/lt/le with a threshold.
    categorical  anything else (strings). Predicates: eq one observed value.

Likelihoods are deterministic: an object either satisfies a predicate or it does not.
Beliefs therefore stay uniform over the surviving set, and H = log2(surviving count).

The last section converts a manifest row into the shared GameSpec record so these games
enter the existing environment and rollout code unchanged.
"""

import csv
import hashlib
import io
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from contracts import GameSpec, Scalar

MANIFEST_VERSION = "0.2"
BOOL_TOKENS = {
    "0": 0,
    "1": 1,
    "false": 0,
    "true": 1,
    "no": 0,
    "yes": 1,
    "f": 0,
    "t": 1,
    "n": 0,
    "y": 1,
}
ATTRIBUTE_TYPES = ("boolean", "numeric", "categorical")
OPS_BY_TYPE = {
    "boolean": ("eq",),
    "categorical": ("eq",),
    "numeric": ("eq", "gt", "ge", "lt", "le"),
}
NAME_VARIANTS = ("named", "anonymous", "masked")

type Value = int | float | str
type Manifests = dict[str, Any]
type Audit = dict[str, Any]


# Schema


@dataclass(frozen=True)
class Attribute:
    """One question-able column. Booleans are stored as 0/1 in the domain."""

    name: str
    type: str
    domain: tuple[Value, ...]
    definition: str
    thresholds: tuple[Value, ...] = ()

    @property
    def ops(self) -> tuple[str, ...]:
        return OPS_BY_TYPE[self.type]


@dataclass(frozen=True)
class Schema:
    """Ordered attributes of one dataset."""

    dataset_name: str
    attributes: tuple[Attribute, ...]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(a.name for a in self.attributes)

    def __getitem__(self, name: str) -> Attribute:
        for attribute in self.attributes:
            if attribute.name == name:
                return attribute
        raise KeyError(name)

    def __contains__(self, name: object) -> bool:
        return name in self.names

    def to_dict(self) -> dict[str, Any]:
        """JSON description, used in manifests and in the parser prompt."""
        return {
            "dataset_name": self.dataset_name,
            "attributes": [
                {
                    **asdict(a),
                    "ops": list(a.ops),
                    "domain": list(a.domain),
                    "thresholds": list(a.thresholds),
                }
                for a in self.attributes
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Schema":
        return cls(
            data["dataset_name"],
            tuple(
                Attribute(
                    a["name"],
                    a["type"],
                    tuple(a["domain"]),
                    a["definition"],
                    tuple(a["thresholds"]),
                )
                for a in data["attributes"]
            ),
        )

    @property
    def version(self) -> str:
        """Content hash. It changes whenever attributes, domains, thresholds, or definitions do."""
        digest = hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()
        return "s-" + digest[:10]


# Loading


@dataclass(frozen=True)
class Row:
    """One source row. row_id "r001" is the first data row of the file."""

    row_id: str
    name: str
    values: tuple[Value, ...]
    extra: dict[str, str] = field(default_factory=dict, hash=False, compare=False)


def load_spec(path: Path) -> dict[str, Any]:
    """Read a dataset spec and fill the documented defaults explicitly."""
    spec: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    spec.setdefault("header", True)
    spec.setdefault("delimiter", ",")
    spec.setdefault("exclude_columns", [])
    spec.setdefault("attributes", {})
    spec.setdefault("numeric_thresholds", "integer_range")
    spec.setdefault("flag_names", [])
    for required in ("name", "source", "name_column"):
        if required not in spec:
            raise ValueError(f"Dataset spec is missing {required!r}.")
    return spec


def _infer_type(raw: list[str]) -> str:
    """0/1 or yes/no columns are boolean, all-number columns numeric, the rest categorical.

    A numeric column that only ever holds 0 and 1 becomes boolean. Override it in the
    spec if that is unwanted.
    """
    low = {v.strip().lower() for v in raw}
    if low <= {"0", "1"} or low <= {"true", "false", "yes", "no", "t", "f", "y", "n"}:
        return "boolean"
    try:
        [float(v) for v in raw]
    except ValueError:
        return "categorical"
    return "numeric"


def _convert(value: str, kind: str) -> Value:
    value = value.strip()
    if kind == "boolean":
        return BOOL_TOKENS[value.lower()]
    if kind == "numeric":
        number = float(value)
        return int(number) if number.is_integer() else number
    return value


def load_dataset(spec: dict[str, Any], root: Path) -> tuple[list[Row], Schema, str]:
    """Read the source table and infer the schema.

    Returns:
        The rows, the schema, and the SHA-256 of the source file.
    """
    source = root / spec["source"]
    text = source.read_text(encoding="utf-8")
    reader = csv.reader(io.StringIO(text), delimiter=spec["delimiter"])
    table = [[c.strip() for c in r] for r in reader if r and any(c.strip() for c in r)]
    if spec["header"]:
        columns, table = table[0], table[1:]
    else:
        columns = list(spec.get("columns") or [])
        if not columns:
            raise ValueError("header: false requires a 'columns' list in the spec.")
    if len(set(columns)) != len(columns):
        raise ValueError("Duplicate column names.")
    for index, row in enumerate(table, start=1):
        if len(row) != len(columns):
            raise ValueError(f"Row {index}: expected {len(columns)} fields, got {len(row)}.")
    name_column = spec["name_column"]
    if name_column not in columns:
        raise ValueError(f"name_column {name_column!r} is not a column.")
    excluded = set(spec["exclude_columns"]) | {name_column}
    attribute_columns = [c for c in columns if c not in excluded]
    if not attribute_columns:
        raise ValueError("No attribute columns are left after exclusions.")

    overrides: dict[str, dict[str, Any]] = spec["attributes"] or {}
    unknown = set(overrides) - set(attribute_columns)
    if unknown:
        raise ValueError(f"Overrides name unknown or excluded columns: {sorted(unknown)}.")
    index_of = {c: columns.index(c) for c in columns}
    attributes = []
    for column in attribute_columns:
        raw = [r[index_of[column]] for r in table]
        override = overrides.get(column) or {}
        kind = override.get("type") or _infer_type(raw)
        if kind not in ATTRIBUTE_TYPES:
            raise ValueError(f"{column}: unknown type {kind!r}.")
        try:
            values = [_convert(v, kind) for v in raw]
        except (KeyError, ValueError) as error:
            raise ValueError(f"Column {column!r} cannot be read as {kind}: {error}") from None
        domain: tuple[Value, ...] = (0, 1) if kind == "boolean" else tuple(sorted(set(values)))
        thresholds: tuple[Value, ...] = ()
        if kind == "numeric":
            if "thresholds" in override:
                thresholds = tuple(override["thresholds"])
            elif spec["numeric_thresholds"] == "integer_range" and all(
                isinstance(v, int) for v in domain
            ):
                thresholds = tuple(range(int(domain[0]), int(domain[-1]) + 1))
            else:
                thresholds = domain
        definition = override.get("definition") or column.replace("_", " ")
        attributes.append(Attribute(column, kind, domain, definition, thresholds))
    schema = Schema(spec["name"], tuple(attributes))

    rows = []
    for index, row in enumerate(table, start=1):
        values_in_order = tuple(_convert(row[index_of[a.name]], a.type) for a in attributes)
        extra = {c: row[index_of[c]] for c in spec["exclude_columns"]}
        rows.append(Row(f"r{index:03d}", row[index_of[name_column]], values_in_order, extra))
    return rows, schema, hashlib.sha256(source.read_bytes()).hexdigest()


# Profile audit and name variants


def profile_id_for(schema: Schema, values: tuple[Value, ...]) -> str:
    """Depends only on attribute names and values, never on object names or labels."""
    key = json.dumps(sorted(zip(schema.names, values, strict=True)), default=str)
    return "p" + hashlib.sha1(key.encode()).hexdigest()[:10]


def anonymous_label(index: int) -> str:
    """Spreadsheet-style labels: 0 is A, 25 is Z, 26 is AA, 27 is AB."""
    label = ""
    index += 1
    while index:
        index, remainder = divmod(index - 1, 26)
        label = chr(65 + remainder) + label
    return label


def audit_profiles(
    rows: list[Row],
    schema: Schema,
    *,
    excluded_row_ids: list[str],
    excluded_profile_ids: list[str],
    flag_names: list[str],
    anonymous_seed: int,
) -> Audit:
    """Group rows with identical attributes into profiles, pick representatives, flag issues.

    Rows with identical attributes cannot be told apart by any question, so a game may
    contain at most one of them. Each profile gets two names:
        display_name    the representative's real name, made unique if names collide.
        anonymous_name  A, B, ..., AA, ... assigned in a seeded random order, so the label
                        carries no information about the real name or the file order.
    """
    excluded_rows, excluded_profiles = set(excluded_row_ids), set(excluded_profile_ids)
    flagged = set(flag_names)
    groups: dict[tuple[Value, ...], list[Row]] = {}
    for row in rows:
        groups.setdefault(row.values, []).append(row)
    name_counts = Counter(row.name for row in rows)

    profiles: list[dict[str, Any]] = []
    seen: set[str] = set()
    for values, members in groups.items():
        profile_id = profile_id_for(schema, values)
        if profile_id in seen:
            raise RuntimeError(f"Profile ID collision: {profile_id}.")
        seen.add(profile_id)
        eligible_members = [m for m in members if m.row_id not in excluded_rows]
        representative = (eligible_members or members)[0]
        flags = []
        for column in sorted({k for m in members for k in m.extra}):
            if len({m.extra.get(column) for m in members}) > 1:
                flags.append(f"members_differ_in_{column}")
        if any(name_counts[m.name] > 1 for m in members):
            flags.append("duplicated_name")
        if any(m.name in flagged for m in members):
            flags.append("name_flagged_for_review")
        profiles.append(
            {
                "profile_id": profile_id,
                "attributes": dict(zip(schema.names, values, strict=True)),
                "representative_row_id": representative.row_id,
                "representative_name": representative.name,
                "member_row_ids": [m.row_id for m in members],
                "member_names": [m.name for m in members],
                "excluded_columns": {
                    c: sorted({m.extra[c] for m in members}) for c in representative.extra
                },
                "eligible": bool(eligible_members) and profile_id not in excluded_profiles,
                "review_flags": flags,
            }
        )

    used: Counter[str] = Counter()
    for profile in sorted(profiles, key=lambda p: p["representative_row_id"]):
        name = profile["representative_name"]
        used[name] += 1
        profile["display_name"] = name if used[name] == 1 else f"{name} ({used[name]})"
        if used[name] > 1:
            profile["review_flags"].append("display_name_disambiguated")
    order = sorted(p["profile_id"] for p in profiles)
    random.Random(anonymous_seed).shuffle(order)
    anonymous = {profile_id: anonymous_label(i) for i, profile_id in enumerate(order)}
    for profile in profiles:
        profile["anonymous_name"] = anonymous[profile["profile_id"]]

    profiles.sort(key=lambda p: p["profile_id"])
    return {
        "dataset_name": schema.dataset_name,
        "schema": schema.to_dict(),
        "schema_version": schema.version,
        "n_rows": len(rows),
        "n_profiles": len(profiles),
        "n_eligible_profiles": sum(p["eligible"] for p in profiles),
        "duplicated_names": sorted(n for n, c in name_counts.items() if c > 1),
        "anonymous_seed": anonymous_seed,
        "profiles": profiles,
    }


def name_for(profile: dict[str, Any], variant: str, display_id: str) -> str:
    """The name shown to the policy for one profile in one dataset variant."""
    if variant == "named":
        return str(profile["display_name"])
    if variant == "anonymous":
        return str(profile["anonymous_name"])
    if variant == "masked":
        return display_id
    raise ValueError(f"Unknown name variant {variant!r}; use one of {NAME_VARIANTS}.")


def write_variant_tables(audit: Audit, out_dir: Path) -> dict[str, Path]:
    """Write the named and anonymous tables as CSV, one row per eligible profile."""
    schema = Schema.from_dict(audit["schema"])
    out_dir.mkdir(parents=True, exist_ok=True)
    eligible = [p for p in audit["profiles"] if p["eligible"]]
    paths = {}
    for variant, key in (("named", "display_name"), ("anonymous", "anonymous_name")):
        if variant == "named":
            ordered = sorted(eligible, key=lambda p: str(p["display_name"]))
        else:
            # Anonymous labels sort as A..Z, AA.., not alphabetically.
            ordered = sorted(
                eligible, key=lambda p: (len(p["anonymous_name"]), p["anonymous_name"])
            )
        path = out_dir / f"profiles_{variant}.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["profile_id", "name", *schema.names])
            for profile in ordered:
                attributes = [profile["attributes"][a] for a in schema.names]
                writer.writerow([profile["profile_id"], profile[key], *attributes])
        paths[variant] = path
    return paths


# Manifests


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
            make(split, ordinary, k, split_sizes.get(split, 0))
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


# Build and load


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


def load_audit(path: Path) -> tuple[dict[str, dict[str, Any]], Schema]:
    """Load profile_audit.json as (profiles by ID, schema)."""
    audit = json.loads(path.read_text(encoding="utf-8"))
    return {p["profile_id"]: p for p in audit["profiles"]}, Schema.from_dict(audit["schema"])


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
    """
    if game["schema_version"] != schema.version:
        raise ValueError(f"{game['game_id']}: manifest and audit schema versions differ.")
    kinds = {a.name: a.type for a in schema.attributes}
    candidates: dict[str, dict[str, Scalar]] = {}
    target_name = ""
    for profile_id in game["displayed_row_order"]:
        profile = profiles[profile_id]
        name = name_for(profile, variant, game["display_ids"][profile_id])
        assert name not in candidates, f"{game['game_id']}: duplicate displayed name {name!r}."
        candidates[name] = {
            attribute: bool(value) if kinds[attribute] == "boolean" else value
            for attribute, value in profile["attributes"].items()
        }
        if profile_id == game["target_profile_id"]:
            target_name = name
    assert target_name, f"{game['game_id']}: target is not in the displayed roster."
    return GameSpec(game["game_id"], candidates, target_name, max_moves)
