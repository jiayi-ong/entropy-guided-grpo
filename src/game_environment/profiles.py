"""Profile audit: group identical rows, choose representatives, and name profiles.

Owner: person A. Every profile has a real name and an anonymous name, so the same game
can be shown in either variant.
"""

import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from game_environment.dataset import NAME_VARIANTS, Audit, Row, Schema, Value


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


def name_for(profile: dict[str, Any], variant: str) -> str:
    """The name shown to the policy for one profile in one dataset variant."""
    if variant == "named":
        return str(profile["display_name"])
    if variant == "anonymous":
        return str(profile["anonymous_name"])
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


def load_audit(path: Path) -> tuple[dict[str, dict[str, Any]], Schema]:
    """Load profile_audit.json as (profiles by ID, schema)."""
    audit = json.loads(path.read_text(encoding="utf-8"))
    return {p["profile_id"]: p for p in audit["profiles"]}, Schema.from_dict(audit["schema"])
