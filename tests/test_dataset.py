"""Audit, manifest, and GameSpec conversion checks on UCI Zoo (person A data pipeline)."""

import json
import math
from pathlib import Path
from typing import Any

import pytest

from baselines_sft.catalog import question_catalog
from game_environment.dataset import Schema, load_dataset, load_spec
from game_environment.environment import TableGameEnvironment
from game_environment.manifests import (
    DataProtocol,
    build_data,
    check_manifests,
    generate_manifests,
    load_manifest,
    manifests_digest,
    to_game_spec,
)
from game_environment.profiles import audit_profiles, load_audit
from parser.deterministic import QuestionIDParser
from rl_pipeline.rollout import public_prompt

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "configs" / "datasets" / "uci_zoo.json"
SMALL: dict[str, Any] = dict(
    n_reserved=16,
    split_sizes={"train": 200, "dev": 50, "test": 100},
    candidate_counts=[16, 32],
    reserved_games=100,
    reserved_candidate_count=8,
)

type Zoo = tuple[Any, Schema, dict[str, Any]]


def _audit(rows: Any, schema: Schema, excluded_row_ids: list[str] | None = None) -> Any:
    return audit_profiles(
        rows,
        schema,
        excluded_row_ids=excluded_row_ids or [],
        excluded_profile_ids=[],
        flag_names=["girl"],
        anonymous_seed=0,
    )


@pytest.fixture(scope="module")
def zoo() -> Zoo:
    rows, schema, _ = load_dataset(load_spec(SPEC), ROOT)
    return rows, schema, _audit(rows, schema)


def test_zoo_schema_inferred(zoo: Zoo) -> None:
    _, schema, _ = zoo
    assert len(schema.attributes) == 16
    assert "type" not in schema and "animal_name" not in schema
    assert schema["legs"].type == "numeric" and schema["legs"].domain == (0, 2, 4, 5, 6, 8)
    assert schema["legs"].thresholds == tuple(range(0, 9))
    assert sum(a.type == "boolean" for a in schema.attributes) == 15
    # A full definition, including its comma, must reach the policy and parser.
    assert schema["aquatic"].definition.endswith("not swimming ability)")


def test_row_and_profile_counts(zoo: Zoo) -> None:
    _, _, audit = zoo
    assert audit["n_rows"] == 101
    assert audit["n_profiles"] == 59
    assert audit["duplicated_names"] == ["frog"]


def test_names_unique_in_both_variants(zoo: Zoo) -> None:
    _, _, audit = zoo
    for key in ("display_name", "anonymous_name"):
        names = [p[key] for p in audit["profiles"]]
        assert len(names) == len(set(names))


def test_anonymous_labels_do_not_follow_file_order(zoo: Zoo) -> None:
    _, _, audit = zoo
    by_row = sorted(audit["profiles"], key=lambda p: p["representative_row_id"])
    assert [p["anonymous_name"] for p in by_row[:5]] != ["A", "B", "C", "D", "E"]


def test_row_exclusion(zoo: Zoo) -> None:
    rows, schema, _ = zoo
    girl = next(r for r in rows if r.name == "girl")
    assert _audit(rows, schema, [girl.row_id])["n_eligible_profiles"] == 58


def test_manifests_pass_checks_and_are_deterministic(zoo: Zoo) -> None:
    _, _, audit = zoo
    first = generate_manifests(audit, seed=7, dataset_hash="h", **SMALL)
    second = generate_manifests(audit, seed=7, dataset_hash="h", **SMALL)
    other = generate_manifests(audit, seed=8, dataset_hash="h", **SMALL)
    assert check_manifests(first, audit) == []
    assert manifests_digest(first) == manifests_digest(second)
    assert manifests_digest(other) != manifests_digest(first)
    assert len(first["reserved_profile_ids"]) == 16
    assert len(first["ordinary_profile_ids"]) == 43


def test_check_catches_leaks(zoo: Zoo) -> None:
    _, _, audit = zoo
    manifests = generate_manifests(audit, seed=7, dataset_hash="h", **SMALL)
    bad = dict(manifests, games=[dict(g) for g in manifests["games"]])
    train = next(g for g in bad["games"] if g["split"] == "train")
    leaked = train["roster_profile_ids"][:-1] + [manifests["reserved_profile_ids"][0]]
    train["roster_profile_ids"] = sorted(leaked)
    dev = next(
        g
        for g in bad["games"]
        if g["split"] == "dev" and g["candidate_count"] == train["candidate_count"]
    )
    dev["roster_profile_ids"] = train["roster_profile_ids"]
    problems = " ".join(check_manifests(bad, audit))
    assert "reserved profile in train" in problems
    assert "also used in split" in problems


def test_too_small_dataset_gives_clear_error(zoo: Zoo) -> None:
    _, _, audit = zoo
    with pytest.raises(ValueError, match="exceeds pool"):
        generate_manifests(audit, seed=1, dataset_hash="h", **dict(SMALL, candidate_counts=[64]))


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("built")
    for relative in ("configs/datasets/uci_zoo.json", "data/raw/zoo.data"):
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_bytes((ROOT / relative).read_bytes())
    protocol = DataProtocol(split_sizes={"train": 20, "dev": 10, "test": 10}, reserved_games=5)
    summary = build_data(protocol, root)
    assert summary["checks_passed"], summary["problems"]
    return root


def test_build_writes_outputs(built: Path) -> None:
    summary = json.loads((built / "data/manifests/uci_zoo/splits.json").read_text())
    assert summary["game_counts"]["dev/c16"] == 10
    assert summary["protocol"]["manifest_seed"] == 20261124
    for name in ("schema.json", "profile_audit.json", "profiles_named.csv"):
        assert (built / "data/processed/uci_zoo" / name).is_file()


def test_same_game_in_every_variant_has_same_target_profile(built: Path) -> None:
    profiles, schema = load_audit(built / "data/processed/uci_zoo/profile_audit.json")
    game = load_manifest(built / "data/manifests/uci_zoo/games.jsonl")[0]
    specs = {
        variant: to_game_spec(game, profiles, schema, variant=variant, max_moves=20)
        for variant in ("named", "anonymous")
    }
    target_rows = {variant: spec.candidates[spec.target_id] for variant, spec in specs.items()}
    assert target_rows["named"] == target_rows["anonymous"]
    assert isinstance(target_rows["named"]["hair"], bool)
    assert isinstance(target_rows["named"]["legs"], int)
    # The real name must not leak into the anonymous prompt.
    named_target = specs["named"].target_id
    prompt = public_prompt(specs["anonymous"], catalog=question_catalog(schema))
    assert named_target not in prompt.split()
    assert f"name={named_target}" not in prompt


def test_zoo_game_runs_in_shared_environment(built: Path) -> None:
    """Ask every catalog question in order; surviving counts must match an independent recount."""
    profiles, schema = load_audit(built / "data/processed/uci_zoo/profile_audit.json")
    game = load_manifest(built / "data/manifests/uci_zoo/games.jsonl")[0]
    catalog = question_catalog(schema)
    # One move per catalog question plus the final guess, so the limit must exceed 21.
    spec = to_game_spec(game, profiles, schema, variant="anonymous", max_moves=len(catalog) + 1)
    env, parser = TableGameEnvironment(), QuestionIDParser(catalog)
    observation = env.reset(spec)
    surviving = dict(spec.candidates)
    target = spec.candidates[spec.target_id]
    assert math.log2(len(surviving)) == 4.0
    for index, p in enumerate(catalog):
        parsed = parser.parse_batch([f"Q{index}"], [observation])[0]
        result = env.step(parsed)
        observation = result.observation
        answer = target[p.attribute] == p.value
        surviving = {k: v for k, v in surviving.items() if (v[p.attribute] == p.value) == answer}
        assert result.transition.surviving_after == len(surviving)
    assert spec.target_id in surviving
    guess = f"G{list(spec.candidates).index(spec.target_id)}"
    final = env.step(parser.parse_batch([guess], [observation])[0])
    assert final.transition.success and final.transition.end_reason == "correct_guess"
