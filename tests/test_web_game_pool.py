"""The web game's pool of dev games (src/web_game/pool.py)."""

import json
from pathlib import Path

import pytest

from web_game.pool import build_pool_file, load_pool

POOL_PATH = Path("webapp/data/dev_c16_pool.json")
AUDIT_PATH = Path("data/processed/uci_zoo/profile_audit.json")


def test_pool_has_the_200_dev_games_with_16_named_animals() -> None:
    pool = load_pool(POOL_PATH)
    assert len(pool.games) == 200
    assert all(len(game.candidates) == 16 for game in pool.games.values())
    assert all(game.max_moves == 20 for game in pool.games.values())
    assert len(pool.animals) == 43 and "girl" not in pool.animals
    assert len(pool.catalog) == 21
    assert pool.manifests_sha256 == (
        "332ad25d4805aa8c211cdb5390f0edf1ef2d0d1aade692b37cea46cd3da46a3b"
    )


def test_crab_game_matches_the_manifest() -> None:
    game = load_pool(POOL_PATH).games["dev-c16-00003"]
    assert game.target_id == "crab"
    assert list(game.candidates)[:4] == ["scorpion", "toad", "swan", "crab"]
    assert game.candidates["crab"]["legs"] == 4
    assert game.candidates["crab"]["breathes"] is False


def test_build_pool_file_refuses_a_split_with_no_matching_games(tmp_path: Path) -> None:
    rows = json.loads(POOL_PATH.read_text(encoding="utf-8"))["games"][:2]
    manifest = tmp_path / "games.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="no dev games with 99 candidates"):
        build_pool_file(
            manifest, AUDIT_PATH, tmp_path / "pool.json", manifests_sha256="x", candidate_count=99
        )


def test_build_pool_file_keeps_only_the_profiles_its_games_use(tmp_path: Path) -> None:
    rows = json.loads(POOL_PATH.read_text(encoding="utf-8"))["games"][:1]
    manifest = tmp_path / "games.jsonl"
    manifest.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    out = tmp_path / "pool.json"
    build_pool_file(manifest, AUDIT_PATH, out, manifests_sha256="x")
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["format"] == "web-pool-v1"
    assert sorted(saved["profiles"]) == sorted(rows[0]["roster_profile_ids"])
    assert len(load_pool(out).animals) == 16
