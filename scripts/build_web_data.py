"""Build the web game's data files: the dev game pool (and, from Task 3, the greedy replay).

Run from the repository root:
    uv run --locked --extra cpu python scripts/build_web_data.py

The manifests are rebuilt with build_data in a temporary copy of the dataset inputs. build_data
also rewrites data/processed/, and running it in place would change committed files, so the
repository's data folder is never written. The manifests' hash must equal the one recorded in
configs/explore/shared.json, so the site plays exactly the games the experiments used.
"""

import json
import shutil
import tempfile
from pathlib import Path

from game_environment.manifests import DataProtocol, build_data
from web_game.pool import build_pool_file

ROOT = Path(__file__).resolve().parents[1]
POOL_PATH = ROOT / "webapp" / "data" / "dev_c16_pool.json"


def build_manifests(work: Path) -> tuple[Path, Path, str]:
    """Rebuild the manifests in a scratch folder and check their recorded hash.

    Args:
        work: An empty scratch folder.

    Returns:
        The paths of games.jsonl and profile_audit.json in work, and the manifests' sha256.

    Raises:
        AssertionError: If the hash differs from configs/explore/shared.json.
    """
    protocol = DataProtocol()
    shutil.copytree(ROOT / "configs" / "datasets", work / "configs" / "datasets")
    shutil.copytree(ROOT / "data" / "raw", work / "data" / "raw")
    summary = build_data(protocol, work)
    shared = json.loads((ROOT / "configs" / "explore" / "shared.json").read_text(encoding="utf-8"))
    expected = shared["data"]["manifests_sha256"]
    assert summary["manifests_sha256"] == expected, (
        f"Manifests hash {summary['manifests_sha256']} differs from shared.json's {expected}."
    )
    return (
        work / "data" / "manifests" / "uci_zoo" / "games.jsonl",
        work / "data" / "processed" / "uci_zoo" / "profile_audit.json",
        expected,
    )


def main() -> None:
    with tempfile.TemporaryDirectory() as scratch:
        manifest, audit, sha = build_manifests(Path(scratch))
        build_pool_file(manifest, audit, POOL_PATH, manifests_sha256=sha)
    print(f"Wrote {POOL_PATH.relative_to(ROOT)} (manifests {sha[:12]})")


if __name__ == "__main__":
    main()
