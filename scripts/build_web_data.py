"""Build the web game's data files: the dev game pool and the greedy algorithm's replay.

Run from the repository root:
    uv run --locked --extra cpu python scripts/build_web_data.py

The manifests are rebuilt with build_data in a temporary copy of the dataset inputs. build_data
also rewrites data/processed/, and running it in place would change committed files, so the
repository's data folder is never written. The manifests' hash must equal the one recorded in
configs/experiments/shared.json, so the site plays exactly the games the experiments used.
"""

import json
import shutil
import tempfile
from pathlib import Path

from game_environment.manifests import DataProtocol, build_data
from integration.artifacts import write_json
from web_game.make_replays import greedy_replay_record
from web_game.pool import build_pool_file, load_pool
from web_game.replay_files import load_replay, replay_summary

ROOT = Path(__file__).resolve().parents[1]
POOL_PATH = ROOT / "webapp" / "data" / "dev_c16_pool.json"
GREEDY_PATH = ROOT / "results" / "web-replays" / "greedy-dev-c16.json"


def build_manifests(work: Path) -> tuple[Path, Path, str]:
    """Rebuild the manifests in a scratch folder and check their recorded hash.

    Args:
        work: An empty scratch folder.

    Returns:
        The paths of games.jsonl and profile_audit.json in work, and the manifests' sha256.

    Raises:
        AssertionError: If the hash differs from configs/experiments/shared.json.
    """
    protocol = DataProtocol()
    shutil.copytree(ROOT / "configs" / "datasets", work / "configs" / "datasets")
    shutil.copytree(ROOT / "data" / "raw", work / "data" / "raw")
    summary = build_data(protocol, work)
    shared = json.loads(
        (ROOT / "configs" / "experiments" / "shared.json").read_text(encoding="utf-8")
    )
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
    pool = load_pool(POOL_PATH)
    write_json(GREEDY_PATH, greedy_replay_record(pool, seed=0))
    summary = replay_summary(load_replay(GREEDY_PATH, pool), pool, list(pool.games))
    print(f"Wrote {GREEDY_PATH.relative_to(ROOT)}: {summary}")
    # The greedy algorithm's recorded dev result: every game won, mean M 5.03.
    assert summary["wins"] == summary["games"] == 200, summary
    assert abs(summary["mean_M"] - 5.03) < 0.005, summary


if __name__ == "__main__":
    main()
