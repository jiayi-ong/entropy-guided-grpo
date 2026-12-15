"""Convert a model's replay run (the zip notebook 08 saves) into a web replay file.

Run from the repository root, for the SFT model:
    uv run --locked --extra cpu python scripts/convert_model_replay.py \\
        --zip <downloaded zip> --opponent-id sft-3440aa4 \\
        --out results/web-replays/sft-3440aa4-dev-c16.json

The script re-plays every game through the environment, then compares the first 128 games
with E3's recorded numbers for the SFT model (web_game.make_replays.E3_SFT). The replay is
written to --out only if they agree; otherwise it prints the differences and exits with 1.
A different model has no recorded E3 numbers, so this check is for the SFT adapter only.

`--accept-e3-differences "<reason>"` writes the replay even when the check fails. The
check's result, each differing number and the reason go into the replay's provenance
(`e3_check`), so the file itself says it does not reproduce E3 and why that was accepted.
"""

import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path

from integration.artifacts import write_json
from web_game.make_replays import e3_differences, model_replay_record
from web_game.pool import load_pool
from web_game.replay_files import load_replay, replay_summary

ROOT = Path(__file__).resolve().parents[1]
POOL_PATH = ROOT / "webapp" / "data" / "dev_c16_pool.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--opponent-id", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--accept-e3-differences",
        metavar="REASON",
        help="Write the replay even if the E3 check fails; the reason is kept in its provenance.",
    )
    args = parser.parse_args()
    pool = load_pool(POOL_PATH)
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        with zipfile.ZipFile(args.zip) as archive:
            archive.extractall(folder / "run")
        provenance = json.loads((folder / "run" / "provenance.json").read_text(encoding="utf-8"))
        record = model_replay_record(
            folder / "run" / "eval_turns.jsonl", args.opponent_id, provenance, pool
        )
        draft = folder / "replay.json"
        write_json(draft, record)
        replay = load_replay(draft, pool)
        print("First 128 games:", replay_summary(replay, pool, list(pool.games)[:128]))
        print("All 200 games:  ", replay_summary(replay, pool, list(pool.games)))
        differences = e3_differences(replay, pool)
        if differences:
            print("E3 check failed (observed, E3's):", differences)
            if args.accept_e3_differences is None:
                print(f"Nothing was written to {args.out}.")
                return 1
            print("The differences are accepted:", args.accept_e3_differences)
        record["provenance"]["e3_check"] = {
            "passed": not differences,
            "differences": {
                key: {"observed": observed, "e3": e3} for key, (observed, e3) in differences.items()
            },
            "accepted_because": args.accept_e3_differences if differences else None,
        }
    write_json(args.out, record)
    load_replay(args.out, pool)  # The written file must load as the server will load it.
    print(
        f"E3 check {'failed, differences accepted' if differences else 'passed'}. Wrote {args.out}."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
