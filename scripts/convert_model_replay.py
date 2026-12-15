"""Convert a model's replay run (the zip notebook 08 saves) into a web replay file.

Run from the repository root, for the SFT model:
    uv run --locked --extra cpu python scripts/convert_model_replay.py \\
        --zip <downloaded zip> --opponent-id sft-3440aa4 \\
        --out results/web-replays/sft-3440aa4-dev-c16.json

The script re-plays every game through the environment, then compares the first 128 games
with E3's recorded numbers for the SFT model (web_game.make_replays.E3_SFT). The replay is
written to --out only if they agree; otherwise it prints the differences and exits with 1.
A different model has no recorded E3 numbers, so this check is for the SFT adapter only.
"""

import argparse
import json
import shutil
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
            print(f"Nothing was written to {args.out}.")
            return 1
        args.out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(draft, args.out)
    print(f"E3 check passed. Wrote {args.out}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
