"""E12 second-run post-run checks (2026-12-16), cited in this folder's decision.md.

The second setting (c0.01_lr1e-4) did not learn by the reading rule (Eq. E12.3). These checks
are the first run's checks (`E12-20261216T065529Z-16b1896-pilot/post_run_check.py`), run on this
run's zip, plus one more: how the lost games ended. None of them was pre-registered. They
describe the run and decide nothing.

For greedy and sampled dev play, at updates 20, 40 and 60 against update 0 (the same 200 games,
paired), this script prints:
1. the losses, the games whose outcome flipped (lost then won, won then lost), and an exact
   two-sided sign test on the flips;
2. how the losses ended: a wrong guess, or the move limit (20 moves with no guess), as the game
   records' `end_reason` gives it (added for this run);
3. the change in dev M, split into the games whose outcome flipped and the games whose outcome
   did not, and the change in moves on the games won at both points;
4. wasted questions: new questions with 2 candidates left that rule nothing out (the record's
   measure), and new questions anywhere in the game that rule nothing out;
5. guesses made before the candidates were resolved (2 or more left), and how many of them won;
6. how many games were played move for move as at update 0.

It also prints the time per update, the peak GPU memory, and the largest KL of a single update.

Intervals are 95% paired bootstrap intervals over games (`paired_bootstrap`, 2000 resamples,
seed 0, as in the notebook).

Source: the run's zip, egrpo-shared/E12/20261216T090854Z-16b1896-pilot.zip, checked by sha256
here. On 2026-12-16 the script read a copy on the user's machine.

Run from the repository root, with the zip's path as the argument:
    uv run python results/explore/iteration-3-memory-and-curve/E12-20261216T090854Z-16b1896-pilot/post_run_check.py <zip>
"""

import hashlib
import json
import math
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from statistical_analysis.bootstrap import paired_bootstrap

ZIP_SHA256 = "65ae86583a708bb66c13dd742dd87b23764183c484ae274f9c5d2bc9906f47ef"
RESAMPLES, SEED = 2000, 0  # the notebook's bootstrap_resamples and seeds.bootstrap


def read_jsonl(archive: zipfile.ZipFile, name: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in archive.read(name).decode("utf-8").splitlines() if line]


def interval(difference: pd.Series) -> str:
    """Mean paired difference over the given games, with its 95% interval (games are clusters)."""
    result = paired_bootstrap(
        difference.to_numpy(float), difference.index.to_numpy(), n_resamples=RESAMPLES, seed=SEED
    )
    return f"{result['mean']:+.3f} ({result['low']:+.3f} to {result['high']:+.3f})"


def sign_test(first: int, second: int) -> float:
    """Exact two-sided binomial test of `first` against `second` flips, at probability 1/2."""
    n, k = first + second, min(first, second)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def unresolved_guesses(games: pd.DataFrame) -> str:
    """Guesses made with 2 or more candidates left: a coin flip or worse."""
    early = games["guess_survivors"].fillna(0) >= 2
    return f"{int(early.sum())} guesses with 2 or more left ({int((early & games['success']).sum())} won)"


def loss_endings(games: pd.DataFrame) -> str:
    """How the lost games ended, by the game record's end_reason (wrong_guess or move_limit)."""
    counts = games.loc[~games["success"].astype(bool), "end_reason"].value_counts()
    return ", ".join(f"{reason} {count}" for reason, count in counts.items()) or "none"


def zero_eig_questions(moves: list[dict[str, Any]]) -> int:
    """New questions (status valid) that rule nothing out, anywhere in the game."""
    return sum(
        m["action"].startswith("Q") and m["status"] == "valid" and m["eig"] <= 1e-9 for m in moves
    )


zip_path = Path(sys.argv[1])
assert hashlib.sha256(zip_path.read_bytes()).hexdigest() == ZIP_SHA256, "Not this run's zip."
archive = zipfile.ZipFile(zip_path)

for label, name in (("Greedy", "eval_games.jsonl"), ("Sampled", "sampled_games.jsonl")):
    table = pd.DataFrame(read_jsonl(archive, name))
    table["zero_eig_questions"] = table["moves"].map(zero_eig_questions)
    table["actions"] = table["moves"].map(lambda moves: [m["action"] for m in moves])
    start = table[table["step"] == 0].set_index("game_id")
    print(f"\n{label} dev play ({len(start)} games). At update 0: {int((~start['success']).sum())} losses, "
          f"{start['M'][start['success']].mean():.3f} moves per win, "
          f"{start['zero_eig_at_two_left'].mean():.3f} wasted questions with 2 left and "
          f"{start['zero_eig_questions'].mean():.3f} anywhere, per game; {unresolved_guesses(start)}; "
          f"losses by ending: {loss_endings(start)}.")  # fmt: skip
    for step in (20, 40, 60):
        later = table[table["step"] == step].set_index("game_id")
        assert list(later.index) == list(start.index), "Every point plays the same games, in order."
        won_before, won_after = start["success"].astype(bool), later["success"].astype(bool)
        gained = int((~won_before & won_after).sum())
        dropped = int((won_before & ~won_after).sum())
        flipped = won_before != won_after
        both = won_before & won_after
        change = later["M"] - start["M"]
        same_play = sum(a == b for a, b in zip(start["actions"], later["actions"], strict=True))
        print(f"  Update {step}:")
        print(f"    losses {int((~won_after).sum())}; lost then won {gained}, won then lost {dropped} "
              f"(sign test p = {sign_test(gained, dropped):.3f}); losses by ending: {loss_endings(later)}")  # fmt: skip
        print(f"    change in M {interval(change)}: from flipped games {change[flipped].sum() / len(change):+.3f}, "
              f"from the others {change[~flipped].sum() / len(change):+.3f}; "
              f"on the {int(both.sum())} games won both times {interval(change[both])}")  # fmt: skip
        print(f"    wasted questions with 2 left {interval(later['zero_eig_at_two_left'] - start['zero_eig_at_two_left'])}; "
              f"anywhere {interval(later['zero_eig_questions'] - start['zero_eig_questions'])}")  # fmt: skip
        print(f"    {unresolved_guesses(later)}")
        print(f"    games played move for move as at update 0: {same_play} of {len(start)}")

metrics = [line["metrics"] for line in read_jsonl(archive, "trainer/metrics-0.jsonl")]
seconds = [m["perf/update_seconds"] for m in metrics if "perf/update_seconds" in m]
allocated = [
    m["resources/peak_allocated_gib"] for m in metrics if "resources/peak_allocated_gib" in m
]
reserved = [m["resources/peak_reserved_gib"] for m in metrics if "resources/peak_reserved_gib" in m]
kl = [m["kl"] for m in metrics if "learning_rate" in m]
print(f"\nTraining: {len(seconds)} updates, {np.mean(seconds):.1f} s each on average ({min(seconds):.1f} to "
      f"{max(seconds):.1f}); peak GPU memory {max(allocated):.2f} GiB allocated, {max(reserved):.2f} GiB reserved; "
      f"largest KL of a single update {max(kl):.4f}, at update {int(np.argmax(kl)) + 1}.")  # fmt: skip
