"""E12's four runs, analysed together (2026-12-16), cited in docs/decision-2026-12-16-reward-pricing.md.

E12 trained arm B for 60 updates at each of c in {0.01, 0.05} x learning rate in {2e-5, 1e-4},
one setting per run, from the same start, on the same training and dev games. Its card reads
each run on its own (Eq. E12.3) and then names the next step from which settings learn. This
script compares the runs with each other. None of it was pre-registered: it describes the four
runs and decides nothing.

Every run plays the same 200 dev games, and at update 0 every run plays them move for move the
same way (checked below). So any two runs can be compared game by game, as a paired difference
in M. This script prints:
1. the 2x2 of the two levers, at updates 20, 40 and 60, for greedy and sampled play: the effect
   of c at each learning rate, the effect of the learning rate at each c, the main effects (the
   average of the two), and the interaction; then each effect averaged over the three points;
2. at update 60, the effect of c split into the games both settings won and the others;
3. greedy play's endgame, at update 0 and at update 60 in each run: losses, guesses made with
   2 or more candidates left before the last move, loops that end in such a guess on the last
   move (move 20), games that end with no guess, long wins (15 moves or more) that end
   resolved, and the moves of the other wins;
4. the change in wasted questions with 2 left from update 0 to update 60, greedy and sampled,
   and the share of questions asked with 2 left that rule nothing out.

Intervals are 95% paired bootstrap intervals over games (`paired_bootstrap`, 2000 resamples,
seed 0, as in the notebook). Each setting has one training seed, so an interval covers the
choice of dev games only, not the training seed.

Sources, checked by sha256 here: the four runs' zips in egrpo-shared/E12/. On 2026-12-16 the
script read copies on the user's machine; its output is saved next to it, in
`joint_check_output.txt`.

Run from the repository root, with the four zips in the order of `RUNS`:
    uv run python results/explore/iteration-3-memory-and-curve/E12-joint-analysis/joint_check.py <zip> <zip> <zip> <zip>
"""

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd

from statistical_analysis.bootstrap import paired_bootstrap

RUNS = {  # setting: sha256 of its run's zip, in the order of the arguments
    "c0.01_lr2e-5": "5e32cede8454edb7257825c6c6024c5e31c287da10d17101cd25f004225afeb5",
    "c0.01_lr1e-4": "65ae86583a708bb66c13dd742dd87b23764183c484ae274f9c5d2bc9906f47ef",
    "c0.05_lr2e-5": "5629601739edb1c4d8c151c46feecbf9bcc5567bdd106fd37cbd2f7958909181",
    "c0.05_lr1e-4": "d58d017e94013e7af4b1dab7aedfb474b054df9845aa6177ed39de24173a7fa5",
}
POINTS = (20, 40, 60)
RESAMPLES, SEED = 2000, 0  # the notebook's bootstrap_resamples and seeds.bootstrap
LONG_WIN = 15  # moves, as in the runs' post-run checks
LAST_MOVE = 20  # data.max_moves


def interval(difference: pd.Series) -> str:
    """Mean paired difference over the given games, with its 95% interval (games are clusters)."""
    result = paired_bootstrap(
        difference.to_numpy(float), difference.index.to_numpy(), n_resamples=RESAMPLES, seed=SEED
    )
    return f"{result['mean']:+.3f} ({result['low']:+.3f} to {result['high']:+.3f})"


def read_games(path: Path, sha256: str, name: str) -> pd.DataFrame:
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha256, f"Not the expected zip: {path}"
    with zipfile.ZipFile(path) as archive:
        lines = archive.read(name).decode("utf-8").splitlines()
    return pd.DataFrame([json.loads(line) for line in lines if line])


def at(games: pd.DataFrame, step: int) -> pd.DataFrame:
    return games[games["step"] == step].set_index("game_id")


def endgame(games: pd.DataFrame) -> str:
    """Greedy play's endgame at one point (item 3 of the docstring)."""
    moves = games["moves"].map(len)
    guessed = games["moves"].map(lambda ms: ms[-1]["action"].startswith("G"))
    unresolved = games["guess_survivors"].fillna(0) >= 2
    won = games["success"].astype(bool)
    long_resolved = (moves >= LONG_WIN) & (games["guess_survivors"].fillna(0) == 1)
    return (
        f"losses {int((~won).sum())}; guesses with 2+ left before move {LAST_MOVE} "
        f"{int((unresolved & (moves < LAST_MOVE)).sum())}; loops ending in such a guess on move "
        f"{LAST_MOVE} {int((unresolved & (moves == LAST_MOVE)).sum())}; no guess "
        f"{int((~guessed).sum())}; long wins that end resolved {int(long_resolved.sum())}; "
        f"other wins {games['M'][won & (moves < LONG_WIN)].mean():.2f} moves"
    )


def contrasts(m: dict[str, pd.Series]) -> dict[str, pd.Series]:
    """The 2x2's paired differences in M at one point, per game (item 1 of the docstring)."""
    c_low_lr = m["c0.05_lr2e-5"] - m["c0.01_lr2e-5"]
    c_high_lr = m["c0.05_lr1e-4"] - m["c0.01_lr1e-4"]
    lr_low_c = m["c0.01_lr1e-4"] - m["c0.01_lr2e-5"]
    lr_high_c = m["c0.05_lr1e-4"] - m["c0.05_lr2e-5"]
    return {
        "c at 2e-5": c_low_lr,
        "c at 1e-4": c_high_lr,
        "learning rate at c = 0.01": lr_low_c,
        "learning rate at c = 0.05": lr_high_c,
        "c, main effect": (c_low_lr + c_high_lr) / 2,
        "learning rate, main effect": (lr_low_c + lr_high_c) / 2,
        "interaction (c at 1e-4 minus c at 2e-5)": c_high_lr - c_low_lr,
    }


def wasted_share(games: pd.DataFrame) -> float:
    return games["zero_eig_at_two_left"].sum() / games["questions_at_two_left"].sum()


assert len(sys.argv) == 1 + len(RUNS), "Give the four runs' zips, in the order of RUNS."
paths = dict(zip(RUNS, map(Path, sys.argv[1:]), strict=True))
low_c, high_c = ("c0.01_lr2e-5", "c0.01_lr1e-4"), ("c0.05_lr2e-5", "c0.05_lr1e-4")

for label, name in (("Greedy", "eval_games.jsonl"), ("Sampled", "sampled_games.jsonl")):
    tables: dict[str, pd.DataFrame] = {s: read_games(paths[s], RUNS[s], name) for s in RUNS}
    start: dict[str, pd.DataFrame] = {s: at(t, 0) for s, t in tables.items()}
    reference = start["c0.01_lr2e-5"]
    for setting, first in start.items():
        assert list(first.index) == list(reference.index), "Every run plays the same dev games."
        assert (
            first["moves"].map(lambda ms: [m["action"] for m in ms]).tolist()
            == reference["moves"].map(lambda ms: [m["action"] for m in ms]).tolist()
        ), f"{setting}: update 0 differs."
    print(f"\n{label} dev play: update 0 is the same in all four runs, move for move.")

    m = {s: {p: at(t, p)["M"] for p in (0, *POINTS)} for s, t in tables.items()}
    by_point = {p: contrasts({s: m[s][p] for s in RUNS}) for p in POINTS}
    for effect in by_point[POINTS[0]]:
        each = "; ".join(f"update {p} {interval(by_point[p][effect])}" for p in POINTS)
        mean = sum(by_point[p][effect] for p in POINTS) / len(POINTS)
        print(f"  {effect}: {each}; mean over the three points {interval(mean)}")

    won = {s: at(t, 60)["success"].astype(bool) for s, t in tables.items()}
    for low, high in zip(low_c, high_c, strict=True):
        both = won[low] & won[high]
        difference = m[high][60] - m[low][60]
        print(f"  Update 60, {high} minus {low}: on the {int(both.sum())} games both won "
              f"{interval(difference[both])}; from the others {difference[~both].sum() / len(difference):+.3f}")  # fmt: skip

    if label == "Greedy":
        print(f"  Endgame at update 0 (every run): {endgame(start['c0.01_lr2e-5'])}")
        for setting, table in tables.items():
            print(f"  Endgame at update 60, {setting}: {endgame(at(table, 60))}")
    for setting, table in tables.items():
        before, after = at(table, 0), at(table, 60)
        change = after["zero_eig_at_two_left"] - before["zero_eig_at_two_left"]
        print(f"  Wasted questions with 2 left, update 0 to 60, {setting}: {interval(change)}; "
              f"share of questions with 2 left that rule nothing out {wasted_share(before):.0%} "
              f"to {wasted_share(after):.0%}")  # fmt: skip
