"""E13, queue 17ab8db-818f76f0-pilot: post-run checks (2026-12-17), cited in this folder's decision.md.

The queue stopped at its partway check, after stage 1: arm B and arm I with per-game credit
(cells B_game and I_game) at training seeds 0, 1 and 2, all at c = 0.05 and learning rate 2e-5
for 60 updates. No M4 run was trained. This script prints:
1. the partway check, recomputed from each run's endpoints at update 60 (greedy dev M, and E,
   the early question EIG), with a 95% interval for each seed spread (chi-square, 4 degrees of
   freedom) and the seeds each test would need at the two ends of that interval;
2. B_game at seed 0 against E12's third run, which it repeats on E13's code: for each update,
   how many of the 32 training games were played token for token the same (the first update is
   the gate `reproduces_e12`); then, at update 0 and after updates 20, 40 and 60, greedy dev M
   and E in each run, their paired difference, and the dev games played move for move the same;
3. the six runs read as replicates of per-game credit: per run, the change in greedy dev M from
   update 0 at each point; per cell, and for the mean of the two arms at each seed, the mean
   change with a 95% t interval over the 3 seeds; arm B at c = 0.05 and 2e-5 with E12's third
   run as a fourth run (it shares B_game s0's start, first update and game order, check 2); and
   arm I minus arm B at each seed, in M and E;
4. per run, the change in M at update 60 split into the games whose outcome flipped (mostly
   losses that became wins) and the other games (mostly the length of won games), with the seed
   spread of each part, pooled over the two cells; and the seed spread of M averaged over
   updates 40 and 60, an endpoint that would smooth out a swing at one point;
5. per run and point, the opening questions of greedy dev play, and at update 60, M and E by
   opening question in the runs that changed it;
6. per run, the time per update and the peak GPU memory.

Only the point estimates of check 1 were pre-registered (the card's partway check). They must
equal the store's check.json, and the script stops if they do not. Everything else describes
the runs and decides nothing.

Intervals over dev games are 95% paired bootstrap intervals (`paired_bootstrap`, 2000
resamples, seed 0, as in the notebook). Intervals over seeds are 95% t intervals with n - 1
degrees of freedom (t = 4.30 for 3 seeds).

Sources, checked by sha256 here: the queue's store, egrpo-shared/E13/17ab8db-818f76f0-pilot/
(progress.json, check.json, and the six run zips, each against the sha256 that progress.json
records), and E12's third run, egrpo-shared/E12/20261216T194257Z-16b1896-pilot.zip. On
2026-12-17 the script read copies on the user's machine; its output is saved next to it, in
`post_run_check_output.txt`.

Run from the repository root:
    uv run python results/explore/iteration-3-memory-and-curve/E13-17ab8db-818f76f0-pilot/post_run_check.py <store folder> <E12 third-run zip>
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
from scipy import stats

from contracts import Transition
from rl_pipeline.evaluation import early_question_eig
from statistical_analysis.bootstrap import paired_bootstrap
from statistical_analysis.power import pooled_sd, seeds_needed

QUEUE_ID = "17ab8db-818f76f0-pilot"
E12_THIRD_SHA256 = "5629601739edb1c4d8c151c46feecbf9bcc5567bdd106fd37cbd2f7958909181"
CELLS, SEEDS, POINTS, UPDATES = ("B_game", "I_game"), (0, 1, 2), (0, 20, 40, 60), 60
RESAMPLES, SEED = 2000, 0  # the notebook's bootstrap_resamples and seeds.bootstrap
LEVEL, POWER = 0.95, 0.8  # the card's level and power
SMALLEST = {"learning": 0.5, "separation": 0.05}  # the card's smallest effects: moves, bits
LONG_WIN = 15  # moves; as in E12's checks, a win this long has looped in the endgame


def read_jsonl(archive: zipfile.ZipFile, name: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in archive.read(name).decode("utf-8").splitlines() if line]


def open_zip(path: Path, sha256: str) -> zipfile.ZipFile:
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha256, f"Not the expected zip: {path}"
    return zipfile.ZipFile(path)


def over_games(difference: pd.Series, digits: int = 3) -> str:
    """Mean paired difference over dev games, with its 95% interval (games are the clusters)."""
    difference = difference.dropna()  # E is missing for games without an early question
    result = paired_bootstrap(
        difference.to_numpy(float), difference.index.to_numpy(), n_resamples=RESAMPLES, seed=SEED
    )
    return f"{result['mean']:+.{digits}f} ({result['low']:+.{digits}f} to {result['high']:+.{digits}f})"


def over_seeds(values: list[float], digits: int = 3) -> str:
    """Mean over seeds, with its 95% t interval (n - 1 degrees of freedom)."""
    array = np.asarray(values, float)
    half = stats.t.ppf((1 + LEVEL) / 2, len(array) - 1) * array.std(ddof=1) / math.sqrt(len(array))
    mean = array.mean()
    return f"{mean:+.{digits}f} ({mean - half:+.{digits}f} to {mean + half:+.{digits}f})"


def sd_interval(sd: float, freedom: int) -> tuple[float, float]:
    """95% chi-square interval for a standard deviation with `freedom` degrees of freedom."""
    return (
        sd * math.sqrt(freedom / stats.chi2.ppf((1 + LEVEL) / 2, freedom)),
        sd * math.sqrt(freedom / stats.chi2.ppf((1 - LEVEL) / 2, freedom)),
    )


def early_eig(archive: zipfile.ZipFile) -> pd.DataFrame:
    """E per dev game and point, from the greedy turn log (E12's games table has no E column)."""
    games: dict[tuple[int, str], list[tuple[int, Transition]]] = {}
    for row in read_jsonl(archive, "eval_turns.jsonl"):
        if "transition" not in row:  # the log's rollout-wave events
            continue
        step = int(row["group_id"].split("-")[1])  # group ids are step-<update>-<game id>
        move = (row["turn_index"], Transition(**row["transition"]))
        games.setdefault((step, row["game_id"]), []).append(move)
    rows = []
    for (step, game_id), moves in games.items():
        moves.sort(key=lambda move: move[0])
        assert [index for index, _ in moves] == list(range(1, len(moves) + 1)), "One row per move."
        transitions = [transition for _, transition in moves]
        rows.append({"step": step, "game_id": game_id, "E": early_question_eig(transitions)})
    return pd.DataFrame(rows)


def training_games(archive: zipfile.ZipFile, update: int) -> dict[str, tuple[str, tuple[int, ...]]]:
    """One update's training games: the game id and the completion tokens, by rollout id."""
    prefix = f"trainer/batches/step-{update - 1:08d}/rank-0/"
    found = {}
    for name in archive.namelist():
        if name.startswith(prefix) and "-sample-" in name and name.endswith(".json"):
            trajectory = json.loads(archive.read(name))["trajectory"]
            found[trajectory["rollout_id"]] = (
                trajectory["game_id"],
                tuple(trajectory["completion_ids"]),
            )
    return found


def actions(moves: list[dict[str, Any]]) -> list[str]:
    return [move["action"] for move in moves]


def at_step(table: pd.DataFrame, step: int) -> pd.DataFrame:
    return table[table["step"] == step].set_index("game_id")


store, e12_path = Path(sys.argv[1]), Path(sys.argv[2])
progress = json.loads((store / "progress.json").read_text(encoding="utf-8"))
assert progress["queue_id"] == QUEUE_ID, "Not this queue's store."
archives = {}
for cell in CELLS:
    for seed in SEEDS:
        entry = progress["runs"][f"{cell}-s{seed}"]
        assert entry["status"] == "done" and entry["gates_passed"], f"{cell}-s{seed} did not pass."
        archives[(cell, seed)] = open_zip(store / "runs" / entry["zip"], entry["sha256"])
e12 = open_zip(e12_path, E12_THIRD_SHA256)
summaries = {key: json.loads(archive.read("summary.json")) for key, archive in archives.items()}
greedy = {key: pd.DataFrame(read_jsonl(archive, "eval_games.jsonl")) for key, archive in archives.items()}  # fmt: skip

# 1. The partway check.
print("1. The partway check, from each run's endpoints at update 60 (greedy dev play)")
endpoints = pd.DataFrame(
    [
        {"cell": cell, "seed": seed, **summaries[(cell, seed)]["endpoints"]}
        for cell, seed in archives
    ]
)
print(endpoints.pivot(index="seed", columns="cell", values=["M", "E"]).round(4).to_string())
sd_m, freedom = pooled_sd([endpoints.loc[endpoints["cell"] == c, "M"].to_numpy() for c in CELLS])
sd_e, _ = pooled_sd([endpoints.loc[endpoints["cell"] == c, "E"].to_numpy() for c in CELLS])
check = json.loads((store / "check.json").read_text(encoding="utf-8"))
assert math.isclose(sd_m, check["sd_M"], rel_tol=1e-12), "sd_M differs from check.json."
assert math.isclose(sd_e, check["sd_E"], rel_tol=1e-12), "sd_E differs from check.json."
three_seeds = stats.t.ppf((1 + LEVEL) / 2, 2) + stats.t.ppf(POWER, 2)
for test, sd, factor, unit in (("learning", sd_m, 1, "moves"), ("separation", sd_e, 2, "bits")):
    # The contrast's SD is sd_M for learning and 2 sd_E for separation (the card).
    low, high = sd_interval(sd, freedom)
    bar = SMALLEST[test] * math.sqrt(3) / three_seeds / factor
    needed = [
        seeds_needed(factor * value, SMALLEST[test], level=LEVEL, power=POWER)
        for value in (sd, low, high)
    ]
    assert needed[0] == check[f"n_{test}"], f"The seeds needed for {test} differ from check.json."
    print(f"  {test}: seed spread {sd:.4f} {unit} (95% interval {low:.4f} to {high:.4f}, "
          f"{freedom} degrees of freedom); 3 seeds settle the test only if it is at most {bar:.4f}; "
          f"seeds needed {needed[0]}, or {needed[1]} to {needed[2]} at the interval's ends")  # fmt: skip

# 2. B_game at seed 0 against E12's third run.
print("\n2. B_game at seed 0 against E12's third run (the same setting and seed, E13's code)")
ours = archives[("B_game", 0)]
same_ids, same_play = True, []
for update in range(1, UPDATES + 1):
    mine, theirs = training_games(ours, update), training_games(e12, update)
    assert mine.keys() == theirs.keys() and len(mine) == 32, "32 training games, by rollout id."
    same_ids &= all(mine[key][0] == theirs[key][0] for key in mine)
    same_play.append(sum(mine[key] == theirs[key] for key in mine))
first_different = next((u for u, n in enumerate(same_play, start=1) if n < 32), None)
print(f"  every update trained on the same training games (game ids): {same_ids}")
print(f"  training games played token for token the same, of 32, by update: {same_play}")
print(f"  the first update with any difference: {first_different}")
theirs_greedy = pd.DataFrame(read_jsonl(e12, "eval_games.jsonl"))
ours_e, theirs_e = early_eig(ours), early_eig(e12)
# The turn log gives back the games table's E in E13's run, which has both.
joined = greedy[("B_game", 0)].merge(ours_e, on=["step", "game_id"], validate="one_to_one")
assert np.allclose(joined["early_question_eig"], joined["E"], atol=1e-9, equal_nan=True)
for step in POINTS:
    mine, theirs = at_step(greedy[("B_game", 0)], step), at_step(theirs_greedy, step)
    assert list(mine.index) == list(theirs.index), "Both runs play the same dev games, in order."
    same = sum(
        a == b
        for a, b in zip(mine["moves"].map(actions), theirs["moves"].map(actions), strict=True)
    )
    mine_e = ours_e[ours_e["step"] == step].set_index("game_id")["E"]
    theirs_e_step = theirs_e[theirs_e["step"] == step].set_index("game_id")["E"]
    print(f"  update {step}: dev M {mine['M'].mean():.3f} (E13) and {theirs['M'].mean():.3f} (E12), "
          f"E13 minus E12 {over_games(mine['M'] - theirs['M'])}; E {mine_e.mean():.4f} and "
          f"{theirs_e_step.mean():.4f}, E13 minus E12 {over_games(mine_e - theirs_e_step, 4)}; "
          f"dev games played move for move the same: {same} of {len(mine)}")  # fmt: skip

# 3. The six runs as replicates of per-game credit.
print("\n3. The six runs as replicates of per-game credit at c = 0.05 and 2e-5")
changes = {key: {row["update"]: row for row in s["changes"]} for key, s in summaries.items()}
for key in archives:
    cells = ", ".join(
        f"{u}: {changes[key][u]['dev_M_change']:+.3f} ({changes[key][u]['dev_M_low']:+.3f} to "
        f"{changes[key][u]['dev_M_high']:+.3f})"
        for u in POINTS[1:]
    )
    print(f"  {key[0]} s{key[1]}: change in dev M from update 0 at {cells}; "
          f"learns {summaries[key]['observed']['learns']}")  # fmt: skip
e12_changes = {row["update"]: row["dev_M_change"] for row in json.loads(e12.read("summary.json"))["changes"]}  # fmt: skip
print("  E12's third run: " + ", ".join(f"{u}: {e12_changes[u]:+.3f}" for u in POINTS[1:]))
print("  Mean change over the 3 seeds, with a 95% t interval:")
for update in POINTS[1:]:
    by_cell = {c: [changes[(c, s)][update]["dev_M_change"] for s in SEEDS] for c in CELLS}
    both = [(b + i) / 2 for b, i in zip(by_cell["B_game"], by_cell["I_game"], strict=True)]
    print(f"    update {update}: B_game {over_seeds(by_cell['B_game'])}; "
          f"I_game {over_seeds(by_cell['I_game'])}; both arms {over_seeds(both)}")  # fmt: skip
four_runs = [changes[("B_game", s)][60]["dev_M_change"] for s in SEEDS] + [e12_changes[60]]
print(f"  Arm B at c = 0.05 and 2e-5, E13's 3 runs and E12's third run, update 60: "
      f"{over_seeds(four_runs)}")  # fmt: skip
early = {c: [changes[(c, s)][60]["early_eig_change"] for s in SEEDS] for c in CELLS}
print(f"  Change in E from update 0 at update 60: B_game {over_seeds(early['B_game'], 4)}; "
      f"I_game {over_seeds(early['I_game'], 4)}")  # fmt: skip
gap = endpoints.pivot(index="seed", columns="cell", values=["M", "E"])
gap_m = (gap["M"]["I_game"] - gap["M"]["B_game"]).tolist()
gap_e = (gap["E"]["I_game"] - gap["E"]["B_game"]).tolist()
print(f"  Arm I minus arm B at update 60, by seed: M {[round(x, 3) for x in gap_m]}, mean "
      f"{over_seeds(gap_m)}; E {[round(x, 4) for x in gap_e]}, mean {over_seeds(gap_e, 4)}")  # fmt: skip

# 4. Where each run's change in M comes from.
print("\n4. Each run's change in dev M at update 60, split by whether the game's outcome flipped")
start = at_step(greedy[("B_game", 0)], 0)
print(f"  update 0 (every run): {int((~start['success']).sum())} losses; "
      f"{int((start['success'] & (start['M'] >= LONG_WIN)).sum())} wins of {LONG_WIN} moves or more")  # fmt: skip
rows = []
for (cell, seed), table in greedy.items():
    first, last = at_step(table, 0), at_step(table, 60)
    assert first.equals(start), "Every run starts from the same greedy play."
    flipped = first["success"] != last["success"]
    won_both = first["success"] & last["success"]
    change = last["M"] - first["M"]
    rows.append({
        "cell": cell, "seed": seed, "losses": int((~last["success"]).sum()),
        "lost_then_won": int((~first["success"] & last["success"]).sum()),
        "won_then_lost": int((first["success"] & ~last["success"]).sum()),
        "change": change.mean(), "from_flipped": change[flipped].sum() / len(change),
        "from_others": change[~flipped].sum() / len(change),
        "won_both_change": change[won_both].mean(),
        "long_wins": int((last["success"] & (last["M"] >= LONG_WIN)).sum()),
        "same_as_start": sum(a == b for a, b in zip(first["moves"].map(actions), last["moves"].map(actions), strict=True)),
    })  # fmt: skip
parts = pd.DataFrame(rows)
print(parts.round(3).to_string(index=False))
for column in ("change", "from_flipped", "from_others", "won_both_change"):
    spread, _ = pooled_sd([parts.loc[parts["cell"] == c, column].to_numpy() for c in CELLS])
    print(f"  seed spread of {column}, pooled over the two cells: {spread:.3f}")
late = {
    key: np.mean([p["dev_M"] for p in summaries[key]["points"] if p["step"] in (40, 60)])
    for key in archives
}
spread, _ = pooled_sd([np.array([late[(c, s)] for s in SEEDS]) for c in CELLS])
print(f"  seed spread of M averaged over updates 40 and 60: {spread:.3f} (of M at update 60: {sd_m:.3f})")  # fmt: skip

# 5. Opening questions.
print("\n5. Opening questions of greedy dev play (the first move of each of the 200 games)")
for key, table in greedy.items():
    openers = [
        f"{step}: " + ", ".join(f"{q} {n}" for q, n in at_step(table, step)["moves"].map(lambda m: m[0]["action"]).value_counts().items())
        for step in POINTS
    ]  # fmt: skip
    print(f"  {key[0]} s{key[1]}: " + "; ".join(openers))
    last = at_step(table, 60)
    opener = last["moves"].map(lambda moves: moves[0]["action"])
    if opener.nunique() > 1:
        for question, games in last.groupby(opener):
            first_eig = games["moves"].map(lambda moves: moves[0]["eig"]).mean()
            print(f"    update 60, games opened with {question}: {len(games)}; its EIG "
                  f"{first_eig:.3f}; M {games['M'].mean():.3f}; E {games['early_question_eig'].mean():.4f}")  # fmt: skip

# 6. Time and memory. The six runs share one Python process, and the peak counters are not reset
# between runs, so a run's "peak reserved" is the session's largest so far.
print("\n6. Time and memory (runs in queue order; peak reserved is the session's largest so far)")
for key in sorted(archives, key=lambda key: (key[1], CELLS.index(key[0]))):
    metrics = [line["metrics"] for line in read_jsonl(archives[key], "trainer/metrics-0.jsonl")]
    seconds = [m["perf/update_seconds"] for m in metrics if "perf/update_seconds" in m]
    allocated = [m["resources/peak_allocated_gib"] for m in metrics if "resources/peak_allocated_gib" in m]  # fmt: skip
    reserved = [m["resources/peak_reserved_gib"] for m in metrics if "resources/peak_reserved_gib" in m]  # fmt: skip
    print(f"  {key[0]} s{key[1]}: {len(seconds)} updates, {np.mean(seconds):.1f} s each on average "
          f"({min(seconds):.1f} to {max(seconds):.1f}); peak GPU memory {max(allocated):.2f} GiB allocated, "
          f"{max(reserved):.2f} GiB reserved; the run took {summaries[key]['minutes']:.0f} minutes")  # fmt: skip
