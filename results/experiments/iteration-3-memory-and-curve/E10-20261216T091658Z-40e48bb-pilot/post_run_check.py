"""E10 sixth-run post-run checks (2026-12-16), cited in this folder's decision.md.

The sixth run's Colab copy of the repository reported git_dirty: true (it reused the fifth run's
runtime and clone). These checks show that its numbers come from the committed code, using only
files committed next to this script:
1. every output of sections 1-6, and the move budget, is byte-identical to the fifth run's, which
   ran from a clean checkout (`E10-20261216T083601Z-add056b-pilot`);
2. the state-value sums are the fifth run's, plus the new `group` column;
3. every value row outside the pooled group is the fifth run's;
4. the groups and the pooled group's values, recomputed from the sums with the committed
   `pool_rare_states` and `pooled_state_values`, match the saved ones.

Run from the repository root:
    uv run python results/explore/iteration-3-memory-and-curve/E10-20261216T091658Z-40e48bb-pilot/post_run_check.py
"""

from pathlib import Path

import pandas as pd

from rl_pipeline.advantages import pool_rare_states, pooled_state_values

HERE = Path(__file__).resolve().parent
FIFTH = HERE.parent / "E10-20261216T083601Z-add056b-pilot"
MIN_MOVES = 30  # config: state_value_min_moves
# exchange_bonuses.csv stays in the Drive zips, so it is not compared here (it matched there).
SAME_FILES = [
    "anchor_census.csv",
    "exchange_bases.csv",
    "exchange_base_crossfit.csv",
    "exchange_bonus_crossfit.csv",
    "headroom.csv",
    "separation.jsonl",
    "screen.jsonl",
    "per_move_screen.jsonl",
    "gradient_signal.json",
    "games.jsonl",
    "move_budget.csv",
]


def read_text(path: Path) -> str:
    # Compare text, so a Windows checkout's line endings do not count as a difference.
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


# Check 1: sections 1-6 and the move budget.
for name in SAME_FILES:
    assert read_text(HERE / name) == read_text(FIFTH / name), name
print(f"1. {len(SAME_FILES)} output files are identical to the fifth run's.")

# Check 2: the sums.
sums5 = pd.read_csv(FIFTH / "state_value_sums.csv")
sums6 = pd.read_csv(HERE / "state_value_sums.csv")
assert sums5.equals(sums6.drop(columns="group"))
print("2. The state-value sums are the fifth run's, plus the group column.")

# Check 3: the value rows outside the pooled group.
values5 = pd.read_csv(FIFTH / "state_values.csv")
values6 = pd.read_csv(HERE / "state_values.csv")
pooled = sorted(
    set(sums6.loc[sums6["k"] != sums6["group"], "group"])
    | set(sums6.loc[sums6["k"] != sums6["group"], "k"])
)
kept5 = values5[~values5["k"].isin(pooled)].reset_index(drop=True)
kept6 = values6[~values6["k"].isin(pooled)].drop(columns="states").reset_index(drop=True)
assert kept5.equals(kept6)
print(f"3. Every value row outside the pooled states {pooled} is the fifth run's.")

# Check 4: the groups and the pooled values, recomputed.
for arm in ("B", "I"):
    part = sums6[sums6["arm"] == arm]
    games = [
        (game, {int(row.k): (float(row.sum), int(row.moves)) for row in rows.itertuples()})
        for (_, game), rows in part.groupby(["draw", "game_id"], sort=False)
    ]
    groups = pool_rare_states(games, min_moves=MIN_MOVES, leave_one_out=True)
    assert all(groups[int(k)] == int(g) for k, g in zip(part["k"], part["group"], strict=True))
    grouped = []
    for game, sums in games:
        merged: dict[int, tuple[float, int]] = {}
        for k, (total, moves) in sums.items():
            old_total, old_moves = merged.get(groups[k], (0.0, 0))
            merged[groups[k]] = (old_total + total, old_moves + moves)
        grouped.append((game, merged))
    values = pooled_state_values(grouped, leave_out=None)
    saved = values6[values6["arm"] == arm].set_index("k")
    for label in sorted(set(groups.values())):
        assert abs(values[label][0] - saved.loc[label, "V"]) < 1e-12, (arm, label)
        assert values[label][1] == saved.loc[label, "moves"], (arm, label)
print("4. The groups and every value, recomputed with the committed code, match the saved ones.")
