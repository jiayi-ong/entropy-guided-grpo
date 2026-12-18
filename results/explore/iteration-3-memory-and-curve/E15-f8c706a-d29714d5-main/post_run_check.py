"""E15, queue f8c706a-d29714d5-main: post-run checks (2026-12-18), cited in this folder's decision.md.

E15 is the main run. It trained arms B, I and U with M4 credit (4, 4 and 2 runs, seeds 40 to 43),
60 updates each at c = 0.05 and learning rate 2e-5, from E3's SFT start. Its verdicts on H1 and
H2 were fixed before any data (docs/decision-2026-12-17-main-run.md). This script prints:
1. the pre-registered numbers, recomputed from the per-game rows in the run zips: each run's test
   M, win share and curve area, the three contrasts and verdicts, the health stop and the queue
   predictions. They must equal the store's final.json and health.json, and the script stops if
   they do not. It also writes `test_games.csv` (one row per item and test game) and recomputes
   H1 from that file alone;
2. how robust H1's verdict is to the interval method: a Welch interval, arms B and I pooled
   alone, a Bonferroni interval for three hypotheses, an interval over seed pairs, an exact
   permutation test over run labels, the gain as a share of arm B's M, and the verdict with each
   run left out;
3. where each run's change in test M from the start comes from: games whose outcome flipped
   (mostly losses that became wins) and the other games (mostly the length of won games), with
   questions per game, wasted questions with 2 left, early question EIG, opening questions and
   the causes of losses;
4. the learning curve: arm B minus arm I and arm U minus arm I in greedy dev M at updates 20,
   40 and 60, and how dev M and test M agree at update 60;
5. arm U against arm I: test M, and the bonus each training game earned, by outcome, from the
   trainer's per-move credit log;
6. how far each run moved from the start: KL, entropy and the mean size of the token advantages,
   by window, beside E13's per-game runs and E12's four runs (from their records in this
   repository);
7. the seed spread of test M, dev M at update 60 and the curve area, and how much one run's M
   moves with how it happens to play each game (part of the seed spread on fixed games);
8. per run, the time per update and the peak GPU memory;
9. added after the independent review of 2026-12-18: H2 under the methods check 2 applies to H1;
   how much wider H1's interval is for new test games; the signed and absolute credit per move,
   split into its task part and its bonus part; how dev M and test M agree within arms; the fall
   in entropy; the seed spread's own interval; and the dev gap at update 60 as a share of arm B's
   dev M.

Only check 1 recomputes pre-registered numbers. Everything else describes the runs and decides
nothing. Intervals over runs are 95% t intervals, with the spread pooled over every run of every
arm (7 degrees of freedom; `pooled_contrast`, Eq. E15.2) unless the line says otherwise.

Sources, checked by sha256 here: the queue's store, egrpo-shared/E15/f8c706a-d29714d5-main/
(progress.json, final.json, health.json, and the 11 zips, each against the sha256 that
progress.json records). On 2026-12-18 the script read copies on the user's machine; its output is
saved next to it, in `post_run_check_output.txt`. The settings (bars, margins, points) come from
this folder's config.json, the run's own configuration.

Run from the repository root:
    uv run python results/explore/iteration-3-memory-and-curve/E15-f8c706a-d29714d5-main/post_run_check.py <store folder>
"""

import hashlib
import itertools
import json
import math
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from statistical_analysis.main_run import NO, bar_verdict, curve_area, pooled_contrast
from statistical_analysis.power import pooled_sd

QUEUE_ID = "f8c706a-d29714d5-main"
HERE = Path(__file__).resolve().parent
E15 = json.loads((HERE / "config.json").read_text(encoding="utf-8"))["e15"]
RULE = E15["verdicts"]
ARMS, POINTS, START = ("B", "I", "U"), tuple(E15["points"]), "start-s0"
HYPOTHESES = 3  # H1 and the two halves of H2, each read at 95% (the card)
CSV_LIMIT = 256 * 1024  # the size limit for small raw files in a record folder
E13_RUNS = HERE.parent / "E13-17ab8db-818f76f0-pilot" / "runs"
E12_RUNS = sorted(HERE.parent.glob("E12-*-16b1896-pilot"))


def read_jsonl(archive: zipfile.ZipFile, name: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in archive.read(name).decode("utf-8").splitlines() if line]


def open_zip(path: Path, sha256: str) -> zipfile.ZipFile:
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha256, f"Not the expected zip: {path}"
    return zipfile.ZipFile(path)


def interval(contrast: dict[str, Any], digits: int = 3) -> str:
    return (
        f"{contrast['mean']:+.{digits}f} ({contrast['low']:+.{digits}f} to "
        f"{contrast['high']:+.{digits}f})"
    )


def contrast_of(values: dict[str, list[float]], reference: str, treated: str = "I") -> str:
    """Reference minus treated, with the spread pooled over every arm given (Eq. E15.2)."""
    return interval(
        pooled_contrast(values, reference=reference, treated=treated, level=RULE["level"])
    )


def by_arm(table: pd.DataFrame, column: str) -> dict[str, list[float]]:
    return {arm: table.loc[table["arm"] == arm, column].astype(float).tolist() for arm in ARMS}


def questions(moves: list[dict[str, Any]]) -> int:
    return sum(move["action"].startswith("Q") for move in moves)


def close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


store = Path(sys.argv[1])
progress = json.loads((store / "progress.json").read_text(encoding="utf-8"))
final = json.loads((store / "final.json").read_text(encoding="utf-8"))
health = json.loads((store / "health.json").read_text(encoding="utf-8"))
assert progress["queue_id"] == QUEUE_ID and final["status"] == "finished", "Not this queue's store."
archives: dict[str, zipfile.ZipFile] = {}
for item, entry in progress["runs"].items():
    assert entry["status"] == "done" and entry["gates_passed"], f"{item} did not pass its gates."
    archives[item] = open_zip(store / "runs" / entry["zip"], entry["sha256"])
RUNS = [f"{arm}-s{seed}" for arm, seed in E15["queue"]]
assert sorted(archives) == sorted([START, *RUNS]), "The store holds the start and the 10 runs."
summaries = {item: json.loads(archive.read("summary.json")) for item, archive in archives.items()}
test = {item: pd.DataFrame(read_jsonl(a, "test_games.jsonl")).set_index("game_id") for item, a in archives.items()}  # fmt: skip
dev = {item: pd.DataFrame(read_jsonl(a, "dev_games.jsonl")) for item, a in archives.items()}
print(f"Queue {QUEUE_ID}: the 11 zips match the sha256 in progress.json, and every item passed its gates.")  # fmt: skip

# 1. The pre-registered numbers, recomputed.
print("\n1. The pre-registered numbers, recomputed from the per-game rows")
start_test, start_dev = test[START], dev[START]
assert (start_dev["step"] == 0).all() and (start_test["step"] == 0).all()
start_dev_m = float(start_dev["M"].mean())
assert len(start_test) == E15["test_games"] and len(start_dev) == E15["dev_games"]
print(f"  the start: dev M {start_dev_m:.3f} ({int(start_dev['success'].sum())} of 200 won), "
      f"test M {start_test['M'].mean():.3f} ({int(start_test['success'].sum())} of 500 won)")  # fmt: skip
rows = []
for item in RUNS:
    s, games = summaries[item], dev[item]
    dev_m = {step: float(games.loc[games["step"] == step, "M"].mean()) for step in POINTS[1:]}
    assert all((games["step"] == step).sum() == E15["dev_games"] for step in POINTS[1:])
    area = curve_area([(0, start_dev_m), *dev_m.items()])
    row = {"item": item, "arm": s["arm"], "seed": s["seed"], "test_M": float(test[item]["M"].mean()),
           "test_success": float(test[item]["success"].mean()), "area": area,
           **{f"dev_M_{step}": value for step, value in dev_m.items()}}  # fmt: skip
    assert len(test[item]) == E15["test_games"] and list(test[item].index) == list(start_test.index)
    for key in ("test_M", "test_success", "area"):
        assert close(row[key], s["endpoints"][key]), f"{item}: {key} differs from its summary."
    rows.append(row)
runs = pd.DataFrame(rows)
for record in final["runs"]:
    mine = runs[runs["item"] == f"{record['arm']}-s{record['seed']}"].iloc[0]
    assert all(close(mine[key], record[key]) for key in ("test_M", "test_success", "area"))
print(runs.round(4).to_string(index=False))

# test_games.csv: one row per item and test game, so that H1 can be recomputed from the repository.
table = pd.concat(
    [
        pd.DataFrame({"item": item, "game_id": games.index, "won": games["success"].astype(int),
                      "M": games["M"], "opening": games["moves"].map(lambda m: m[0]["action"])})
        for item, games in test.items()
    ],
    ignore_index=True,
)  # fmt: skip
csv_path = HERE / "test_games.csv"
table.sort_values(["item", "game_id"]).to_csv(csv_path, index=False)
assert csv_path.stat().st_size < CSV_LIMIT, "test_games.csv is over the size limit."
from_csv = pd.read_csv(csv_path)
per_item = from_csv[from_csv["item"] != START].groupby("item")[["M", "won"]].mean().reset_index()
per_item["arm"] = per_item["item"].str[0]


def read_h1(values: dict[str, list[float]], wins: dict[str, list[float]]) -> dict[str, Any]:
    """H1 by the card's rule (Eq. E15.2 and E15.3), as the notebook reads it."""
    contrast = pooled_contrast(values, reference="B", treated="I", level=RULE["level"])
    bar = RULE["h1_relative_bar"] * contrast["reference_mean"]
    change = float(np.mean(wins["I"]) - np.mean(wins["B"]))
    ok = change >= -RULE["h1_success_margin"] - 1e-12
    return {**contrast, "bar": bar, "success_change": change,
            "verdict": bar_verdict(contrast, bar=bar, extra_ok=ok)}  # fmt: skip


h1 = read_h1(by_arm(runs, "test_M"), by_arm(runs, "test_success"))
h1_csv = read_h1(by_arm(per_item, "M"), by_arm(per_item, "won"))
results = {"H1": h1}
for name, reference in (("H2 first half", "B"), ("H2 second half", "U")):
    contrast = pooled_contrast(by_arm(runs, "area"), reference=reference, treated="I", level=RULE["level"])  # fmt: skip
    bar = RULE["h2_relative_bar"] * contrast["reference_mean"]
    results[name] = {**contrast, "bar": bar, "verdict": bar_verdict(contrast, bar=bar)}
for name, mine in results.items():
    theirs = final["results"][name]
    assert mine["verdict"] == theirs["verdict"], f"{name}: the verdict differs from final.json."
    for key in ("mean", "low", "high", "bar", "sd_pooled"):
        assert close(mine[key], theirs[key]), f"{name}: {key} differs from final.json."
    print(f"  {name}: D = {interval(mine)}, bar {mine['bar']:.3f}, verdict: {mine['verdict']}"
          f" (equal to final.json)")  # fmt: skip
for key in ("mean", "low", "high", "success_change"):
    assert close(h1_csv[key], h1[key]), f"H1 from test_games.csv differs in {key}."
assert h1_csv["verdict"] == h1["verdict"]
print(f"  H1 from test_games.csv alone: {interval(h1_csv)}, win share I minus B "
      f"{h1_csv['success_change']:+.3f}, {h1_csv['verdict']} ({csv_path.stat().st_size:,} bytes)")  # fmt: skip

checks = []
for arm, seed in E15["health"]["runs"]:
    observed = summaries[f"{arm}-s{seed}"]["observed"]
    checks += [observed["dev_valid_rate_last"] >= E15["health"]["minimum_valid_rate"],
               observed["dev_M_last"] - start_dev_m <= E15["health"]["most_M_above_start"]]  # fmt: skip
    rule = {r["name"]: r for r in health["rules"] if r["run"] == f"{arm}-s{seed}"}
    assert close(rule["dev_M_above_start"]["observed"], observed["dev_M_last"] - start_dev_m)
assert all(checks) and health["continue"], "The health stop differs from health.json."
learning = sum(
    summaries[item]["observed"]["dev_M_change_last"] <= -E15["learn_drop"]
    for item in RUNS
    if item.startswith("B")
)
print("  the health stop: every rule passes for B-s40, I-s40 and U-s40 (equal to health.json)")
print(f"  queue predictions: arm B runs whose greedy dev M fell by at least {E15['learn_drop']} by "
      f"update 60: {learning} of 4 (predicted at least 3); pooled seed spread of test M "
      f"{h1['sd_pooled']:.3f} (predicted at most 0.5)")  # fmt: skip
for item in RUNS:
    failed = [p["name"] for p in summaries[item]["predictions"] if not p["passed"]]
    print(f"    {item}: test success {summaries[item]['observed']['test_success']:.3f}, KL over the "
          f"last third {summaries[item]['observed']['kl_last_third']:.4f}; failed predictions: "
          f"{failed or 'none'}")  # fmt: skip

# 2. How robust H1's verdict is.
print("\n2. H1 under other interval methods (not pre-registered; the verdict stays the card's)")
b, i = (runs.loc[runs["arm"] == arm, "test_M"].to_numpy(float) for arm in ("B", "I"))
d = b.mean() - i.mean()
var_b, var_i = b.var(ddof=1) / len(b), i.var(ddof=1) / len(i)
se = math.sqrt(var_b + var_i)
welch_df = (var_b + var_i) ** 2 / (var_b**2 / (len(b) - 1) + var_i**2 / (len(i) - 1))
half = stats.t.ppf((1 + RULE["level"]) / 2, welch_df) * se
print(f"  Welch (unequal spreads, {welch_df:.1f} degrees of freedom): {d:+.3f} ({d - half:+.3f} to {d + half:+.3f})")  # fmt: skip
print(f"  arms B and I pooled alone (6 degrees of freedom): {contrast_of({'B': list(b), 'I': list(i)}, 'B')}")  # fmt: skip
t_bonferroni = stats.t.ppf(1 - (1 - RULE["level"]) / (2 * HYPOTHESES), h1["df"])
print(f"  Bonferroni for {HYPOTHESES} hypotheses ({1 - (1 - RULE['level']) / HYPOTHESES:.4f} each): "
      f"{d:+.3f} ({d - t_bonferroni * h1['se']:+.3f} to {d + t_bonferroni * h1['se']:+.3f})")  # fmt: skip
pairs = runs.pivot(index="seed", columns="arm", values="test_M").dropna(subset=["B", "I"])
gaps = (pairs["B"] - pairs["I"]).to_numpy()
half = stats.t.ppf((1 + RULE["level"]) / 2, len(gaps) - 1) * gaps.std(ddof=1) / math.sqrt(len(gaps))
print(f"  over seed pairs (B minus I at seeds {list(pairs.index)}: {np.round(gaps, 3).tolist()}; "
      f"{len(gaps) - 1} degrees of freedom): {gaps.mean():+.3f} ({gaps.mean() - half:+.3f} to "
      f"{gaps.mean() + half:+.3f}); the design does not pair runs (E13)")  # fmt: skip
values, splits = (
    np.concatenate([b, i]),
    list(itertools.combinations(range(len(b) + len(i)), len(b))),
)
extreme = 0
for chosen in splits:
    mask = np.zeros(len(values), bool)
    mask[list(chosen)] = True
    extreme += abs(values[mask].mean() - values[~mask].mean()) >= abs(d) - 1e-12
print(f"  exact permutation test over run labels (arms B and I): {extreme} of {len(splits)} splits "
      f"are as extreme, two-sided p = {extreme / len(splits):.3f}; every arm I run is below every "
      f"arm B run: {bool(i.max() < b.min())}")  # fmt: skip
reference = h1["reference_mean"]
print(f"  the gain as a share of arm B's M: {d / reference:.1%} (interval {h1['low'] / reference:.1%} "
      f"to {h1['high'] / reference:.1%}); the bar is {RULE['h1_relative_bar']:.0%}; (D - bar) / se "
      f"= {(d - h1['bar']) / h1['se']:.2f}")  # fmt: skip
for item in RUNS:
    kept = runs[runs["item"] != item]
    left = read_h1(by_arm(kept, "test_M"), by_arm(kept, "test_success"))
    print(f"    without {item}: D {interval(left)}, bar {left['bar']:.3f}: {left['verdict']}")

# 3. Where the change in test M comes from.
print(
    "\n3. Each run's change in test M from the start, split by whether the game's outcome flipped"
)
start_questions = start_test["moves"].map(questions)
print(f"  the start: {int((~start_test['success']).sum())} losses, won games {start_test.loc[start_test['success'], 'M'].mean():.3f} "
      f"moves, {start_questions.mean():.3f} questions per game, wasted questions with 2 left "
      f"{start_test['zero_eig_at_two_left'].mean():.3f}, early question EIG "
      f"{start_test['early_question_eig'].mean():.4f}, openers "
      f"{start_test['moves'].map(lambda m: m[0]['action']).value_counts().to_dict()}, causes of "
      f"losses {start_test.loc[~start_test['success'], 'failure_cause'].value_counts().to_dict()}")  # fmt: skip
rows = []
for item in RUNS:
    last = test[item]
    flipped = start_test["success"] != last["success"]
    won_both = start_test["success"] & last["success"]
    change = last["M"] - start_test["M"]
    rows.append({
        "item": item, "arm": item[0], "losses": int((~last["success"]).sum()),
        "lost_then_won": int((~start_test["success"] & last["success"]).sum()),
        "won_then_lost": int((start_test["success"] & ~last["success"]).sum()),
        "change": change.mean(), "from_flipped": change[flipped].sum() / len(change),
        "from_others": change[~flipped].sum() / len(change), "won_both_change": change[won_both].mean(),
        "questions": last["moves"].map(questions).mean(),
        "wasted_two_left": last["zero_eig_at_two_left"].mean(),
        "early_eig": last["early_question_eig"].mean(),
        "openers": last["moves"].map(lambda m: m[0]["action"]).value_counts().to_dict(),
        "loss_causes": last.loc[~last["success"], "failure_cause"].value_counts().to_dict(),
    })  # fmt: skip
parts = pd.DataFrame(rows)
with pd.option_context("display.width", 250, "display.max_colwidth", 40):
    print(parts.round(3).to_string(index=False))
measures = ["change", "from_flipped", "from_others", "won_both_change", "questions",
            "wasted_two_left", "early_eig", "losses"]  # fmt: skip
print("  arm means:")
print(parts.groupby("arm")[measures].mean().round(3).to_string())
print("  contrasts (reference minus arm I; a positive value means arm I has less):")
for column in measures:
    print(f"    {column}: B - I {contrast_of(by_arm(parts, column), 'B')}; "
          f"U - I {contrast_of(by_arm(parts, column), 'U')}")  # fmt: skip

# 4. The learning curve.
print("\n4. Greedy dev M by point, and how the curve area reads it")
for step in POINTS[1:]:
    column = f"dev_M_{step}"
    means = {arm: round(float(np.mean(v)), 3) for arm, v in by_arm(runs, column).items()}
    print(f"  update {step}: arm means {means}; B - I {contrast_of(by_arm(runs, column), 'B')}; "
          f"U - I {contrast_of(by_arm(runs, column), 'U')}")  # fmt: skip
print(
    "  the area gives updates 0 and 60 half the weight of 20 and 40 (Eq. E15.1); update 0 is "
    "the same for every run"
)
r = stats.pearsonr(runs["dev_M_60"], runs["test_M"])
print(f"  dev M and test M at update 60, over the 10 runs: correlation {r.statistic:.2f}; arm B "
      f"minus arm I is {contrast_of(by_arm(runs, 'dev_M_60'), 'B')} on dev and {interval(h1)} on test")  # fmt: skip

# 5. Arm U against arm I, and the bonus each training game earned.
print("\n5. Arm U against arm I")
print(f"  test M, U - I: {contrast_of(by_arm(runs, 'test_M'), 'U')}; win share U - I: "
      f"{np.mean(by_arm(runs, 'test_success')['U']) - np.mean(by_arm(runs, 'test_success')['I']):+.4f}")  # fmt: skip
print("  the bonus summed over each training game (all 60 updates), by the game's end:")
for item in RUNS:
    if item.startswith("B"):
        continue
    credit = pd.DataFrame(read_jsonl(archives[item], "trainer/credit-0.jsonl"))
    games = credit.groupby(["update", "rollout_id"]).agg(
        bonus=("bonus", "sum"), end=("end_reason", "last"), k_last=("k_after", "last")
    )
    won = games["end"] == "correct_guess"
    resolved = won & (games["k_last"] == 1)
    print(f"    {item}: {len(games)} games; won: mean bonus {games.loc[won, 'bonus'].mean():.3f} "
          f"(min {games.loc[won, 'bonus'].min():.3f}, max {games.loc[won, 'bonus'].max():.3f}); "
          f"won with one candidate left at the guess: {resolved.sum()} of {won.sum()}; lost: "
          f"{(~won).sum()} games, mean bonus {games.loc[~won, 'bonus'].mean():.3f}")  # fmt: skip
two_left = pd.concat(
    [pd.DataFrame(summaries[item]["credit_two_left"]).assign(arm=item[0]) for item in RUNS]
)
print("  mean credit by kind of move with 2 candidates left, by window (from each run's summary):")
print(two_left.groupby(["arm", "kind"]).mean(numeric_only=True).round(3).to_string())

# 6. How far each run moved from the start.
print("\n6. KL to the start, entropy and the mean size of the token advantages, by window")
rows = []
for item in RUNS:
    for window in summaries[item]["training"]:
        rows.append({"item": item, "arm": item[0], "window": window["window"], "kl": window["kl"],
                     "entropy": window["entropy"], "abs_advantage": window["mean_abs_token_advantage"]})  # fmt: skip
moved = pd.DataFrame(rows)
print(moved.pivot(index="item", columns="window", values=["kl", "entropy", "abs_advantage"]).round(4).to_string())  # fmt: skip
print("  arm means:")
print(moved.groupby(["arm", "window"])[["kl", "entropy", "abs_advantage"]].mean().round(4).to_string())  # fmt: skip
print("  for comparison, per-game credit (description only: other seeds, sessions and code):")
for path in sorted(E13_RUNS.glob("*/summary.json")):
    windows = json.loads(path.read_text(encoding="utf-8"))["training"]
    print(f"    E13 {path.parent.name}: " + "; ".join(
        f"{w['window']} KL {w['kl']:.4f}, |A| {w['mean_abs_token_advantage']:.3f}" for w in windows))  # fmt: skip
for folder in E12_RUNS:
    s = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    print(f"    E12 {s['setting']['name']} (arm B): " + "; ".join(
        f"{w['window']} KL {w['kl']:.4f}" for w in s["training"]))  # fmt: skip

# 7. Spread and precision.
print("\n7. The seed spread, pooled over the three arms (7 degrees of freedom)")
for column in ("test_M", "dev_M_60", "area"):
    sd, freedom = pooled_sd([np.asarray(v) for v in by_arm(runs, column).values()])
    print(f"  {column}: {sd:.3f}")
print(
    "  E13 measured 0.36 for dev M at update 60 (per-game credit, 4 degrees of freedom), and "
    "E15 was sized on it: H1's planned interval was about +/-0.60 moves"
)
print(f"  H1's interval came out at +/-{h1['high'] - h1['mean']:.3f} moves")
# This measures how two runs of one arm differ game by game on the same games: part of the seed
# spread. It is not the uncertainty from which test games were drawn; check 9b estimates that.
print(
    "  how much one run's M moves with how it plays each game, on the same games (part of the seed"
)
print(
    "  spread; the sd of per-game differences between two runs of one arm, / sqrt(2) and sqrt(games)):"
)
for name, games_by_item, count in (
    ("test", {item: test[item]["M"] for item in RUNS}, E15["test_games"]),
    ("dev at update 60", {item: dev[item][dev[item]["step"] == 60].set_index("game_id")["M"] for item in RUNS}, E15["dev_games"]),
):  # fmt: skip
    sds = [
        float((games_by_item[a] - games_by_item[b]).std(ddof=1))
        for a, b in itertools.combinations(RUNS, 2)
        if a[0] == b[0]
    ]
    print(f"    {name}: {np.mean(sds) / math.sqrt(2) / math.sqrt(count):.3f} moves "
          f"(mean sd of per-game differences {np.mean(sds):.2f}, {len(sds)} pairs)")  # fmt: skip

# 8. Time and memory. The runs share one Python process, and the trainer never resets either peak
# counter (src/rl_pipeline/trainer.py reads torch.cuda.max_memory_allocated and
# max_memory_reserved), so both of a run's peaks are the session's largest so far.
print("\n8. Time and memory (runs in queue order; both peaks are the session's largest so far)")
for item in RUNS:
    metrics = [line["metrics"] for line in read_jsonl(archives[item], "trainer/metrics-0.jsonl")]
    seconds = [m["perf/update_seconds"] for m in metrics if "perf/update_seconds" in m]
    allocated = [m["resources/peak_allocated_gib"] for m in metrics if "resources/peak_allocated_gib" in m]  # fmt: skip
    reserved = [m["resources/peak_reserved_gib"] for m in metrics if "resources/peak_reserved_gib" in m]  # fmt: skip
    print(f"  {item}: {len(seconds)} updates, {np.mean(seconds):.1f} s each on average "
          f"({min(seconds):.1f} to {max(seconds):.1f}); peak GPU memory {max(allocated):.2f} GiB "
          f"allocated, {max(reserved):.2f} GiB reserved; the run took "
          f"{progress['runs'][item]['minutes']:.0f} minutes")  # fmt: skip
first = min(entry["started_utc"] for entry in progress["runs"].values())
last = max(entry["ended_utc"] for entry in progress["runs"].values())
print(
    f"  the queue: from {first} to {last}, in session(s) "
    f"{sorted({entry['session'] for entry in progress['runs'].values()})}"
)

# 9. Added after the independent review of 2026-12-18. Not pre-registered; it decides nothing.
print("\n9. Added after the independent review (2026-12-18; not pre-registered, decides nothing)")


def method_verdict(mean: float, low: float, high: float, bar: float) -> str:
    """Eq. E15.3 applied to an interval from another method (H2 has no extra condition)."""
    return bar_verdict({"mean": mean, "low": low, "high": high}, bar=bar)


# 9a. H2 read with the methods that check 2 applies to H1.
print("  a. H2 under the methods check 2 applies to H1 (the verdict of record stays the card's):")
for name, ref_arm in (("H2 first half", "B"), ("H2 second half", "U")):
    ref, tre = (runs.loc[runs["arm"] == arm, "area"].to_numpy(float) for arm in (ref_arm, "I"))
    res, gap = results[name], ref.mean() - tre.mean()
    var_r, var_t = ref.var(ddof=1) / len(ref), tre.var(ddof=1) / len(tre)
    welch_df = (var_r + var_t) ** 2 / (var_r**2 / (len(ref) - 1) + var_t**2 / (len(tre) - 1))
    welch_half = stats.t.ppf((1 + RULE["level"]) / 2, welch_df) * math.sqrt(var_r + var_t)
    bonferroni_half = t_bonferroni * res["se"]
    alone = pooled_contrast({ref_arm: list(ref), "I": list(tre)}, reference=ref_arm, treated="I", level=RULE["level"])  # fmt: skip
    print(f"    {name}: {interval(res)}, bar {res['bar']:.3f}, {res['verdict']}; Welch "
          f"({welch_df:.1f} degrees of freedom) high end {gap + welch_half:.3f}: "
          f"{method_verdict(gap, gap - welch_half, gap + welch_half, res['bar'])}; Bonferroni "
          f"high end {gap + bonferroni_half:.3f}: "
          f"{method_verdict(gap, gap - bonferroni_half, gap + bonferroni_half, res['bar'])}; arms "
          f"{ref_arm} and I pooled alone high end {alone['high']:.3f}: "
          f"{method_verdict(alone['mean'], alone['low'], alone['high'], res['bar'])}")  # fmt: skip
    left_out = []
    for item in RUNS:
        kept = runs[runs["item"] != item]
        c = pooled_contrast(by_arm(kept, "area"), reference=ref_arm, treated="I", level=RULE["level"])  # fmt: skip
        verdict = bar_verdict(c, bar=RULE["h2_relative_bar"] * c["reference_mean"])
        left_out.append(f"{item} {c['high']:.3f} {'no' if verdict == NO else verdict}")
    print("      each run left out (high end, verdict): " + "; ".join(left_out))
start_area = curve_area([(step, start_dev_m) for step in POINTS])
print(f"  arm B's area gain over the start (whose area is its dev M, {start_area:.3f}): "
      f"{start_area - np.mean(by_arm(runs, 'area')['B']):.3f}, "
      f"against H2's first bar of {results['H2 first half']['bar']:.3f}")  # fmt: skip

# 9b. H1 for new test games. The arm x game interaction is the same in every run, so the spread
# over runs does not contain it; adding its share to the standard error gives the interval for a
# new draw of test games as well as new training seeds.
by_game = pd.DataFrame({item: test[item]["M"].astype(float) for item in RUNS})  # games x runs
columns = {arm: [c for c in by_game if c.startswith(arm)] for arm in ("B", "I")}
per_game_gap = by_game[columns["B"]].mean(axis=1) - by_game[columns["I"]].mean(axis=1)
run_by_game = sum(
    (by_game[cols].sub(by_game[cols].mean(axis=0), axis=1).var(axis=1, ddof=1) / len(cols)).mean()
    for cols in columns.values()
)
interaction = max(float(per_game_gap.var(ddof=1) - run_by_game), 0.0)
se_new = math.sqrt(h1["se"] ** 2 + interaction / len(by_game))
t_level = stats.t.ppf((1 + RULE["level"]) / 2, h1["df"])
rng = np.random.default_rng(0)
draws = []
for _ in range(4000):
    games_drawn = rng.integers(0, len(by_game), len(by_game))
    b_drawn = rng.choice(columns["B"], len(columns["B"]))
    i_drawn = rng.choice(columns["I"], len(columns["I"]))
    sample = by_game.iloc[games_drawn]
    draws.append(sample[b_drawn].to_numpy().mean() - sample[i_drawn].to_numpy().mean())
print(f"  b. H1 for new test games: the per-game gap B - I varies with variance "
      f"{per_game_gap.var(ddof=1):.3f}, of which {run_by_game:.3f} is run-by-game noise and "
      f"{interaction:.3f} an arm-by-game interaction; the standard error grows from {h1['se']:.4f} "
      f"to {se_new:.4f}; interval {h1['mean'] - t_level * se_new:+.3f} to "
      f"{h1['mean'] + t_level * se_new:+.3f} ({(h1['mean'] - t_level * se_new) / reference:.1%} to "
      f"{(h1['mean'] + t_level * se_new) / reference:.1%} of arm B's M); a bootstrap over runs and "
      f"games (4000 draws, seed 0): {np.percentile(draws, 2.5):+.3f} to {np.percentile(draws, 97.5):+.3f}")  # fmt: skip

# 9c. The credit per move, signed and absolute, split into the task part and the bonus part.
print(
    "  c. Credit per move from the trainer's credit log (all 60 updates): signed mean and mean size"
)
for item in RUNS:
    credit = pd.DataFrame(read_jsonl(archives[item], "trainer/credit-0.jsonl"))
    bonus = credit["bonus"].fillna(0.0).astype(float)
    task = credit["credit"].astype(float) - bonus
    print(f"    {item}: {len(credit)} moves; credit {credit['credit'].mean():+.4f} (size "
          f"{credit['credit'].abs().mean():.4f}); task part {task.mean():+.4f} (size "
          f"{task.abs().mean():.4f}); bonus part {bonus.mean():+.4f}")  # fmt: skip

# 9d. Dev M and test M at update 60, within arms (each arm's mean removed).
centred = runs.assign(
    dev=runs["dev_M_60"] - runs.groupby("arm")["dev_M_60"].transform("mean"),
    tested=runs["test_M"] - runs.groupby("arm")["test_M"].transform("mean"),
)
print(f"  d. dev M and test M at update 60: correlation {r.statistic:.2f} over the 10 runs, "
      f"{stats.pearsonr(centred['dev'], centred['tested']).statistic:.2f} within arms")  # fmt: skip

# 9e. The fall in entropy from the first window to the last.
entropy = moved.groupby(["arm", "window"])["entropy"].mean().unstack()
print("  e. entropy, last window (41-60) minus first (1-20), arm means: "
      + ", ".join(f"{arm} {entropy.loc[arm, '41-60'] - entropy.loc[arm, '1-20']:+.3f}" for arm in ARMS))  # fmt: skip

# 9f. The seed spread's own 95% interval (chi-square, 7 degrees of freedom).
print("  f. the seed spread with its own 95% interval (7 degrees of freedom):")
for column in ("test_M", "dev_M_60", "area"):
    sd, freedom = pooled_sd([np.asarray(v) for v in by_arm(runs, column).values()])
    low = sd * math.sqrt(freedom / stats.chi2.ppf(0.975, freedom))
    high = sd * math.sqrt(freedom / stats.chi2.ppf(0.025, freedom))
    print(f"    {column}: {sd:.3f} ({low:.3f} to {high:.3f})")

# 9g. The dev gap at update 60 as a share of arm B's dev M, beside the test gap.
dev_gap = pooled_contrast(by_arm(runs, "dev_M_60"), reference="B", treated="I", level=RULE["level"])
print(f"  g. arm B minus arm I at update 60: dev {interval(dev_gap)}, {dev_gap['mean'] / dev_gap['reference_mean']:.1%} "
      f"of arm B's dev M ({dev_gap['reference_mean']:.3f}); test {interval(h1)}, "
      f"{h1['mean'] / reference:.1%} of arm B's test M")  # fmt: skip

print(f"\nThe verdicts are read by the card's rule: {[(k, v['verdict']) for k, v in results.items()]}; "
      f"'{NO}' rules out gains as large as the bar.")  # fmt: skip
