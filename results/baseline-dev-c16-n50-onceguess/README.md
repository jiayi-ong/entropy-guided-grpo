# Baseline under the one-guess rules: 50 dev games, 16 candidates

Greedy rollouts of the untrained base model, before any GRPO, under the current rules: each
question may be asked once, and a game has one guess (correct wins, wrong loses, either ends
the game). The named and anonymous variants play the same 50 games as
[`../baseline-dev-c16-n50/`](../baseline-dev-c16-n50/), which used the old rules. This is
not the final evaluation protocol.

## Setup

| Setting | Value |
| --- | --- |
| Model | `Qwen/Qwen2.5-1.5B-Instruct` at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (same as the old run) |
| Device | CPU, float32, batch size 8, greedy decoding |
| Games | First 50 dev games in manifest order, 16 candidates, at most 20 moves |
| Action limit | `MAX_ACTION_TOKENS = 3` |
| Schema | `s-4b21942276` |
| Code | Commit `35fa2d8`, clean tree (`git_dirty: false`) |

`02b_baseline_rollouts.ipynb` was run unchanged except for two settings: `MODEL_REVISION`
pinned to the revision above, and `OUTPUT_DIR = runs/baseline-dev-c16-n50-onceguess`.

## Results, next to the old rules

| Metric | Named | Anonymous | Old named | Old anonymous |
| --- | --- | --- | --- | --- |
| Win rate | 0.06 (3 of 50) | 0.06 (3 of 50) | 0.66 | 0.56 |
| Mean task reward | -0.317 | -0.317 | 0.423 | 0.284 |
| Mean charged moves | 18.86 | 18.86 | 11.86 | 13.80 |
| Actions | 107 | 246 | 593 | 690 |
| First-time questions | 0 | 0 | 0 | 17 |
| Wrong guesses | 44 | 37 | 520 | 283 |
| Invalid actions | 60 | 206 | 40 | 362 |
| End: correct / wrong guess / move limit | 3 / 44 / 3 | 3 / 37 / 10 | 33 / - / 17 | 28 / - / 22 |

Paired wins: both 2, named only 1, anonymous only 1, neither 46. A single blind guess wins
1 time in 16 (6.25%) for a task reward of about -0.31, so the model is at chance.

## Interpretation

- The model asks no questions. It guesses on move 1, mostly `G13` (named: 44 of 50 games)
  or `G13`-`G15` (anonymous), and wins only when the target sits in that row.
- The move-limit losses never make a valid guess: named games type animal names (`swan`,
  `gnat`) instead of IDs, and anonymous games emit fragments such as `G\nG` or count past
  `G15`.
- With brute-force guessing gone, win rate now reflects whether the model gathers
  information before guessing. At the start of GRPO it does not, so early groups will see
  almost no information bonus; reward variation will come from lucky first guesses.

`baseline_analysis.ipynb` in this folder plots all of this from the saved records.

## Files

| File | Contents |
| --- | --- |
| `summary.json` | Settings, commit, model revision, game IDs, and metrics per variant |
| `named-games.jsonl`, `anonymous-games.jsonl` | One record per game |
| `named-turns.jsonl`, `anonymous-turns.jsonl` | One record per turn plus timing records |
| `baseline_analysis.ipynb` | Plots and tables from the saved records (needs `matplotlib`) |
