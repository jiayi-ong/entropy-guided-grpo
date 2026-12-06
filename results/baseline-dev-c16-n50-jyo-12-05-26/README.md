# Baseline with the catalog prompt: 50 dev games, 16 candidates

Greedy rollouts of the untrained base model, before any GRPO, under the one-guess rules and
with the prompt that lists the numbered question catalog (added in commit `873fc13`). The
named and anonymous variants play the same 50 games, with the same model revision, as
[`../baseline-dev-c16-n50-onceguess/`](../baseline-dev-c16-n50-onceguess/), which used the
earlier prompt. This is not the final evaluation protocol.

## Setup

| Setting | Value |
| --- | --- |
| Model | `Qwen/Qwen2.5-1.5B-Instruct`, requested as `main`, resolved to revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (same as the one-guess run) |
| Device | CPU, float32, batch size 8, greedy decoding |
| Games | First 50 dev games in manifest order, 16 candidates, at most 20 moves |
| Action limit | `MAX_ACTION_TOKENS = 3` |
| Schema | `s-4b21942276` |
| Code | Commit `4f4b735` with uncommitted changes (`git_dirty: true`); the run does not record which files changed |
| Run time | 31 min (named) and 1 h 49 min (anonymous) |

The run was made with `02b_baseline_rollouts.ipynb` (now `03_baseline_rollouts.ipynb`) and
`OUTPUT_DIR = runs/baseline-dev-c16-n50`; the files were moved here afterwards.

## Results, next to the one-guess run

| Metric | Named | Anonymous | One-guess named | One-guess anonymous |
| --- | --- | --- | --- | --- |
| Win rate | 0.04 (2 of 50) | 0.04 (2 of 50) | 0.06 | 0.06 |
| Mean task reward | -0.345 | -0.345 | -0.317 | -0.317 |
| Mean charged moves | 19.24 | 19.26 | 18.86 | 18.86 |
| Actions | 126 | 489 | 107 | 246 |
| Answered questions | 0 | 0 | 0 | 0 |
| Wrong guesses | 44 | 26 | 44 | 37 |
| Invalid actions | 80 | 461 | 60 | 206 |
| End: correct / wrong guess / move limit | 2 / 44 / 4 | 2 / 26 / 22 | 3 / 44 / 3 | 3 / 37 / 10 |

Paired wins: both 1, named only 1, anonymous only 1, neither 47.

## Observations

- The model asks no questions in either variant.
- Named: the first action is `G13` in 45 of 50 games. The other actions are mostly animal
  names typed instead of IDs (`swan`, `gnat`), which are invalid.
- Anonymous: the first action is spread out: `G16` in 14 games (an unlisted ID, so
  invalid), `G13` in 6, `G14` in 5. The most common action overall is the fragment `G\nG`
  (63 times), and the model counts past the last listed ID (`G18` to `G22`, 17 times each).

## Interpretation

- A blind guess wins 1 time in 16, about 3 of 50 games, so both runs are at chance. Winning
  one game fewer per variant than the one-guess run is within that chance level.
- More code changed between the two runs than the prompt (commits `35fa2d8` to `4f4b735`),
  so the rise in invalid actions in the anonymous variant cannot be attributed to the
  prompt alone.

`03_baseline_rollouts.ipynb` with `PLAY_NEW_RUN = False` loads and checks this folder and
shows every game move by move.

## Files

| File | Contents |
| --- | --- |
| `summary.json` | Settings, commit, model revision, game IDs, and metrics per variant |
| `named-games.jsonl`, `anonymous-games.jsonl` | One record per game |
| `named-turns.jsonl`, `anonymous-turns.jsonl` | One record per turn plus timing records |
| `02b_baseline_rollouts.executed.ipynb` | The notebook as it ran, with its printed outputs (setup, summary, first games) |
