# Baseline: 50 dev games, 16 candidates

> **Rules changed after this run.** These games were played under the old rules: a wrong
> guess removed one candidate and the game went on, and a repeated question was answered
> again. Under the current rules each question may be asked once and a game has one guess
> (correct wins, wrong loses). The rerun under the
> current rules is in [`../baseline-dev-c16-n50-onceguess/`](../baseline-dev-c16-n50-onceguess/).

Greedy rollouts of the untrained base model, before any GRPO. The named and anonymous
variants play the same 50 games. This is not the final evaluation protocol.

## Setup

| Setting | Value |
| --- | --- |
| Model | `Qwen/Qwen2.5-1.5B-Instruct` at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| Device | CPU, float32, batch size 8 |
| Games | First 50 dev games in manifest order, 16 candidates, at most 20 moves |
| Action limit | `MAX_ACTION_TOKENS = 3` |
| Schema | `s-4b21942276` |
| Code | Commit `9aeb6a4`; `02b_baseline_rollouts.ipynb` was run from a temporary copy with `DEVICE = "cpu"` |

The run started from the working tree just before it was committed as `9aeb6a4`. This
`summary.json` predates the `git_commit` and `git_dirty` fields, so it does not contain
them. Later runs of 02b record both.

In `summary.json`, the absolute `PROJECT_DIR` and `OUTPUT_DIR` paths were replaced with
paths relative to the repository root. Nothing else in the saved records was changed.

## Files

- `summary.json`: settings, game IDs, and all metrics.
- `named-games.jsonl`, `anonymous-games.jsonl`: one complete trajectory per game.
- `named-turns.jsonl`, `anonymous-turns.jsonl`: one record per turn, with generated
  tokens, log probabilities, and the private transition, plus batch timing records.
- `baseline_analysis.ipynb`: plots of these results (outcomes, action types, per-game
  timelines, entropy, EIG, and a replay under smaller move limits). Reads only the files in
  this folder. Needs `matplotlib`.

## Observations

| Metric | Named | Anonymous |
| --- | --- | --- |
| Games won | 33 of 50 (0.66) | 28 of 50 (0.56) |
| Mean charged moves | 11.86 | 13.80 |
| Mean moves when won | 7.67 | 8.93 |
| Actions | 593 | 690 |
| Feedback: correct | 33 | 28 |
| Feedback: incorrect | 520 | 283 |
| Feedback: invalid | 40 | 362 |
| Feedback: yes / no | 0 / 0 | 8 / 9 |
| Mean EIG per answered question (bits) | none | 0.203 |
| Mean entropy drop per answered question (bits) | none | 0.262 |
| Mean task reward | 0.423 | 0.284 |
| Mean EIG reward | 0.423 | 0.291 |

- Paired wins over the same 50 games: both 19, named only 14, anonymous only 9, neither 8.
  Exact two-sided McNemar test: p ≈ 0.40.
- The 17 answered questions all come from 2 anonymous games.
- All 3,849 saved log probabilities are finite.

## Interpretation

- Almost all wins came from guessing, not from asking questions.
- The move limit is a confounder. With 20 moves and 16 candidates, guessing every
  candidate in turn always wins. If the target's position is random, this takes about
  8.5 moves on average and earns about 0.83 task reward, which beats the model in both
  variants.
- Win rate cannot measure question quality until the move limit is below the candidate
  count.
- The EIG and entropy-drop means rest on only 17 answered questions, all from anonymous
  games, so they cannot be used to compare the variants.
- These 50 games do not show a clear difference in win rate between the variants. That
  is not evidence that the variants are equally hard.
