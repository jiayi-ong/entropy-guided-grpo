# Controller baselines: dev games at 16 and 32 candidates

Scripted random and greedy-EIG controllers (`baselines_sft.controllers`) played over the
Zoo dev games. No model, no API calls. This is the reference for person D's move-count
comparisons; it is not the final evaluation protocol.

## Setup

| Setting | Value |
| --- | --- |
| Games | All 200 dev games at 16 candidates and all 200 at 32, anonymous variant, at most 20 moves |
| Controllers | Greedy-EIG (seed 0); random (seeds 0 to 4) |
| Catalog | 21 questions (15 Boolean + 6 `legs == k`) |
| Schema | `s-4b21942276` |
| Code | `git_commit` `958569bb9661ae3d5c344ccaf3b496d298d5bc2b` (`komal` after PRs #3 to #5) |
| Games provenance | `games_jsonl_sha256` and `manifests_sha256` in `summary.json` (the latter from `data/manifests/uci_zoo/splits.json`) |
| Notebook | `notebooks/02c_controller_baselines.ipynb`, now `notebooks/04_controller_baselines.ipynb` |

`git_commit` is the source commit the notebook ran on. `git_dirty` checks for uncommitted
changes under `src`, `notebooks` and `tests`; it is false for this run. The rows were first
produced before the branch was rebased onto the one-guess rules; rerunning on the merged
commit above gave byte-identical `rows.jsonl`. Person D can confirm they use the same games by
comparing the two hashes.

Floats in `summary.json` are rounded to 4 decimals; `rows.jsonl` is raw.

The five random seeds are an assumption still to be confirmed with person D. Failed games
are charged M = 21 moves.

## Files

- `rows.jsonl`: 2,400 rows, one per controller, seed and game: `controller`, `seed`,
  `candidate_count`, `game_id`, `success`, `actual_moves`, `failure_penalized_moves`,
  `repeats` (question actions that repeat an earlier question in that game).
- `summary.json` (metric `mean_actual_moves_all_games`): configuration, git commit, the per-seed metrics, and the aggregates.

## Observations

`success@k` is the share of games won in at most k actual moves. Random rows are the mean
over 5 seeds, with the min to max of the per-seed values in brackets.

| Controller | Candidates | success@5 | success@8 | success@12 | success@20 | Mean M | Mean actual moves (all games) | Mean repeats |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Greedy | 16 | 0.935 | 1.000 | 1.000 | 1.000 | 5.030 | 5.030 | 0 |
| Greedy | 32 | 0.055 | 1.000 | 1.000 | 1.000 | 6.055 | 6.055 | 0 |
| Random | 16 | 0.131 [0.115, 0.145] | 0.393 [0.365, 0.435] | 0.673 [0.640, 0.720] | 0.982 [0.965, 0.995] | 10.679 [10.165, 10.885] | 10.661 [10.155, 10.880] | 0 |
| Random | 32 | 0.068 [0.045, 0.090] | 0.213 [0.170, 0.235] | 0.502 [0.460, 0.550] | 0.962 [0.950, 0.975] | 12.864 [12.490, 13.340] | 12.826 [12.465, 13.295] | 0 |

- Greedy won every dev game at both sizes. Its longest game took 6 moves at 16 candidates
  and 7 at 32.
- Random failed 18 of 1,000 games at 16 candidates and 38 of 1,000 at 32.
- No controller repeated a question. Repeats are 0 by construction (controllers never choose
  an already-asked question); they are computed from the actions as a check.
- Mean actual moves is over all games, with failed games counted at their actual 20 moves
  (Mean M counts them as 21).

## Interpretation

- Greedy's mean M is about 0.03 and 0.06 above log2(n) + 1 (5 and 6), which matches the
  expectation that greedy needs about one move per bit of entropy plus a final guess.
- Random needs roughly twice as many moves as greedy at both sizes, so the dev games
  separate a good questioner from a poor one when the move limit is below about 12.
- success@20 is close to 1 for random as well, so the 20-move limit alone does not
  separate the controllers; the smaller k values and mean M do.
