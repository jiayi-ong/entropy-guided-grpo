# Handoff: Person A work on `komal/data-notebooks`

From Komal (Person A: data, environment semantics, beliefs, rollouts). This branch
starts from `main` at `653df51` (same content as `dev`). Everything is in a few commits
on top of that; nothing on `main` is changed until a PR is merged.

## Rule change: ask once, guess once

The baseline showed Qwen brute-forcing guesses and looping on repeats, so the game rules
changed (`TableGameEnvironment.step`, prompt in `rl_pipeline/rollout.py`):

- **Each question may be asked once.** A repeat still costs a move but is rejected: the
  feedback is `repeated`, no answer is given, nothing is filtered, and it earns no EIG.
  A negated question counts as a repeat of the plain one, since it reveals the same split.
- **One guess per game.** Guessing a listed ID ends the game: correct is a win
  (`end_reason="correct_guess"`), wrong is a loss (`"wrong_guess"`). A wrong guess no
  longer removes a candidate. An unlisted ID (for example `G99`) is an invalid action,
  costs a move, and is not the guess.
- **Move limit without a guess** is a loss (`"move_limit"`), as before.
- Rewards are unchanged in form: a lost game is charged `max_moves`, so an early wrong
  guess is never cheaper than using every move.
- `summarize()` now reports `repeat_per_action` (feedback `repeated` / actions) instead
  of `repeat_rate_of_answered`, because repeats are no longer answered.

This touches shared environment code that Yash's personB branches build on; rebase them
and rerun their tests. The saved baseline in `results/baseline-dev-c16-n50/` was produced
under the old rules; the rerun is in `results/baseline-dev-c16-n50-onceguess/` (see
Baseline status below).

## TL;DR

- New notebooks 01 (data), 02 (environment checks) and 03 (base-model baseline) sit
  next to your 06_train and 07_evaluation. Notebooks are the runnable entry points;
  logic stays in `src/`.
- The environment now records **entropy before/after** and **expected information gain
  (EIG)** on every move, in the existing `Transition` record, so they appear in every
  saved trace (`turns.jsonl`, rollout JSON).
- New **EIG reward**: `REWARD = "eig"` in 06_train. Default is unchanged.
- New **greedy rollout** option on `TransformersPolicy` (evaluation only; training still
  samples).
- Conda environment (`environment.yml`) with JupyterLab, pinned to `uv.lock`.
- 37 tests pass, ruff clean.

## Files of yours that were edited (please review)

About 70 lines in total. Each change is additive; defaults keep current behaviour.

| File | Change |
| --- | --- |
| `src/contracts.py` | `Transition` gains `entropy_before`, `entropy_after`, `expected_information_gain` (bits). |
| `src/game_environment/environment.py` | `TableGameEnvironment.step` fills those three fields. EIG is computed from the candidates left *before* the question. |
| `src/reward_design/rewards.py` | New `EIGReward`. `TaskReward` and `FixtureReward` untouched. |
| `src/rl_pipeline/config.py` | `RunConfig.information_weight = 0.1`; `reward` also accepts `"eig"`. |
| `src/rl_pipeline/train.py` | Picks the scorer from a small dict (`fixture` / `task` / `eig`). |
| `src/rl_pipeline/models.py` | `TransformersPolicy(..., greedy=False)`. With `greedy=True` it decodes greedily, and a temperature other than 1.0 raises `ValueError`. The trainer never sets it. |
| `notebooks/06_train.ipynb` | Adds the `INFORMATION_WEIGHT` setting and passes it to `RunConfig`. |
| `docs/CONTRACTS.md` | One row updated to describe the new `Transition` fields. |

Note: any code that constructs `Transition(...)` positionally now needs the three extra
fields. Only the environment and tests do this today.

## New files

| Path | What it is |
| --- | --- |
| `src/game_environment/dataset.py` | Dataset spec, schema inference, and loading of the source table. |
| `src/game_environment/profiles.py` | Profile audit, named/anonymous names and tables, and `load_audit()`. |
| `src/game_environment/manifests.py` | Train/dev/test/reserved manifests with leakage checks, `build_data()`, and `to_game_spec()` to turn a manifest row into your `GameSpec`. |
| `src/game_environment/beliefs.py` | `belief_entropy_bits(n) = log2(n)` and `expected_information_gain_bits(answers)`. |
| `src/rl_pipeline/baseline.py` | Greedy base-model rollouts (`run_rollouts`), saving raw per-turn and per-game records, plus `summarize()` metrics. |
| `configs/datasets/uci_zoo.json` | Zoo dataset spec (JSON, so no new dependency). |
| `data/raw/zoo.data`, `data/raw/PROVENANCE.md` | Raw UCI Zoo file and provenance. |
| `notebooks/01_data.ipynb` | Builds and audits the data and manifests. |
| `notebooks/02_environment.ipynb` | Plays manifest games through your environment and parser; scripted trace with entropy/EIG; EIG reward on one game; greedy rollout demo. |
| `notebooks/03_baseline_rollouts.ipynb` | Greedy Qwen2.5-1.5B-Instruct baseline on dev games, named vs anonymous. |
| `results/baseline-dev-c16-n50/` | Results and raw records of the 50-game baseline, with a README. |
| `notebooks/README.md` | Run order and conda setup. |
| `docs/DATA_DECISIONS.md` | Data defaults and how to change them. |
| `environment.yml`, `requirements-conda.txt` | Conda env pinned to `uv.lock`. |
| `tests/test_dataset.py`, `tests/test_beliefs.py`, `tests/test_baseline.py` | Tests for all of the above. |

The unconfirmed "masked" name variant was removed; only "named" and "anonymous" remain.
Manifest rows still contain `display_ids`, so the manifests and their hash are unchanged.

## Entropy and EIG (what is recorded)

Deterministic 0/1 answers and a uniform prior mean the belief stays uniform over the
surviving candidates, so:

- `entropy_before` / `entropy_after` = log2(surviving count) before / after the move.
  The same for named and anonymous variants.
- `expected_information_gain` = H(before) − [p_yes·H(yes set) + p_no·H(no set)], computed
  from the candidates left before the question. It is the binary entropy of the split:
  1 bit for an even split, 0 if all candidates agree. It is 0 for guesses, repeated,
  invalid, unsupported and ambiguous actions.
- The realized drop (`entropy_before − entropy_after`) is also available from the same
  record, for comparison with EIG.

Hand check (test): 8 → 4 → 2 → 1 candidates gives 3, 2, 1, 0 bits.

## EIG reward

`R = 1[win] − 0.02 × charged moves + 0.1 × Σ EIG over information-eligible questions`.

- Charged moves and the failure charge are exactly `TaskReward`'s, so the arms differ
  only in the information term.
- Repeated questions (rejected, not information-eligible) and the guess earn no bonus.
- Turn it on in `06_train.ipynb`: `REWARD = "eig"`, `INFORMATION_WEIGHT = 0.1`.
- The values 0.02 and 0.1 now come only from `RunConfig` for `EIGReward`, `summarize()`,
  and notebooks 02 and 02b; the first two have no defaults of their own. The one
  exception is `TaskReward(move_cost=0.02)`: it is Jia Yi's code and existing tests use that
  default, so it is unchanged.
- A short CPU training run with `reward="eig"` completed without errors.

## Greedy rollout

`TransformersPolicy(model, tokenizer, greedy=True)` always takes the most likely token,
so the same model, prompt and game reproduce the same rollout regardless of seed. Stored
log probabilities are the model's own probabilities of the chosen tokens. Use it for
evaluation and baselines only; GRPO's ratios assume sampling.

## Setup (conda + Jupyter)

From the repo root:

```sh
conda env create -f environment.yml
conda activate entropy-guided-grpo
python -m ipykernel install --user --name entropy-guided-grpo --display-name "Python 3.12 (entropy-guided-grpo)"
pytest
jupyter lab
```

Pick the kernel "Python 3.12 (entropy-guided-grpo)". The uv setup in the README still
works and installs the same versions. After `uv.lock` changes, regenerate
`requirements-conda.txt` (command at the top of that file).

Run order: 01_data → 02_environment → 03_baseline_rollouts → 04_controller_baselines → 05_parser_audit → 06_train → 07_evaluation.

## Data decisions (defaults, all reversible)

| Question | Default |
| --- | --- |
| "girl" row (r030, a human) | Kept eligible, so there are 59 profiles as in the abstract. Set `EXCLUDED_ROW_IDS = ("r030",)` in 01 to drop it (58). |
| Two different "frog" profiles | Both kept; they differ in attributes. Named variant shows the second as "frog (2)". |
| 16 vs 32 candidates | Manifests contain both. The baseline uses 16. The pilot still picks the main size. |
| zoo.data provenance | Verified byte-identical to the official UCI `zoo.zip` (sha256 `cddc71c2…f0315`). |
| Earlier YAML bug | The old YAML spec cut the `aquatic` definition at its comma. The JSON spec keeps the full text, so the schema version is `s-4b21942276`. |

Manifests: 59 profiles (16 reserved, 43 ordinary); train 2000 / dev 200 / test 500 per
candidate count, plus 100 eight-candidate reserved games. Every roster is unique across
splits; regeneration is deterministic. `games.jsonl` holds the hidden targets: never put
its rows into a prompt.

## Baseline status

**Predates the rule change above.** These games were played when wrong guesses continued
and repeats were answered. The rerun under the current rules, on the same games and model
revision, is in [results/baseline-dev-c16-n50-onceguess/](../results/baseline-dev-c16-n50-onceguess/):
win rate 0.06 in both variants (3 of 50, about the 1/16 of a blind guess), mean task
reward -0.317, and no questions asked. The model guesses on move 1, mostly `G13`.

`03_baseline_rollouts.ipynb` runs Qwen2.5-1.5B-Instruct greedily through the same
prompt, Q-ID parser, environment and token protocol as training. Metrics: win rate,
charged moves, per-action invalid/unsupported/wrong-guess rates, repeat rate, mean EIG
and realized entropy drop per answered question, final entropy, and mean task/EIG reward.
Raw per-turn and per-game records are saved under `runs/`.

- On Apple MPS, left-padded batches returned NaN logits, so the default device is CPU.
- 03_baseline_rollouts sets its seeds and records the git commit, and whether tracked files had changes,
  in `summary.json`. The saved run below predates this.

**Observations** (50 dev games, 16 candidates, at most 20 moves, CPU float32). Full
numbers, setup, and raw records: [results/baseline-dev-c16-n50/](../results/baseline-dev-c16-n50/).

| Metric | Named | Anonymous |
| --- | --- | --- |
| Win rate | 0.66 (33 of 50) | 0.56 (28 of 50) |
| Mean charged moves | 11.86 | 13.80 |
| Actions | 593 | 690 |
| Wrong guesses | 520 | 283 |
| Invalid actions | 40 | 362 |
| Answered questions | 0 | 17 (in 2 games) |
| Mean task reward | 0.423 | 0.284 |

Paired wins: both 19, named only 14, anonymous only 9, neither 8 (exact McNemar p ≈ 0.40).

**Interpretation**

- Almost all wins came from guessing. Guessing all 16 candidates in turn always wins
  within 20 moves. It takes about 8.5 moves on average if the target's position is random
  and earns about 0.83 task reward, which beats the model.
- Win rate cannot measure question quality until the move limit is below the candidate
  count.
- The EIG numbers rest on only 17 answered questions, so they cannot be used to compare
  the variants.

## Open questions for the team

1. **Training data**: `06_train` still loads `tests/fixtures/animals.json` via
   `game_environment.fixtures.load_games`. Switching it to the Zoo manifests means
   calling `to_game_spec()` on `games.jsonl` rows in `train.py`. Who makes that change?
2. **`legs` questions (resolved by person B, PR #3)**: the old Q-ID language only asked
   "is <column> true?", so `legs` carried no information and 17 of 200 dev games at 16
   candidates stayed tied. Q-IDs now index the question catalog
   (`baselines_sft.catalog`), which asks `legs == k` for each legs value in the data;
   0 of 200 dev games stay tied. `public_prompt` still lists the old Q-numbers until
   person C's prompt change lands, so do not run Q-ID rollouts on Zoo before then.
3. **Action protocol for real LLMs**: the plain-transcript ID protocol has no stop
   sequence, so actions are cut at `max_action_tokens`. Qwen splits digits, so "Q15" is
   3 tokens; a limit below 3 silently turns Q15 into Q1. The baseline uses 3.
4. **Commit manifests?** `data/manifests` (about 8.4 MB) and `data/processed` are not
   committed; 01_data rebuilds them in about a second. `.gitignore` suggests manifests
   should be versioned. Decide together.
5. **Ownership**: rollouts are Person A's part. The edits to `contracts.py`,
   `environment.py`, `rewards.py`, `models.py`, `config.py` and `train.py` above are the
   minimum needed for entropy, EIG and greedy rollouts; please review them in the PR.
6. **The move limit was a confounder**: with wrong guesses continuing, 20 moves ≥ 16
   candidates let brute-force guessing win. The one-guess rule removes that route; the
   move limit itself is unchanged and is still a team decision.
7. **The EIG reward may pay for stalling**: EIG is the expected gain, not the realized
   one, so its sum over a game is not capped at log2(N). A one-versus-rest question at 16
   candidates earns 0.1 × 0.337 ≈ 0.034, more than the 0.02 move cost, so weak questions
   can outscore guessing. Options: use the realized entropy drop (its sum is capped at
   H0 − H_final), lower the weight, or check that the chosen weights rule this out. Team
   decision; the reward formula is not changed.
