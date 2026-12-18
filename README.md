# entropy-guided-grpo

An academic project investigating whether entropy-reduction rewards help a small language model ask informative questions and identify hidden animals more efficiently in Twenty Questions.

## Current state

The data, the game, the question language, the reward scorers and the baselines are
implemented and tested. Training is a working slice that has been checked on CPU only.

- **Data and game.** The UCI Zoo table is audited into animal profiles and split into
  train, dev, test and reserved games with leakage checks. The environment plays the
  game and records the entropy and expected information gain (EIG) of every move.
- **Baselines.** Greedy runs of the untrained Qwen2.5-1.5B-Instruct on 50 dev games,
  and random and greedy-EIG controller baselines, are saved under `results/`.
- **Training.** A multi-turn GRPO slice runs end to end. The local smoke run uses a real
  two-layer Transformer, ordinary LoRA, a deterministic 32-animal fixture game, the ID
  parser and an artificial fixture reward. It downloads no pretrained weights and makes
  no API calls. It checks integration and gradients, not reasoning quality. It has not
  been run on a GPU or with a real model.
- **Not started.** SFT, scientific evaluation and statistical analysis.

[Components and their responsibilities](#components-and-their-responsibilities)
describes what each implemented part does.

## Repository structure

The repository is organized by work area. Each folder under `src/` has a `CHECKLIST.md`
with its planned work. The table gives each folder's planned purpose;
[Components and their responsibilities](#components-and-their-responsibilities)
describes what is implemented now.

| Path | Main purpose |
|---|---|
| `README.md` | Project overview, approach, and current status. |
| `.gitignore` | Exclude local environments, caches, logs, and generated artifacts from Git. |
| `src/game_environment/` | Dataset preparation, game rules, candidate filtering, and game-state tracking. |
| `src/parser/` | Map natural-language questions to validated attribute tests; handle ambiguity and parsing failures. |
| `src/reward_design/` | Define terminal rewards, action costs, entropy bonuses, and reward ablations. |
| `src/baselines_sft/` | Build controller baselines, generate demonstrations, and establish the SFT starting policy. |
| `src/rl_pipeline/` | Connect the policy, parser, and environment; configure training, rollouts, checkpoints, and compute. |
| `src/experiment_design/` | Specify experiment conditions, evaluation datasets, metrics, and comparison rules. |
| `src/statistical_analysis/` | Estimate improvements, confidence intervals, sample-size needs, and statistical uncertainty. |
| `src/visualization/` | Plot learning curves, entropy reduction, performance comparisons, errors, and resource use. |
| `src/integration/` | Define shared interfaces, verify end-to-end behavior, and maintain reproducibility and basic CI. |
| `notebooks/` | Runnable steps, in order 01 to 07 (see `notebooks/README.md`). Logic stays in `src/`. |
| `configs/` | Dataset specifications, such as `configs/datasets/uci_zoo.json`. |
| `data/` | Raw Zoo data with its provenance, and the parser audit guide and examples. `01_data` writes the processed tables and game manifests here. |
| `results/` | Saved baseline and parser-audit runs with their raw records. |
| `docs/` | Shared contracts, decisions, the validation record and hand-off notes. |
| `tests/` | The pytest suite that CI runs. |
| `.env.example` | Template for the local `.env` file that holds the parser's API key. |


## First run on macOS, Windows, or Linux

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). Open a
terminal at this directory. These commands work in PowerShell and Unix shells;
no manual virtual-environment activation is needed.

```sh
uv sync --locked --extra cpu --group dev
uv run --locked --extra cpu ruff check .
uv run --locked --extra cpu ruff format --check .
uv run --locked --extra cpu mypy
uv run --locked --extra cpu pytest
uv run --locked --extra cpu python -m rl_pipeline.train --output-dir runs/smoke
```

Use Python 3.12 or 3.13 (Colab runs 3.13). Direct dependencies and the complete resolution are pinned in
pyproject.toml and uv.lock. The CPU extra uses the ordinary macOS Torch wheel on
Apple Silicon. CUDA training is intended for Linux hosts such as Colab/Kaggle;
local development does not require CUDA or MPS.

The locked native macOS training environment targets Apple Silicon. An Intel
Mac can use a Linux environment or the hosted training runtime for Torch work.

CI runs the same CPU checks on Linux, Windows, and macOS. The first dependency
installation takes longer than later cached runs. Remove extra operating systems
from the workflow if your private-repository allowance is tight.


## Notebook orchestration

```sh
uv sync --locked --extra cpu --group dev --group notebook
uv run --locked --extra cpu python -m ipykernel install --user --name entropy-guided-grpo
```

Choose that kernel in your notebook editor. Run the notebooks in order: 01_data,
02_environment, 03_baseline_rollouts, 04_controller_baselines, 05_parser_audit,
06_train, 07_evaluation. notebooks/README.md says what each one needs. 05 calls the
parser API, so first put your key in a `.env` file (copy `.env.example`).
For hosted notebooks, follow docs/NOTEBOOK_RUNTIME_AND_RESUME.md to install into
the active kernel and configure durable saves. Training settings are exposed in
the notebook. Notebook cells import supporting Python functions.


## Components and their responsibilities

A component is listed as mature when it is implemented, covered by the test suite, and
already used by a notebook. The boundaries between components are fixed in
docs/CONTRACTS.md; read it before changing shared behavior.

One game passes through the components like this. The rollout driver shows the policy
the public prompt. The policy writes an action. The parser turns that text into a
question or a guess. The environment answers, removes candidates, and records entropy
and EIG. When the game ends, a reward scorer turns the whole game into one number.

### Shared records (`src/contracts.py`)

- Defines the plain records that components pass to each other: the game (`GameSpec`),
  what the player may see (`Observation`), an action (`Action`, `Predicate`), a parse
  result (`ParseResult`, `ParseAttempt`), the private evidence of one move
  (`Transition`), one complete game (`Trajectory`) and a reward (`RewardBreakdown`).
- Keeps public and private information in separate records, so the target and the
  surviving candidates never reach the player or the parser.

### Data and game manifests (`src/game_environment/dataset.py`, `profiles.py`, `manifests.py`)

- Loads the UCI Zoo table (spec in `configs/datasets/uci_zoo.json`) and infers its schema.
- Groups animals with identical attributes into profiles. Each profile is shown by its
  animal name in the named variant, and by a letter label in the anonymous variant.
- Builds the train, dev, test and reserved game manifests and checks them for leakage:
  no roster appears in two splits. Rebuilding gives the same manifests.
- Converts a manifest row into a `GameSpec`. Manifest rows hold the hidden target, so
  they must never be rendered into a prompt.
- `fixtures.py` loads the small 32-animal fixture used by CI and the smoke run.
- Run by `01_data`. Data choices are recorded in docs/DATA_DECISIONS.md.

### Game environment (`src/game_environment/environment.py`, `beliefs.py`)

- The only component that answers questions and removes candidates.
- Enforces the rules. Each question may be asked once, and a negated question counts as
  a repeat. One guess of a listed candidate ends the game. Running out of moves loses.
- Records, for every move, the entropy before and after (log2 of the number of
  candidates left) and the question's expected information gain.
- Does not score rewards or build prompts.
- Checked by `02_environment`.

### Question catalog (`src/baselines_sft/catalog.py`)

- Defines the fixed question language: one "is it true?" question per yes/no attribute,
  plus "legs = k" for each number of legs in the data (21 questions for Zoo). A Q-number
  is a position in this list.
- Rewrites negative wording into one canonical form, so "Can it not fly?" and "Can it
  fly?" are the same question.
- Shared by the prompt, both parsers and the controllers.

### Parsers (`src/parser/`)

- Turn the policy's text into an action. When there is no action, they return an
  explicit status instead: invalid, unsupported, ambiguous or failed.
- `QuestionIDParser` (`deterministic.py`) reads `Q<n>` and `G<n>` IDs locally. All saved
  model runs so far used it.
- `ApiQuestionParser` (`api.py`) maps a free-form yes/no question onto the catalog
  through the Anthropic Messages API. It validates the reply, retries within limits,
  caches results and records every API attempt. Its first live run, the dev audit in
  `results/parser-audit-dev/`, failed gate G1 with 65% accuracy (05 explains why). The
  intended model is Claude Haiku 5.5. It sends no temperature, because Claude 4.7 and
  later models reject one, and turns thinking off so the short JSON reply fits the
  192-token limit. Models whose thinking cannot be turned off, such as Claude Opus 5.5,
  reject the request. A reply cut off at the limit or declined by the model is recorded
  under its own error code and not retried.
- `audit.py` loads human-labelled questions and scores the API parser against them for
  gate G1. Run by `05_parser_audit`, which reads the API key from `.env`.
- Parser decisions are recorded in docs/PERSON_B_DECISIONS.md.

### Reward scorers (`src/reward_design/rewards.py`)

- Turn one complete game into one reward, split into named terms. They read the
  environment's records and never change them.
- `TaskReward`: 1 for a win, minus a move cost for each charged move. A lost game is
  charged the full move limit, so an early wrong guess is never cheaper than using
  every move.
- `EIGReward`: `TaskReward` plus a weight times the summed EIG of the questions that can
  carry information. The two scorers differ only in this term.
- `FixtureReward`: artificial variation for testing that GRPO updates the model. Never
  report it as an experiment.
- Open question: the EIG term may reward stalling. EIG is the expected gain, not the
  realized one, so its sum over a game is not capped at log2 of the candidate count. At
  16 candidates, a question that splits off one candidate earns 0.1 × 0.337 ≈ 0.034,
  more than the 0.02 move cost, so weak questions can outscore guessing. Options are the
  realized entropy drop, a lower weight, or weights checked to rule this out.

### Controller baselines (`src/baselines_sft/controllers.py`)

- `RandomController` asks a random unasked catalog question. `GreedyController` asks the
  question with the highest EIG. Both play the same environment and share one guessing
  rule, so only the choice of question differs.
- They give the model two reference points: random questioning and greedy
  information-seeking.
- Run by `04_controller_baselines`. Results are in `results/controller-baselines-dev/`.

### Rollouts and baseline runs (`src/rl_pipeline/rollout.py`, `baseline.py`, `models.py`)

- `public_prompt` builds what the model sees: the rules, the question catalog (or, in
  free-form mode, the attribute definitions) and the public table. It never includes
  the target or the surviving candidates.
- `play_games` plays a batch of games turn by turn. Training and evaluation share it and
  its token protocol: only the model's own generated tokens count for training; the
  prompt and the environment's feedback are masked.
- `run_rollouts` plays an untrained model on manifest games and saves the raw per-turn
  and per-game records. `summarize` computes the metrics and names each denominator.
- `models.py` loads policies for training and for inference, and offers greedy decoding
  for evaluation.
- Run by `03_baseline_rollouts`.

### Run records and checkpoints (`src/integration/artifacts.py`)

- Writes each JSON file whole, through a temporary file, so readers never see a
  half-written one. Appends events to one log file per worker.
- Writes, verifies (by checksum) and finds complete checkpoints, and copies runs to
  durable storage.

### Inspection tools (`src/visualization/`)

- Rebuild per-move and per-game tables from saved runs. Each game is replayed through
  the real environment, and the replay must match the logged moves.
- Charts, interactive browsers, and static views that need no widgets, for games and
  parser results. Used by notebooks 02 to 05.
- New. The game views have run on the saved baseline and controller runs, and the
  parser-audit views on the dev audit in `results/parser-audit-dev/`.

### Not yet mature

- **Training** (`src/rl_pipeline/trainer.py`, `train.py`, `config.py`): runs end to end
  and can load Zoo games, but has been validated only on CPU with the tiny fixture
  model. Those checks covered loss masks, log-probability alignment, gradient
  accumulation and crash recovery. GPU, multi-GPU and real-model runs are not validated.
- **SFT**: no demonstrations and no trainer yet.
- **Evaluation** (`notebooks/07_evaluation.ipynb`): loading works; the evaluation
  sections are still empty.
- **Experiment design and statistical analysis**: checklists only.

By design there is no environment service and no registry of components.


## Outputs and limits

Runs contain metadata, a private game manifest, turn events, complete trajectories,
recoverable token batches, metrics, TensorBoard events, native checkpoints, and a
final adapter. See docs/NOTEBOOK_RUNTIME_AND_RESUME.md.

```sh
uv run --locked --extra cpu tensorboard --logdir runs
uv run --locked --extra cpu python -m rl_pipeline.train --output-dir runs/smoke --resume
```

Resume uses the same planned total steps. A completed two-step run has no further
work; use a longer planned run to test interruption. Resume refuses incompatible
settings, data, code, dependencies, or worker count. Use a new directory for a
different experiment.

The default reward is FixtureReward, which deliberately provides action-dependent
variation even for invalid output; never report it as an entropy experiment.
TaskReward implements the success/full-failure-charge objective, and EIGReward adds
the information term (`REWARD = "eig"` in 06_train). All failed games can have
identical returns, which TRL logs explicitly.

DDP and gradient accumulation are supported. The initial implementation allows
one optimization pass per fresh generation batch, temperature sampling without
top-k/top-p truncation, and ordinary Transformers generation. These limits keep
recovery and log-probability alignment inspectable. Unsupported settings raise
validation errors instead of being silently ignored.

The tiny vocabulary and model are fixtures. Configure a real initialization,
appropriate LoRA targets, longer action/context limits, representative data, and
an API parser when needed before estimating full compute. A merged SFT checkpoint
can be the initialization; disabling the new RL adapter gives its fixed reference.

Distributed GPU training, GPU crash recovery, live parser requests and Hub uploads are
implemented but not yet validated.