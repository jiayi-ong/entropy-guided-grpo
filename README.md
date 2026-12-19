# entropy-guided-grpo

An academic project investigating whether entropy-reduction rewards help a small language model ask informative questions and identify hidden animals more efficiently in Twenty Questions.

A player must find one hidden animal among 16 by asking yes/no questions, in at most 20 moves. The
player is Qwen2.5-1.5B-Instruct, first fine-tuned on games of a greedy algorithm and then trained
with GRPO, a reinforcement learning method that compares several attempts at the same game.

| You want to | Go to |
|---|---|
| see the question, the results and their limits | [What was asked, and what was found](#what-was-asked-and-what-was-found) |
| see how the experiments led to each other | [The experiment tree](#the-experiment-tree) |
| read every run, in order, with its record | [`results/experiments/README.md`](results/experiments/README.md), the central history |
| check the verdicts, or repeat a run | [`docs/REPRODUCING.md`](docs/REPRODUCING.md) |
| read the method: game, rewards, hypotheses, statistics | [`notebooks/experiments/README.md`](notebooks/experiments/README.md) |
| play against the model | [`webapp/README.md`](webapp/README.md) |

## What was asked, and what was found

**The question.** A reward that pays for winning fast already pushes the model to ask good questions.
Does it help to also pay for the *information* each question gives, that is, for how much it shrinks
the list of candidates?

Three versions of the reward (*arms*) were trained and compared. M is the number of moves in a game,
and a lost game counts as 21.
- **Arm B (speed):** 1 for a win, minus a cost c for every move.
- **Arm I (information):** arm B, plus a bonus for the information gained. Earlier gains pay more.
- **Arm U (undiscounted):** the same bonus, but early and late gains pay the same.

**The hypotheses.**
- **H1:** arm I needs at least 10% fewer moves than arm B on unseen test games, while losing at most
  2 points of wins.
- **H2:** arm I learns faster, measured by the area under its learning curve: at least 5% less than
  arm B's (first half), and than arm U's (second half).

**The results.** H1 was tested twice, with two ways of giving credit. *Per-game credit* gives every
move of a game the same credit. *Per-move credit* (called M4) gives each move its own, so that the
bonus reaches the question that earned it. The two tests are reported apart and never pooled.

| Test | Runs | Difference (95% interval) | Bar | Verdict |
|---|---|---|---|---|
| H1, per-move credit ([E15](docs/decision-2026-12-17-main-run.md), the main run) | 4 of arm B, 4 of arm I | arm I saves 0.89 moves (0.63 to 1.16) | 0.82 | supported, just at the bar |
| H1, per-game credit ([E14](docs/findings-2026-12-18-e14-h1-test.md)) | 10 pairs | arm I saves −0.06 moves, so none (−0.32 to 0.21) | 0.85 | no gain as large as 10% |
| H2, first half: I against B (E15) | 4 and 4 | 0.13 (−0.15 to 0.41) | 0.43 | no gain as large as 5% (narrowly) |
| H2, second half: I against U (E15) | 4 and 2 | −0.14 (−0.48 to 0.21) | 0.41 | no gain as large as 5% |

**How far this goes.**
- In E15 it is firm that arm I plays better than arm B. That the gain reaches 10% is not firm: the
  interval also holds smaller gains.
- The gain is not yet traced to information as such. There was no arm with a shuffled bonus, and
  arms I and U moved further from the start model than arm B did.
- Why the two tests of H1 differ was not tested. They differ in the credit rule, but also in seeds,
  GPU types and design.
- Everything holds for one model, one small data set, one setting (c = 0.05, learning rate 2e-5,
  bonus weight 1, 60 updates), and the same 500 test games in both experiments.
- Several choices depart from the project's abstract. The
  [guide's section 7](notebooks/experiments/README.md) lists each one with its reason.

## How the experiments were run

- **One question per notebook.** Each of E1 to E15 opens with a card: the question, predictions in
  numbers, checks that must pass, and a decision rule. All are written before the run, and the run's
  record lists anything changed after seeing data.
- **Cheap probes before expensive ones.** A question went first to saved data on a CPU (E10), then to
  gradients measured on a GPU without training (E11), then to one training run of one arm (E12),
  then to several seeds (E13), and only then to the tests of H1 and H2 (E14, E15).
- **Diagnose before changing anything.** When the learning curve was flat, the next runs measured why,
  before any setting was changed.
- **No setting was chosen by its effect on the comparison being tested,** arm I against arm B. That
  would have tuned the design on the result.
- **Every run is on record,** including those that failed or were not kept. A finding that changed
  later got a dated note, and the original text stayed.

## The experiment tree

Blue boxes set a value of the design, orange boxes look for the cause of a problem, and green boxes
test the hypotheses. Grey boxes were tried and not followed, or planned and not run.

```mermaid
flowchart TD
    subgraph one["Iteration 1 (6 to 8 December): the model must track the candidates itself"]
        direction LR
        E123["<b>E1, E2, E7</b><br/>Memory, rewards, speed<br/><i>The model fits a free T4;<br/>the rewards are correct</i>"]
        E3a["<b>E3</b><br/>Which start?<br/><i>The start ignores the<br/>answers; wins by chance</i>"]
        E4a["<b>E4</b><br/>Is the update correct?<br/><i>Yes, but 80 updates<br/>change nothing</i>"]
        E56a["<b>E5, E6</b><br/>Do the arms differ?<br/><i>No arm plays better;<br/>the curve is flat</i>"]
        E123 --> E3a --> E4a --> E56a
    end
    subgraph two["Iteration 2 (8 to 13 December): with the candidate hint"]
        direction LR
        E3b["<b>E3</b><br/>The new start<br/><i>Wins 124 of 128 games,<br/>but wastes questions</i>"]
        E4b["<b>E4</b><br/>Audit again<br/><i>Most groups win every game,<br/>so few carry a signal</i>"]
        E5b["<b>E5</b><br/>The arms again<br/><i>No evidence that the bonus<br/>steers the questions</i>"]
        E6b["<b>E6</b><br/>How long a run?<br/><i>Flat again, then<br/>out of memory</i>"]
        E3b --> E4b --> E5b --> E6b
    end
    subgraph three["Iteration 3 (13 to 18 December): memory, and why nothing is learned"]
        direction LR
        E1c["<b>E1</b><br/>Which batch fits?<br/><i>2 games at a time</i>"]
        E4c["<b>E4</b><br/>How clear is the signal?<br/><i>Two updates agree<br/>only about 13%</i>"]
        E1011["<b>E10, E11</b><br/>Can a cheap change help?<br/><i>None reaches the target</i>"]
        E12["<b>E12</b><br/>Does arm B ever learn?<br/><i>Only at move cost 0.05<br/>and learning rate 2e-5</i>"]
        E13["<b>E13</b><br/>And over several seeds?<br/><i>Seeds differ as much as<br/>the effects sought</i>"]
        E1c --> E4c --> E1011 --> E12 --> E13
    end
    HINT["<b>Decision (8 December)</b><br/>Show the candidates still possible"]
    TEAM["<b>Team decision (17 December)</b><br/>Which tests fit the time left?"]
    E14["<b>E14, per-game credit</b><br/>A search finds no better setting<br/>H1: no gain as large as 10%"]
    E15["<b>E15, per-move credit, the main run</b><br/>H1: supported, just at the bar<br/>H2: no gain as large as 5%"]
    SIDE1["<b>Tried, not followed</b><br/>E5 at learning rate 1e-4<br/>Offline preference training (DPO)"]
    SIDE3["<b>Planned, not run</b><br/>Training on groups with a win and a loss<br/>E8: how many seeds?"]

    one --> HINT --> two --> three --> TEAM
    one -.-> SIDE1
    three -.-> SIDE3
    TEAM --> E14
    TEAM --> E15

    classDef design fill:#dbeafe,stroke:#1d4ed8,color:#111827
    classDef diagnose fill:#ffedd5,stroke:#c2410c,color:#111827
    classDef test fill:#dcfce7,stroke:#15803d,color:#111827
    classDef aside fill:#f3f4f6,stroke:#6b7280,color:#374151,stroke-dasharray:4 3
    class E123,E3a,HINT,E3b,E1c,TEAM design
    class E4a,E56a,E4b,E5b,E6b,E4c,E1011,E12,E13 diagnose
    class E14,E15 test
    class SIDE1,SIDE3 aside
```

E14 and E15 also belong to iteration 3. The [central history](results/experiments/README.md)
gives every run behind a box. The number E9 is not
used; the [guide](notebooks/experiments/README.md) explains the numbering.

## Repository structure

| Path | Main purpose |
|---|---|
| `results/experiments/` | **The project's main record:** the central history, and one folder per kept run, grouped by iteration. |
| `notebooks/experiments/` | **The experiment notebooks E1 to E15,** and the guide to their method, settings and statistics. |
| `configs/experiments/` | The shared settings of the pilots (`shared.json`) and E14's search settings (`search.json`). |
| `docs/` | Decisions and findings reports, the contracts between components, and [`REPRODUCING.md`](docs/REPRODUCING.md). |
| `src/game_environment/` | Dataset preparation, game rules, candidate filtering, and game-state tracking. |
| `src/parser/` | Map a question to a checked attribute test; handle ambiguity and parsing failures. |
| `src/reward_design/` | The reward of each arm, split into named terms. |
| `src/baselines_sft/` | The scripted players, their demonstrations, and the fine-tuning of the start model. |
| `src/rl_pipeline/` | Rollouts, the GRPO trainer, credit rules, checkpoints, probes, evaluation and measurements. |
| `src/experiment_design/` | E14's automatic search: its settings, its model, its rules and its sessions. |
| `src/statistical_analysis/` | Intervals, verdict rules, power, and the signal measures. |
| `src/visualization/` | Plots, and browsers for saved games. |
| `src/integration/` | Run folders, files with checksums, queues of runs, and the shared Drive folder. |
| `notebooks/` | Data, environment, baselines and parser notebooks, in order 01 to 05, and 08 for the web game (`notebooks/README.md`). |
| `results/` (other folders) | Baseline, controller, prompt-format and parser-audit runs, and the web game's replays. |
| `data/` | Raw Zoo data with its provenance, and the parser audit's guide and questions. `01_data` writes the processed tables and game manifests here. |
| `webapp/` | The web game: a person plays the same game as the model or the greedy algorithm. |
| `tests/` | The pytest suite that CI runs. |
| `.env.example` | Template for the local `.env` file that holds the parser's API key. |

Each folder under `src/` has a `CHECKLIST.md`, the planning notes from the start of the project.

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
02_environment, 03_baseline_rollouts, 04_controller_baselines, 05_parser_audit.
notebooks/README.md says what each one needs. 05 calls the parser API, so first put
your key in a `.env` file (copy `.env.example`).

The experiments are in notebooks/experiments. Most need a GPU and run on Colab, where the
first cell installs the project. docs/REPRODUCING.md says how to repeat a past run, and
notebooks/experiments/README.md how to run a new one. Notebook cells import supporting
Python functions.


## Components and their responsibilities

Every component below is implemented, covered by the test suite, and used by a notebook,
except where "Not validated" at the end says otherwise. The boundaries between components are fixed in
docs/CONTRACTS.md; read it before changing shared behavior.

One game passes through the components like this. The rollout driver shows the policy
the public prompt. The policy writes an action. The parser turns that text into a
question or a guess. The environment answers, removes candidates, and records entropy
and EIG. When the game ends, a reward scorer turns the whole game into one number. In
training, a credit rule then says how much of it each move receives.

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
- `SpeedReward` (arm B) and `InformationReward` (arms I and U): the rewards of the
  experiments. The bonus pays the *realized* drop in entropy, scaled so that a game can
  earn at most the bonus weight. `SuccessReward` (arm T) pays for winning only, and
  `shuffle_information` (arm S) permutes the bonus among the games of a group.
- Why the experiments do not use `EIGReward`: it pays the expected gain, whose sum over a
  game has no cap, so a game that stalls and loses can score more than a win. E2 found
  this (results/experiments/README.md, section 5).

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
  for evaluation. Its cached policy reads only the new tokens of each turn.
- Run by `03_baseline_rollouts`, and by every experiment that plays games.

### Start model (`src/baselines_sft/demos.py`, `sft.py`)

- Writes the scripted players' games as demonstrations, and fine-tunes the model on them.
  Only the player's own actions count in the loss.
- The start of every training run is the adapter that E3 made in iteration 2.

### Training (`src/rl_pipeline/train.py`, `trainer.py`, `config.py`, `advantages.py`)

- Trains a LoRA adapter with TRL's GRPO on whole games, played by the rollout driver.
- `RunConfig.credit` chooses the credit rule: `per_game` gives each move the game's
  advantage, and `state_value` (M4) gives each move its own.
- Saves checkpoints and resumes from them. E4 checked the update against hand
  calculations, on a T4 with the real model.
- `probes.py` and `evaluation.py` measure a policy before, during and after training.
  `gradients.py` records gradients for the signal checks (E4, E11), and `measure.py` time
  and memory.
- `search_run.py` is E14's training run, which saves every 10 updates.

### Statistics (`src/statistical_analysis/`)

- `paired_arms.py` holds E14's verdict rule and `main_run.py` E15's.
  tests/test_recorded_verdicts.py applies both to the committed results.
- `gradient_signal.py` measures how far two independent updates agree.
- `bootstrap.py`, `power.py`, `forecast.py` and the others hold the intervals, the power
  simulation and the forecasts of single experiments.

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

### Not validated

- **Several GPUs at once.** Training on more than one GPU is implemented but was never run.
- **The API parser.** It failed its accuracy gate, so every model run used the ID parser.
- **E8's notebook** (seeds and power) passes its smoke test but was never run in full.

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

A run that was saved with a KL weight above 0 used to resume from its first weights. This was
fixed on 2026-12-18, with a test. No recorded run resumed that way.

The default reward is FixtureReward, which deliberately provides action-dependent
variation even for invalid output; never report it as an entropy experiment.
The experiments pass their own rewards (arms B, I and U). All failed games can have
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

Training on one GPU is validated by the experiments: E12 to E15 trained 54 runs to update
60 on T4s and an L4, and five of them, in E14, were continued after a lost session.
Distributed GPU training and Hub uploads are implemented but not validated.