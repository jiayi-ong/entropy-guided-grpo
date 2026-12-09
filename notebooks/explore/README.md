# Exploratory notebooks E1–E9

These nine notebooks run before the main GRPO runs. Each one answers one question whose
answer sets part of the main-run design or configuration. Each runs in 1–1.5 hours or less
on a free Colab or Kaggle T4 (E2 runs on any CPU), writes its raw rows and a decision
record, and proposes values for `configs/explore/shared.json`.

This README holds the context all nine share: the project, the game, how play is measured,
how the policy is trained, the five reward arms (T, B, I, U, S), and why each notebook
exists. The second half is the practical guide: run order, run length, running a notebook,
sharing results and recording a decision.

**Contents.** [The project](#1-the-project) ·
[The game](#2-the-game) ·
[Measuring play](#3-measuring-play) ·
[Training the policy](#4-training-the-policy) ·
[The reward arms](#5-the-reward-arms-t-b-i-u-and-s) ·
[Hypotheses](#6-hypotheses-for-the-main-runs) ·
[Where we depart from the abstract](#7-where-the-design-departs-from-the-abstract) ·
[Why these notebooks](#8-what-the-notebooks-must-settle) ·
[What each decides](#9-what-each-notebook-decides) ·
[How a notebook is built](#10-how-every-notebook-is-built) ·
[Run length](#run-length) · [Running a notebook](#running-a-notebook) ·
[The shared Drive folder](#the-shared-drive-folder) ·
[Recording a decision](#recording-a-decision) · [Glossary](#glossary) ·
[References](#references)

## 1. The project

Assistants often need to ask useful questions before they decide. The project studies this
skill in a Twenty Questions game: a small language model must identify a hidden animal
within 20 moves by asking yes/no questions about a table of candidates. The model is
trained with Group Relative Policy Optimization (GRPO), a reinforcement-learning method that
compares several plays of the same game with each other.

**Research question** (sharpened from the abstract; section 5.2 says why). Does a reward
for reducing uncertainty early (an *information bonus*) make the model deduce more
efficiently on games it has not seen, compared with a reward that already pays for winning
quickly?

The project abstract (November 2026) states two hypotheses, against a reward that pays only
for winning:
- **H1.** The information bonus lowers failure-penalized moves (M, section 3) by at least
  10%, and success within 20 moves drops by no more than 2 percentage points.
- **H2.** The bonus also lowers the area under the learning curve, and discounting (paying
  more for information gained early) beats an undiscounted bonus.

Section 6 says how the main runs test them.

**What the exploratory notebooks are for.** Before the main runs, many settings are unknown
(model size on a T4, the move cost, the warm start, reward normalization, run length, seeds)
and several assumptions are untested (that the reward has no exploit, that RL has room to
improve, that the rollout code is exact). Each notebook settles one of these with saved
raw data, a prediction written before the run, and a decision rule written before the run.
A notebook is a pilot: its results set the design, but they are **not effect estimates**,
and none of them may be reported as evidence for H1 or H2.

## 2. The game

**Data.** The UCI Zoo table has 101 animals and 16 attributes (15 yes/no attributes and the
number of legs). Animals with identical attributes are merged into one *profile*; 59
profiles remain. 16 profiles are kept aside for a later unseen-animal test. From the rest,
games are sampled with uniform targets: 2,000 train, 200 dev and 500 test games at 16
candidates. No complete roster appears in two splits. The notebooks use the *named* variant
(real animal names); an anonymous variant replaces names with letters. Data choices are in
`docs/DATA_DECISIONS.md`.

**One game.**
- The model sees a public table of 16 candidates (`G0` to `G15`, each with its name and
  attributes) and a hidden target. It has 20 moves.
- `Q<n>` asks question n from a fixed catalog of 21 questions: one "is it true?" question
  per yes/no attribute, plus "legs = k" for each number of legs in the data. The
  environment answers yes or no.
- Each question may be asked once. A repeat (including a negated form of the same question)
  uses a move and gets no answer.
- `G<n>` is the one guess. A correct guess wins, a wrong guess loses; either ends the game.
  Running out of moves loses.
- Anything else is an invalid action: it uses a move and gets the feedback "invalid".

**Questions are IDs, not free text.** The abstract plans free-form questions, mapped onto
the attributes by a separate parser model, and requires 95% parsing accuracy. The parser
reached 65% on the dev audit (`results/parser-audit-dev/`), so the notebooks use the
abstract's own fallback: predefined question IDs, read by `QuestionIDParser`. The free-form
mode is out of scope here.

**What the model sees** (`chat-transcript-v2`). Every notebook that uses the model plays
games as chats. The prompt is built with the tokenizer's chat template and our own system
message; it holds the rules, the question catalog and the candidate table. Each action ends
with the end-of-turn token `<|im_end|>`, and the environment's feedback ("Environment: yes.
Moves remaining: 19.") comes back as a user turn. The model never sees the target, the
candidates still possible, or any entropy. The plain-text prompt used earlier made the
untrained model write table rows instead of actions; with the chat format, 99–100% of its
actions are valid (`docs/findings-2026-12-06-policy-context.md`).

**Token limits.** `shared.json` sets 4 action tokens, 560 completion tokens and 1,640
context tokens. `check_token_limits` measured the longest possible 16-candidate game at 546
completion and 1,621 context tokens, so no game is cut short. 32 candidates would need a
context of about 2,351 tokens. Training and evaluation play with
`CachedTransformersPolicy`, which keeps each game's KV cache from move to move, so every
token is read once.

**Entropy and information.** Answers are exact and every candidate starts equally likely,
so the uncertainty after some answers is

$$H = \log_2 |C| \text{ bits},$$

where C is the set of candidates still consistent with the answers. A question's
*realized* information is the drop ΔH = H before − H after. Its *expected information gain*
(EIG) is the drop expected before the answer is known. A game of 16 candidates starts at
H0 = log2 16 = 4 bits. A yes/no answer gains at most 1 bit, and only when the question
splits the candidates exactly in half. A player who guesses only when sure therefore needs
at least 4 questions on average, plus the guess: **5 moves is the floor**.

## 3. Measuring play

- **M, failure-penalized moves** (primary metric; lower is better): the moves used in a
  win, and 21 (max_moves + 1) for a loss. A loss therefore always costs more than the
  slowest win.
- **success@k**: the share of games won within k moves (k = 5, 8, 12, 20).
- **Protocol rates**: the shares of invalid and repeated actions.
- **Probe metrics** (`rl_pipeline.probes`). A *probe state* is a fixed dev-game position.
  At each one, the policy's exact probability p(a) of every legal action is computed from
  its logits, without sampling:
  - probe EIG = Σ_a p(a) · EIG(a), with EIG 0 for guesses;
  - question mass = the total probability on questions;
  - conditional probe EIG = probe EIG / question mass (how good its questions are);
  - regret = the best question's EIG − conditional probe EIG;
  - action entropy, and invalid mass = 1 − Σ_a p(a).

  E3 builds 128 probe states once: half from greedy-controller games and half from
  random-controller games, after 0 to 4 answered questions. The probe has no sampling noise,
  so it shows the direction of learning long before success or M can. Its limit: the
  states come from controller games, not from the policy's own play.
- **Numbers to watch** (`rl_pipeline.evaluation.play_behavior`), from the findings report:
  - question share: questions among valid actions (the untrained model guesses at once);
  - guess fit: the share of guesses still possible given the answers received, against the
    share expected for a random guess (does the model use the answers?);
  - first-rows gap: the share of guesses in rows G0–G4 minus the share of targets there
    (does the model favor the top of the table?).

**Reference points** (dev games, 16 candidates; `results/controller-baselines-dev/`):

| Player | Mean M | success@5 | success@20 |
|---|---|---|---|
| Perfect splitting (theory) | 5 | — | 1.00 |
| Greedy controller (asks the highest-EIG question) | 5.03 | 0.94 | 1.00 |
| Random controller (asks a random unasked question) | 10.68 | 0.13 | 0.98 |

Both controllers guess only when one candidate remains. The untrained model has no row
yet: E3 measures it in the chat format. The findings report shows that it plays valid
actions but guesses on its first move, ignores the answers, and favors the first rows of
the table.

## 4. Training the policy

- **Model.** Qwen2.5-1.5B-Instruct (Qwen2.5-0.5B-Instruct as the fallback), in fp16 on a
  T4, with a LoRA adapter (rank 8, α = 16) on every linear projection. E1 decides whether it
  fits.
- **Warm start.** Supervised fine-tuning (SFT) on controller games written in the chat
  transcript. E3 chooses between greedy and random demonstrations. Every arm starts from
  the same checkpoint.
- **GRPO.** For each training game, the policy plays G = 4 complete games (a *group*),
  sampled at temperature 1. Each game earns one *return* R; there is no per-move reward.
  Each game's advantage compares it with its own group:

  $$A_i = \frac{R_i - \text{mean}(R_\text{group})}{\text{std}(R_\text{group}) + 10^{-4}}$$

  The update raises the probability of the actions in games with A > 0 and lowers it for
  A < 0. A group whose returns are all equal gives no signal at all; the share of groups
  that do (*informative groups*) is a recurring measurement.
- **Only the policy's own tokens are trained.** The environment's feedback turns are in the
  context but masked out of the loss.
- **A KL penalty** (β = 0.04) keeps the policy near the warm start; TRL copies the starting
  adapter into a frozen reference adapter.
- **Code.** TRL 0.29's GRPO trainer, through `rl_pipeline.trainer.GameGRPOTrainer`. Games
  are played by `rl_pipeline.rollout.play_games`. The notebooks and the main runs use the
  same functions.

The values in `shared.json` (learning rate 2e-5, β = 0.04, clip ε = 0.2, G = 4, per-group
scaling, `grpo` loss) are starting values. E4 decides the group size, the scaling, the loss
type, β and the learning rate.

## 5. The reward arms T, B, I, U and S

An *arm* is one reward design. All arms share everything else (section 5.3), so a
difference between them is caused by the reward.

### 5.1 The five returns

| Arm | Return for one complete game | Role | Planned seeds |
|---|---|---|---|
| **B**: speed baseline | 1[win] − c·M | the reference | 3 |
| **I**: information | B + λ Σ_t δ^(t−1) ΔH_t / H0 | I − B tests H1 | 3 |
| **U**: undiscounted | B + λ Σ_t ΔH_t / H0 (δ = 1) | I − U tests H2 (timing) | 2 |
| **S**: shuffled | B + I's information term, shuffled among the G games of each group | I − S: does the information *content* matter, or only the extra reward variation? | 2 |
| **T**: success only | 1[win] | the abstract's terminal-only arm, kept as a reference | 1–2 |

- **c** is the move cost, set by E2 from the grid 0.005, 0.01, 0.02 and 0.04.
- **λ = 0.2** and **δ = 0.95** come from the abstract; E2 confirms them.
- **t** is the actual move number, so wasted moves still delay later bonuses.
- **ΔH_t** is the realized drop in bits. It counts only questions that can carry
  information: guesses, repeats and invalid actions earn 0.
- Dividing by H0 bounds the bonus: the drops of one game add up to at most H0, so the bonus
  is at most λ.
- The scorers are in `src/reward_design/rewards.py` (`SuccessReward`, `SpeedReward`,
  `InformationReward`, `shuffle_information`). Each returns the same three terms (success,
  move cost, information), so arms line up in tables.
- About 12 runs in total. If compute runs short, drop T first, then U, then S; B and I keep
  3 seeds. E9 settles the final count.

### 5.2 Why these arms

**Why B, not T, is the reference.** The abstract compares a success-only reward with the
information reward. Three facts make that comparison uninformative here:
- A success-only return never prefers 5 moves to 15.
- Winning is easy: the greedy controller wins every dev game within 8 moves, and even the
  random one wins 98% within 20.
- Once the policy wins about 95% of games, 0.95⁴ ≈ 81% of groups of 4 are all wins. Their
  returns are equal, so they give no signal.

Any reward that adds time pressure would beat T, and that says nothing about information.
The sharpened question is therefore: **does an information bonus help beyond a reward that
already pays for speed?** That is I against B.

**Why U.** Discounting pays more for information gained early. U pays for the same total
information regardless of when it came. I − U isolates the timing (H2).

**Why S.** Shao et al. (2025, "Spurious Rewards") found that Qwen2.5 models improved under
random rewards, through an effect of GRPO's clipping. Arm I adds reward variation as well
as information, so an improvement of I over B could come from the variation alone. S keeps
exactly I's information values but shuffles them among the games of each group, which
breaks their link to the game that earned them. The shuffle is a uniform permutation, so
after GRPO subtracts the group mean, a game's shuffled term says nothing about its own play.

**Known risks of the bonus**, each checked by a notebook:
- *Urgency confound* (E2): among wins, a discounted bonus is larger for faster games, so it
  may mostly repeat B's speed signal.
- *Stalling* (E2): a bonus that pays for every question could pay a policy to keep asking
  weak questions. The realized, normalized bonus is bounded by λ; the old expected-gain sum
  is not, and E2 tests whether a stalling game can beat a win under it.
- *Exploits* (E5): the reward rising while play gets worse (more invalid or repeated
  actions, or more moves).

### 5.3 What is held equal across arms

The SFT start, the training games and their order, the sampling seed for each seed index,
the number of updates, the reward normalization, decoding, the parser and the evaluation
games. Each training seed fixes the LoRA initialization, the rollout sampling and the game
order; the B and I runs with the same seed form a pair.

**Equal updates, not equal tokens.** The abstract compares arms at equal rollout-token
budgets. Under a token budget, an arm that finishes games faster sees more games and gets
more updates, which mixes efficiency with the amount of training. The main runs therefore
compare arms after the same number of updates, and report tokens and GPU time alongside.

## 6. Hypotheses for the main runs

- **H1** (I against B): M on the test games falls by at least 10%, and success@20 falls by
  no more than 2 percentage points. The abstract's comparator is the success-only reward
  (T); section 5.2 explains why B replaces it.
- **H2**: the bonus lowers the area under the learning curve, and the discounted bonus (I)
  gives lower M than the undiscounted one (U).
- **Control** (I against S): if S matches I, the gain comes from reward variation, not from
  information.

The primary result is the paired difference in M between arms on fixed test games, shown
for each seed on its own and with an interval over seeds. With 3 seeds, the variation
between seeds dominates. A percentile bootstrap over 3 seeds is too narrow, and a sign-flip
test cannot reach p < 0.05 (its smallest two-sided p is 2/2³ = 0.25). E9 measures the seed
variance and chooses the interval method and the number of seeds.

## 7. Where the design departs from the abstract

The abstract is final; its experiment design was sharpened where a rigorous comparison
needed it.

| The abstract | The notebooks and main runs | Why |
|---|---|---|
| Free-form questions mapped by a parser model | Predefined question IDs | The parser reached 65% against the required 95%; IDs are the abstract's fallback. |
| Two arms (λ = 0 against 0.2) and an undiscounted ablation | Five arms with B as the reference | See section 5.2. |
| R = 1[win] + λ Σ_t 0.95^(t−1) ΔH_t / H0 | I = B + the same bonus | The move cost makes speed part of every arm, so the bonus is tested beyond speed. |
| Equal rollout-token budgets | Equal numbers of updates | Section 5.3. |
| QLoRA on a 24 GB L4 | LoRA in fp16 on a free 15 GB T4 | The available hardware. E1 checks the fit; QLoRA is out of scope, and 0.5B is the fallback. |
| A warm start on greedy demonstrations | E3 chooses greedy or random demonstrations | Greedy play is near the 5-move floor, so imitating it may leave RL no room to improve (H1 needs 10%). |

## 8. What the notebooks must settle

| Open question before the main runs | Why it matters | Notebook |
|---|---|---|
| Does the 1.5B model fit a T4, and what does one update cost? | Every other setting and the run budget depend on it. | E1 |
| Do the five returns score games correctly, resist exploits, and give a signal beyond speed? What is c? | A broken return breaks the comparison before any GPU time is spent. | E2 |
| Does the warm start play validly and still leave room on M? | Greedy averages 5.03 moves against a floor of 5. If SFT matches greedy, a 10% gain is impossible by construction. | E3 |
| Does one GRPO update push the right way, with correct masks and groups? Which scaling, loss and group size? | Every arm uses the same update; an error there is inherited by every comparison. | E4 |
| Does each arm change play as designed, without exploits? | The last check before the main matrix. | E5 |
| How many updates per run? | The largest cost lever of the main matrix. | E6 |
| Is the cached rollout driver fast and exact in fp16 on a GPU? | Every rollout of every arm goes through it. | E7 |
| Can cheap offline preferences (DPO) teach question choice? | Shows how much of the effect is local question ranking and how much needs RL over whole games. | E8 |
| How much do training seeds disagree, and can the planned matrix detect the effect? | The main claim compares arms over seeds. | E9 |

## 9. What each notebook decides

| Notebook | Hardware | Time | Run after | Decides (keys in `shared.json`) |
|---|---|---|---|---|
| `E1_t4_memory_and_cost` | GPU | ~60 min | — | `model.revision`, `model.fallback_revision`, `model.gradient_checkpointing`, `grpo.micro_batch`, `grpo.groups_per_update`, `cost.seconds_per_update`, a first `grpo.updates_per_run` |
| `E2_reward_signal` | CPU | ~3 min | — | `reward.move_cost`; confirms `reward.information_weight` and `reward.information_discount` |
| `E3_sft_warm_start_and_headroom` | GPU (Colab) | ~75 min | E1 | `sft.start`, `shared_store.artifacts` (SFT adapter, probe states, held-out demonstrations) |
| `E4_grpo_update_audit` | GPU | ~60 min | E3 | `grpo.group_size`, `grpo.scale_rewards`, `grpo.loss_type`, `grpo.beta`, `grpo.learning_rate`; E4's sibling samples |
| `E5_reward_arm_pilot` | GPU | ~90 min | E4 | freezes `reward.*` and the `eval` protocol; flags exploits |
| `E6_learning_curve_forecast` | GPU | ~60 min | E5 (or provisional settings) | `grpo.updates_per_run` |
| `E7_rollout_throughput` | GPU | ~30 min | E3 | `rollout.driver` (keep the cached driver, or go back to the reference one) and `rollout.share_prompt_per_group` (both are code changes, in its decision record; `shared.json` has no `rollout` section) |
| `E8_question_preferences_dpo` | GPU | ~60 min | E3 | whether DPO becomes a secondary baseline |
| `E9_seed_variance_and_power` | GPU | ~90 min | E4 | `seeds.sampling`, and the main-run design: seeds per arm, test games, arms kept, interval method, seed protocol (`main.*` in its decision record; `shared.json` has no `main` section yet) |

**Run order.** E1 and E2 can run now, in parallel. E3 needs E1. E4, E7 and E8 need E3 (E7
plays from E3's start; it uses the current `grpo.group_size`, which E4 may still change). E5
needs E4. E6 needs E5, or runs in parallel with provisional settings. E9 needs E4 (it uses
E4's update settings) and runs alongside E5 and E6; finish it before the main runs fix how
many seeds each arm gets. Two later reads are optional: E7's coverage section uses E4's
sibling samples (`e4_siblings`) once they are registered, and E8's cost comparison reads
E5's decision record (`results/explore/E5/summary.json`) once it is committed. A notebook
that needs an undecided value stops in its "required values" cell and names the notebook to
run first (see the `pending` map in `shared.json`).

## 10. How every notebook is built

**The same layout in every notebook.**
1. A question card: the question, why it matters, predictions with numbers, the decision
   rule, the concepts it uses, and a short glossary.
2. The setup cell (identical in every notebook; see "Running a notebook").
3. The config cell: `shared.json` plus the notebook's own keys, with `PREDICTIONS` and
   `GATES`. Both are saved with the run before anything is measured.
4. The run record: `start_run` seeds Python, NumPy and Torch and writes `config.json` and
   `environment.json` (commit, packages, GPU).
5. Data: pilot mode rebuilds the game manifests and checks their hash.
6. Concepts: numbered equations (Eq. E#.n), each followed by "In words", then a small worked
   example checked against a hand-computed value.
7. Method cells, one step per cell, appending raw rows to `*.jsonl` as they complete.
8. Analysis: tables and figures recomputed from the raw rows, each followed by a "How to
   read this" table (If you see / It means / So) and an empty "Your observations" cell.
9. The prediction check, the gates, the decision record and the export.

**Predict, then measure.** Predictions and gates are written before the run, which makes
them a light preregistration. A failed prediction is a result, not an error: the decision
record says why. A failed gate means: do not copy the notebook's decisions into
`shared.json` until the cause is understood.

**Shared code.** Reusable logic lives in `src/` with tests, and the main runs use the same
functions. A notebook holds only the steps of the method it studies.

**Data use.** Train games supply demonstrations, reward sampling and RL updates. Dev games
supply evaluations and probe states. The test split and the reserved profiles are never
used in E1–E9.

**Separate seeds** (`seeds` in `shared.json`) for each source of randomness: controller
players, policy sampling (the same seed for a given seed index in every arm), the S-arm
shuffle, bootstrap resampling, and the SFT train/validation split. The manifests themselves
are fixed.

**No checkpoint or resume.** Each notebook fits in one session. Its time budget
(`TIME_BUDGET_MIN`) is not a hard stop. It is checked only between units of work (a model,
a player, an arm, a seed pair), and a unit that has started always finishes, so a run can
go over by up to one unit. The clock starts in the cell that creates the run folder, so
time spent waiting between cells counts too. Rows already written to the run folder are
kept when a run stops. What the budget does differs by notebook, and a comment above
`TIME_BUDGET_MIN` in each one says which:
- **Sizes the work up front:** E6 sets its number of updates from it, and E9 works out how
  many seed pairs fit.
- **Starts no new unit once it runs low:** E1 (the next model), E2 (the next player) and E9
  (the next seed pair).
- **Stops with an error before work that may not fit:** E4 (the arm-I updates), E5 (all
  arms up front, then each arm) and E9 (if fewer than two seed pairs fit). Where equal work
  per condition matters, the work is fixed before it starts: E5 gives every arm the same
  number of updates, so a short budget stops the notebook rather than shortening one arm.
- **Only displayed,** as "min left": E3, E7 and E8. Nothing stops on it; size these runs
  with their ⏱ keys.

## Run length

The times above are the defaults, sized to fit 1–1.5 hours. They are targets, not
measurements, except E4's: its ranges are rescaled from its first T4 run. Every notebook's
config cell marks the keys that set its run time with ⏱ and gives rough totals for longer
settings. A "Run length" table under the config cell says what each longer setting buys.

- **Assumed unit costs.** About 90 s per GRPO update (A1), about 1.5 s per greedy dev game at
  batch 32 (A2), and about 1 minute per probe pass over 128 states (A3). After E1, rescale
  every range by measured ÷ assumed. A1 and A2 were set before the chat format and before
  games kept their KV cache from move to move; E1 measures the real costs.
- **Measured unit costs** (T4). An update takes about 88 s on games of about 11 moves (E1's
  random-controller workload) and about 57 s at the SFT start's 5-move games (E4); a sampled
  game takes about 0.45 s at batch 32. An update costs more the longer the games, so A1 fits
  a policy that asks many questions and overstates updates from the SFT start by about a
  third. Only E4's ranges use these numbers so far.
- **Raise `TIME_BUDGET_MIN` together with any ⏱ key.** Otherwise the time checks stop the run
  early (E1, E2, E4, E5, E9) or shrink it (E6: fewer updates; E9: fewer seed pairs). In E3,
  E7 and E8 the budget is only displayed. Only E6 turns extra time into more training by
  itself; E9 runs at most its `training_seeds` pairs.
- **Game counts have a ceiling.** With 16 candidates, the dev split has 200 games and the test
  split 500 (train: 2,000). Any dev-game key (`eval_games`, `probe_games`) tops out at 200;
  asking for more stops the notebook with an error.
- **No resume.** A disconnect loses the run. Run anything longer than about 3 hours on Kaggle
  as a background run (Save Version → Save & Run All). Kaggle allows about 12 hours per GPU
  session (some sources say 9) and about 30 GPU hours a week per account; check your account
  panel.
- **Where extra time pays, most first:**
  1. E6 `TIME_BUDGET_MIN` 180: the forecast is checked near the main-run length (about 100
     updates) instead of about 20.
  2. E9 `training_seeds` 4–6: the seed SD, which sets how many seeds each main arm needs, is
     known within [0.57, 3.7] × its estimate at 4 seeds instead of [0.52, 6.3] at 3.
  3. E5 `arm_minutes` 40: the arms are compared after about 27 updates instead of about 13.
  4. E4's 2 h option (`updates` 96, `sibling_games` 200): the KL trajectory under the decided
     scaling and loss type covers about two thirds of a main run's ~150 updates instead of
     about a quarter, for the learning-rate and β decisions.
  5. E3 `eval_games` 128: a narrower headroom interval near its 0.20 gate.
  6. E2 `games` 2000: about 5 minutes on CPU, but its decisions were already settled
     at 400 games.

  E1 and E7 measure time; their larger error is an unrepresentative workload, which a longer
  run does not fix.
- **E5's default may not fit.** At A1–A3, E5's defaults need about 95–100 minutes, against a
  90-minute budget. Its up-front check then stops before any training: lower `probe_points`
  to 4, or raise `TIME_BUDGET_MIN` to 105.

## Running a notebook

1. Open the notebook in Colab or Kaggle (File → Open notebook → GitHub, this repository)
   and pick a GPU runtime (T4). Python 3.12 or 3.13 works; Colab runs 3.13. E2 needs
   no GPU.
2. **Kaggle:** turn on Internet in the notebook settings (it needs a phone-verified
   account). Optionally add a secret named `HF_TOKEN`. **Colab:** optionally add the secret
   `HF_TOKEN`. The models are public; the token only avoids anonymous rate limits.
3. Run the first cell. It clones the repository at `GIT_REF`, installs the locked
   packages, and the first time asks you to restart the runtime. Restart, then run all
   cells again; the install is skipped once its marker matches the lockfile. **Restart the
   session before every run** (Colab: Runtime → Restart session), also when re-running a
   notebook: a checkout does not reload modules a session has already imported, so the run
   would execute the old code while recording the new commit.
4. Run the rest top to bottom. Each run writes a folder
   `runs/explore/E#/<UTC time>-<sha7>-<mode>/` with `config.json`, `environment.json`, the
   raw `*.jsonl` rows, `figures/`, `summary.json` and `decision.md`.

**`GIT_REF`.** While developing, `GIT_REF` is a branch name. For any run whose numbers you
report, set it to a full commit SHA in the first cell, so the run can be repeated exactly.
`environment.json` records the commit that actually ran.

### Opening notebooks in Colab from GitHub

Open notebooks straight from the repository; don't upload copies to Drive, which go out of
date when the branch changes.

- **How.** In Colab: File → Open notebook → GitHub tab → `jiayi-ong/entropy-guided-grpo`,
  branch `rl-experiments`, then `notebooks/explore/E#_….ipynb`. A direct link also works:
  `https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/rl-experiments/notebooks/explore/<file>.ipynb`.
- **`GIT_REF` while testing.** Leave it as `rl-experiments`. The notebook you open and the
  code its first cell fetches both come from the tip of that branch, so they match. If
  someone pushes to the branch after you opened the notebook, reopen it before running.
- **`GIT_REF` for a reported run.** Pin both to the same commit: open the notebook through
  the link with `rl-experiments` replaced by the full commit SHA, and set `GIT_REF` to that
  SHA.
- **Several people at once.** Each person gets a private copy in their own session. Edits
  are not saved to GitHub and nobody else sees them; File → Save a copy in Drive keeps them
  in your own `Colab Notebooks` folder. Lasting changes to a notebook go through a commit,
  not through Colab's "Save a copy in GitHub". Run zips never collide: each is named by its
  UTC start time.
- **Artifacts never collide either.** E3 and E4 name each artifact zip after their run,
  for example `sft_adapter-20261208T101500Z-1089a7c-pilot.zip`, so a second run adds new
  zips next to the first instead of overwriting them. `shared.json` names the file each
  later notebook reads, and a later notebook refuses a zip whose sha256 differs from the
  registered one.

**Modes.** `EXPLORE_MODE=pilot` (the default) is the real run. `EXPLORE_MODE=smoke` runs a few
fixture games on CPU with a tiny local model; CI uses it to check the plumbing, and its
numbers mean nothing.

## The shared Drive folder

One-time setup, by the folder's owner:
1. Create a folder `egrpo-shared/` in your Google Drive.
2. Share it with the teammates as editors.
3. Set General access to "Anyone with the link can view", so Kaggle can download from it.
   Nothing in it is secret: the code and the game manifests are public.

Each teammate, once: in Drive, right-click `egrpo-shared` → Organize → Add shortcut → My
Drive. On Colab it then appears at `/content/drive/MyDrive/egrpo-shared`.

**Where results go.** The last cell zips the run folder (without large tensors) and prints
its sha256. On Colab the zip is copied to `egrpo-shared/E#/`. On Kaggle it is written to
`/kaggle/working/`: download it from the Output tab and upload it to `egrpo-shared/E#/` by
hand.

**Artifacts used by later notebooks** (the SFT adapter, probe states, held-out
demonstrations, E4's sibling samples) are single zips under `egrpo-shared/artifacts/`. To
register one:
1. In Drive, right-click the zip → Share → Copy link. The file ID is the part between
   `/d/` and `/view`.
2. Add the entry the notebook printed to `shared_store.artifacts` in
   `configs/explore/shared.json`, with the file ID pasted in:
   `"sft_adapter": {"file_name": "<printed>", "drive_file_id": "<ID>", "sha256": "<printed>"}`.
3. Commit the change. On Colab, later notebooks read `artifacts/<file_name>` from the
   mounted folder; elsewhere they download the zip by its ID. Either way they refuse it if
   the sha256 differs.

## Recording a decision

1. Fill in the four open sections of the decision-record cell and run it again.
2. Copy the run's `summary.json`, `decision.md` and `figures/` into `results/explore/E#/`
   (small files only; the raw rows stay in the Drive zip).
3. Change the decided keys in `configs/explore/shared.json`, remove them from `pending`, and
   commit everything together, citing the run folder name in the commit message.

## Glossary

- **Action**: one move written by the policy: `Q<n>`, `G<n>`, or anything else (invalid).
- **Advantage**: how much better one game's return is than its group's mean, in units of
  the group's spread.
- **Arm**: one reward design (T, B, I, U or S).
- **Controller**: a scripted player. *Greedy* asks the highest-EIG question; *random* asks
  a random unasked one. Both guess when one candidate remains.
- **EIG**: expected information gain, the entropy drop a question is expected to cause.
- **Gate**: a condition the main runs depend on, checked automatically (PASS/FAIL).
- **Group**: the G games the policy plays on the same training game; GRPO compares them
  only with each other.
- **Headroom**: how much M could still fall, as a share of the warm start's M.
- **Informative group**: a group whose returns are not all equal, so it gives a signal.
- **M**: failure-penalized moves; the moves of a win, or 21 for a loss.
- **Pilot**: a run that sets the design; never an effect estimate.
- **Probe state**: a fixed dev position where every legal action's probability is scored
  exactly.
- **Return**: the single number one complete game earns.
- **Rollout**: playing games with the policy to collect training data.
- **Seed index**: one training seed; the runs of different arms with the same index share
  their sampling seed and form a pair.

## References

Papers the notebooks cite, with the notebooks that use them.

- Agarwal, R., et al. (2021). Deep reinforcement learning at the edge of the statistical
  precipice. (E9)
- Ahmadian, A., et al. (2024). Back to basics: revisiting REINFORCE-style optimization for
  learning from human feedback in LLMs. RLOO. (E4)
- Chen, M., et al. (2021). Evaluating large language models trained on code. pass@k. (E7)
- Gao, L., Schulman, J., and Hilton, J. (2023). Scaling laws for reward model
  overoptimization. (E5)
- Henderson, P., et al. (2018). Deep reinforcement learning that matters. (E9)
- Hoffmann, J., et al. (2022). Training compute-optimal large language models. (E6)
- Hu, E. J., et al. (2021). LoRA: low-rank adaptation of large language models. (E1, E3)
- Kaplan, J., et al. (2020). Scaling laws for neural language models. (E6)
- Korthikanti, V., et al. (2022). Reducing activation recomputation in large transformer
  models. (E1)
- Liu, Z., et al. (2025). Understanding R1-Zero-like training: a critical perspective.
  Dr. GRPO. (E4)
- Ng, A. Y., Harada, D., and Russell, S. (1999). Policy invariance under reward
  transformations: theory and application to reward shaping. (E2)
- Ouyang, L., et al. (2022). Training language models to follow instructions with human
  feedback. InstructGPT. (E3)
- Rafailov, R., et al. (2023). Direct preference optimization: your language model is
  secretly a reward model. DPO. (E8)
- Schulman, J., et al. (2017). Proximal policy optimization algorithms. PPO's clipped
  surrogate. (E4)
- Shao, R., et al. (2025). Spurious rewards: rethinking training signals in RLVR. (arm S)
- Shao, Z., et al. (2024). DeepSeekMath: pushing the limits of mathematical reasoning in
  open language models. GRPO. (E2, E4)
- Tajwar, F., et al. (2025). Training a generally curious agent. PAPRIKA: teaches
  information gathering with supervised and preference learning; compare E8.
- Yu, Q., et al. (2025). DAPO: an open-source LLM reinforcement learning system at scale.
  (E4)
