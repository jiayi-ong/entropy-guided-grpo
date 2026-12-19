# The experiment notebooks: pilots E1–E8, diagnostics E10–E13, the H1 test E14, and the main run E15

All planned runs are finished (2026-12-18). To run or check one, start with
[`docs/REPRODUCING.md`](../../docs/REPRODUCING.md). Until 2026-12-18 this folder was called
`notebooks/explore/`, and old commits still use that name.

These notebooks (E1 to E8) run before the main GRPO runs. Each one answers one question whose
answer sets part of the main-run design or configuration. Each runs in 1–1.5 hours or less
on a free Colab or Kaggle T4 (E2 runs on any CPU), writes its raw rows and a decision
record, and proposes values for `configs/experiments/shared.json`.

Two diagnostic notebooks, E10 and E11, were added in iteration 3. They decide no key. E4's
gradient check found that at the hint start two independent updates agree only about 13%;
E10 and E11 screen cheap ways to raise that signal. A third, E12, trains arm B for 60 updates to
test whether a larger learning rate or a re-priced move cost makes its play improve. A fourth,
E13, trains arms B and I with M4, a per-move credit, against per-game credit, over three
training seeds per cell, in a queue of 12 runs that resumes across sessions. E13 stopped at its
partway check and was closed on 2026-12-17.

E15 is not a pilot. It is the project's main run: it tests H1 and H2 with M4 credit in arms B,
I and U, in a queue that resumes across sessions as E13's does (section 6). It finished on
2026-12-18: H1 supported, just at its bar; H2 no gain as large as its bar, in either half. That
is at its setting: λ = 1 and 60 updates, with M4 credit. E14 tested H1 with per-game credit and
found no gain as large as its 10% bar (reported apart). The record is
`results/experiments/iteration-3-memory-and-curve/E15-f8c706a-d29714d5-main/`, and the central history,
`results/experiments/README.md`, tells the story.

E14 takes a different road. Instead of testing one hand-picked idea, it searches automatically for
training settings that make arm B learn, on several Colab GPUs at once (T4s and an L4), and then trains arms I and B
in pairs at the setting it chose, to test H1. It has four notebooks: one that everybody runs, one
for the analysis, which one person runs once at the end, and two local reviews of the results.
It finished on 2026-12-18: the search chose the default setting, and the test found no gain as
large as 10%. The record is
`results/experiments/iteration-3-memory-and-curve/E14-c43aa2b-f21c0a69-pilot/`.

This README holds the context they all share: the project, the game, how play is measured,
how the policy is trained, the five reward arms (T, B, I, U, S), and why each notebook
exists. The second half is the practical guide: run order, run length, running a notebook,
sharing results, recording a decision, and adding an experiment.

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
[Recording a decision](#recording-a-decision) ·
[The decision tree](#when-a-notebook-finds-a-problem-the-decision-tree) ·
[Adding an experiment](#adding-an-experiment) · [Glossary](#glossary) ·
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
and none of them may be reported as evidence for H1 or H2. There are two exceptions. E15 is the
main run (section 6). E14 is built to help answer H1 as well: its search runs are pilots, but its
second part is a test of H1, fixed before its first run (section 10, "Data use").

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
Moves remaining: 19.") comes back as a user turn. The model never sees the target or any
entropy.

**The candidate hint** (since iteration 2, `environment.show_remaining`). Each feedback turn
that does not end the game has one more line, which lists the candidates still possible in
table order, for example "Still possible: G2 G5 G9 G11." The list follows from public
information only: the table and the answers given so far. It takes over the bookkeeping that
the model could not do without it (see the
[hint decision](../../docs/decision-2026-12-08-candidate-hint.md)).

The plain-text prompt used earlier made the
untrained model write table rows instead of actions; with the chat format, 99–100% of its
actions are valid (`docs/findings-2026-12-06-policy-context.md`).

**Token limits.** `shared.json` sets 4 action tokens, 1,360 completion tokens and 2,440
context tokens. With the hint, `check_token_limits` measured the longest possible
16-candidate game at 1,344 completion and 2,419 context tokens, so no game is cut short.
Before the hint the limits were 560 and 1,640, against a longest game of 546 and 1,621. An
estimate of about 2,351 context tokens for 32 candidates was made without the hint and has
not been measured again. Training and evaluation play with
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

E4 decides the group size, the scaling, the loss type, β and the learning rate. The design began with
per-group scaling, as in the equation above, and the `grpo` loss. E4 replaced them: `shared.json` now
holds no scaling (`scale_rewards` "none", so the advantage is R_i − mean(R_group)), the `dr_grpo`
loss, G = 4, β = 0.04, learning rate 2e-5 and clip ε = 0.2. E13, E14 and E15 override the move cost,
λ and the run length (section 7). E15 also replaces the per-game advantage with M4, below.

### Per-move credit (screened in iteration 3; trained with in E15)

When this section was written, one advantage covered every move of a game. Iteration 3 found almost no learning signal
at the hint start, and arms I and B making nearly the same update. The literature's most
consistent advice for multi-turn agents is to give each move its own credit
(`docs/findings-2026-12-14-literature-review-no-learning.md`, Step 2). The second runs of E10
and E11 screen two ways of doing so before any trainer change. The code is in
`reward_design.rewards` (`move_rewards`), `rl_pipeline.advantages` (the credit functions),
`game_environment.replay` and `rl_pipeline.gradients` (per-token weights).

**Per-move rewards.** Each arm's return is split over the moves, so that the moves add up to
the return exactly. Game i plays moves t = 1 … m; a loss is charged max_moves + 1 = 21 moves.

| Arm | Reward on move t | Sum over moves |
|---|---|---|
| T | +1 on a winning guess, else 0 | 1[win] |
| B | −c on every move; +1 on a winning guess; on a loss's last move, also −c·(21 − m) | 1[win] − c·M |
| I | B's, plus λ·δ^(t−1)·ΔH_t/H0 | arm I's return |
| U | as I with δ = 1 | arm U's return |
| S | B's, plus the group's per-move information payments of arm I, dealt at random over the group's information-eligible moves | B plus a shuffled bonus (defined, not implemented: S is not screened) |

t is the actual move number, as in arm I's return, and ΔH_t is the bits the move's answer
ruled out (0 for anything but a new, valid question). So the bonus is paid on the move that
earned it.

**Per-move credit.** With reward-to-go $R_{i,t} = \sum_{\tau \ge t} r_{i,\tau}$ (no discount),
groups of G, and no division by the standard deviation (E4's `scale_rewards` "none"):
- **per-game** (today's): $A_{i,t} = R_{i,1} - \text{mean}_j R_{j,1}$ on every move;
- **M1, a move-number baseline:** $A_{i,t} = R_{i,t} - \text{mean}\{R_{j,t} : m_j \ge t\}$, the
  mean over the group's games still playing at move t, game i included. A move only game i
  reached gets 0;
- **M2, anchor states** (GiGPO; Feng et al., 2025): $A_{i,t} = A_i + \omega\,(R_{i,t} - \text{mean}\{R_{j,s}\})$
  over the group's moves (j, s) made from the same *state*, the set of candidates still
  possible before the move, with ω = 1. Moves from one state are pooled whether they are in
  sibling games or repeat within one game, so a question that rules nothing out is compared
  with the move after it. A state reached once gets no step term. Every game starts from the
  same state, so a first move gets twice its per-game advantage, as in GiGPO.

A third method, an exact state-value baseline, waits until both fall short.

**The bar** (E11's second run, per temperature, on all groups). A method passes if:
- for arm I and for arm B, ρ₈(method) − ρ₈(per-game) on the same games has a paired 95%
  interval above 0;
- the same-batch distinct share between arms I and B under the method is at least 0.01.

**If a method passes** (decided with the user, 2026-12-15): every arm (T, B, I, U, S) trains
with per-move credit, so the arms still differ only in their reward, and one arm is added,
**I-game**: arm I's return with today's per-game credit. I against I-game asks whether paying
the information per move matters. H1 and H2 (section 6) are unchanged. Trainer code
(per-token advantages in `GameGRPOTrainer`), E4's audit and the main-run re-runs follow only
then.

**The result** (E11's second run, `E11-20261215T203138Z-ac4acad-pilot`): neither method
passed, at either temperature.
- Every ρ₈ gain's interval contains 0, and their upper ends are at most about 0.05.
- The distinct shares stay between 0.0007 and 0.0017.

So the trainer change and the I-game arm do not follow, and every arm keeps per-game credit. (This
was the reading on 2026-12-15. On 2026-12-17 the team chose M4, below, for the main run.)
Method 3 goes to iteration 3's team decision, with the other options
([`results/experiments/README.md`](../../results/experiments/README.md), "Where iteration 3 stands").

**M4, state-value credit (revisited 2026-12-16; E10's fifth run and E11's fourth run).** M1
and M2 gave each move its whole reward-to-go, so every move's credit still carried the game's
outcome. M4 credits each move with its reward plus the change in the policy's own value of the
state. Why, with the numbers behind it:
[`docs/findings-2026-12-16-step-level-credit.md`](../../docs/findings-2026-12-16-step-level-credit.md).
- **State:** $k_{i,t}$, the number of candidates still possible before move t (from replay).
- **Value table:** $V(k)$ is the mean reward-to-go $R_{j,s}$ over every move made with k left,
  pooled over every sample of every game except game i's own (*leave one game out*), at
  T = 1.0. The code is `state_value_sums` and `pooled_state_values`.
- **Credit:** $A_{i,t} = r_{i,t} + V(k_{i,t+1}) - V(k_{i,t})$, with $V = 0$ after the last
  move, because every last move ends the game (`state_value_credit`). The credits of a game add
  up to $R_{i,1} - V(k_{i,1})$. A question that leaves k unchanged gets exactly $r_{i,t}$. No
  group mean is used. A visited k with no value stops the code. Since E10's sixth run, a rare
  state is pooled first: going down from the largest k, a state whose left-out value rests on
  fewer than 30 moves for some game joins the next smaller k (`pool_rare_states`, by move counts
  only). E10's fifth run had 21 such moves, made with 14 or 15 left.
- **Arm I, two versions:**
  - `sv_own` uses arm I's own values $V_I$, which include bonus still to come;
  - `sv_task` uses arm B's values $V_B$ (the task value), so arm I's credit is arm B's plus the
    bonus of that move.

  Arm B's credit is the same in both.
- **Method 3** (the greedy controller's values) is not built. The controller never gambles,
  so with 2 left its values give a deciding question 0 and a wasted one −c, nothing beyond the
  move cost (the findings, section 3).
- **The bar for E11's fourth run is read in two halves:**
  - *signal:* the paired ρ₈ gain over per-game credit has a 95% interval above 0, for arm B and
    for arm I under `sv_task`;
  - *separation:* the distinct share of arms I and B under `sv_task` is at least 0.01.

  Each half answers its own question. Adopting M4 for the main runs needs both.
- **In E11's fourth run,** each game's values come from E10's sixth run (its committed
  `state_value_sums.csv`, checked by sha256), with that game's E10 samples left out and E10's
  groups of rare states. The new samples (a new `play_seed`) never enter the values. Arm B's M4
  credit is the same in both versions, so the Gram matrix has one arm-B block (`B_sv`) next to
  `I_sv_own` and `I_sv_task`. Two gates: every value used rests on at least 30 moves, and the
  credits satisfy both identities above (they add up to $R_{i,1} - V(k_{i,1})$, and `sv_task`
  is arm B's credit plus the bonus).
- **In training (E13 and E15; `RunConfig.credit = "state_value"`).** The trainer replaces TRL's
  per-game advantage with M4's credit, per token:
  - **Values from the run itself:** $V(k)$ comes from the training samples of the current
    update and the 3 before it (`value_window_updates` = 4). The scored game's own samples are
    left out, and rare states are pooled until each value rests on at least 30 moves of other
    games (`value_min_moves`). A group of rare states left over at the smallest k joins the
    group above it.
  - **Per token:** every token of a move's action carries that move's credit; the other tokens
    (the environment's replies) are masked out of the loss, as before. There is no group mean
    and no scaling.
  - **Arm I is `sv_task`:** its values are those of arm B's task reward (the bonus left out),
    computed from arm I's own training samples, not from an arm B run. The bonus is paid on the
    move that earned it. So under M4 the bonus is a per-move nudge that is not centred, which
    changes what arm I optimizes.
  - **Guards:** one process; one generation per update (`steps_per_generation` equals the
    accumulation steps); and no masking of truncated completions, which would erase moves.
  - **Logged:** every move's credit, with the values it used, in `trainer/credit-<rank>.jsonl`,
    and the value table of each update in `trainer/values.jsonl`. Per-game runs log their moves
    too, with TRL's advantage as the credit, so the two rules can be compared move by move.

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

- **c** is the move cost, set by E2 from the grid 0.005, 0.01, 0.02 and 0.04. E2 chose 0.01; E13,
  E14 and E15 use 0.05 (E12's result).
- **λ = 0.2** and **δ = 0.95** come from the abstract; E2 confirms them. E13, E14 and E15 use λ = 1.
- **t** is the actual move number, so wasted moves still delay later bonuses.
- **ΔH_t** is the realized drop in bits. It counts only questions that can carry
  information: guesses, repeats and invalid actions earn 0.
- Dividing by H0 bounds the bonus: the drops of one game add up to at most H0, so the bonus
  is at most λ.
- The scorers are in `src/reward_design/rewards.py` (`SuccessReward`, `SpeedReward`,
  `InformationReward`, `shuffle_information`). Each returns the same three terms (success,
  move cost, information), so arms line up in tables.
- The "planned seeds" are those of the first design. E15 ran arms B, I and U at 4, 4 and 2 seeds, and
  not S or T.
- About 12 runs in total. If compute runs short, drop T first, then U, then S; B and I keep
  3 seeds. E8 settles the final count.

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
test cannot reach p < 0.05 (its smallest two-sided p is 2/2³ = 0.25). E8 measures the seed
variance and chooses the interval method and the number of seeds.

**E15, the main run (decided 2026-12-17).** E8 never ran, so the team decided the main run in
`docs/decision-2026-12-17-main-run.md`, sized by E13's measured seed spread. E15 trains arms B,
I and U with M4 credit (`docs/decision-2026-12-17-step-level-credit.md`), at 4, 4 and 2 seeds,
for 60 updates at c = 0.05, learning rate 2e-5 and λ = 1. Each hypothesis gets one verdict:
*supported*, *no gain as large as the bar*, or *inconclusive*.
- **H1** is read on M over the 500 test games after the last update, against a bar of 10% of
  arm B's M, with success@20 allowed to fall by at most 2 points.
- **H2** is read in two halves (B against I, and U against I) on the area under the greedy dev
  learning curve (updates 0, 20, 40 and 60), against a bar of 5% of the reference arm's area.
  The abstract gives H2 no size, so the 5% bar is the team's.
- **The intervals** are 95% t intervals whose spread is pooled over all runs. They are not
  paired by seed: in E13, runs with the same seed parted from their second update.
- **Not tested:** the control (arm S is not run), and M4 against per-game credit.
- **Outcome (2026-12-18;** record `E15-f8c706a-d29714d5-main`**).** H1 is supported, just at its
  bar: arm I's test M is 0.89 moves below arm B's (95% interval 0.63 to 1.16; bar 0.82), with
  0.8 points more wins. Neither half of H2 reaches its bar: arm B minus arm I in the area is
  +0.13 (−0.15 to +0.41; bar 0.43), and arm U minus arm I is −0.14 (−0.48 to +0.21; bar 0.41).
  H2's first half is a narrow *no*: under other interval methods it reads *inconclusive*.
  The verdicts hold at λ = 1 (not the abstract's 0.2), 60 updates (not the planned 150), c = 0.05
  and learning rate 2e-5. The intervals cover new training seeds on these test games. The record
  explains what it cannot rule out: with no arm S, and with arms I and U moving further from
  the start than arm B, the gain is not yet traced to information as such. E14 tested H1 with
  per-game credit and otherwise this setting, and found no gain as large as its bar (−0.06 moves,
  −0.32 to +0.21, bar 0.85; record `E14-c43aa2b-f21c0a69-pilot`). The two are reported apart and
  never pooled; side by side they are a description only.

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
| The model tracks the candidates itself | Each turn lists the candidates still possible (the candidate hint) | Without it the model ignored the answers and won only by chance ([hint decision](../../docs/decision-2026-12-08-candidate-hint.md)). |

**Further departures of the runs that test H1 and H2** (added 2026-12-18). The reasons are in the
[main-run decision](../../docs/decision-2026-12-17-main-run.md), the
[credit decision](../../docs/decision-2026-12-17-step-level-credit.md) and the cards of E14 and E15.

| The abstract, or the first design | E15 (main run) | E14 (test of H1) | Why |
|---|---|---|---|
| λ = 0.2 | λ = 1 | λ = 1 | At the hint start, 0.2 changes almost nothing in arm I's update. |
| Move cost c = 0.01 (E2) | c = 0.05 | c = 0.05 | The only setting of E12 at which arm B learned. E14's search found none better. |
| About 150 updates per run | 60 | 60 | The only length with measured learning at this setting; longer runs would have left too few of them for an interval. Every claim reads "within 60 updates". |
| One advantage per game | M4, one credit per move | per game | M4 pays the bonus on the move that earned it. |
| Five arms | B, I and U | B and I | The compute left. Without arm S, a gain cannot be traced to information as such. |
| Differences paired by seed | t intervals with the spread pooled over all runs, not paired | t intervals over pairs | In E13, runs with the same seed parted from their second update. |
| H2 states no smallest effect | a bar of 5% of the reference arm's curve area | not tested | The team's choice, fixed before the run. |
| A free T4 | T4 | T4s and an L4, the same type within a pair | The hardware available. |

## 8. What the notebooks must settle

| Open question before the main runs | Why it matters | Notebook |
|---|---|---|
| Does the 1.5B model fit a T4, and what does one update cost? | Every other setting and the run budget depend on it. | E1 |
| Do the five returns score games correctly, resist exploits, and give a signal beyond speed? What is c? | A broken return breaks the comparison before any GPU time is spent. | E2 |
| Does the warm start play validly and still leave room on M? | Greedy averages 5.03 moves against a floor of 5. If SFT matches greedy, a 10% gain is impossible by construction. | E3 |
| Does one GRPO update push the right way, with correct masks and groups? Which scaling, loss and group size? How much of an update's direction is signal, not sampling noise (iteration 3)? | Every arm uses the same update; an error there is inherited by every comparison. | E4 |
| Does each arm change play as designed, without exploits? | The last check before the main matrix. | E5 |
| How many updates per run? | The largest cost lever of the main matrix. | E6 |
| Is the cached rollout driver fast and exact in fp16 on a GPU? | Every rollout of every arm goes through it. | E7 |
| How much do training seeds disagree, and can the planned matrix detect the effect? | The main claim compares arms over seeds. | E8 (never run; E13 measured the seed spread) |
| Why do two independent updates barely agree, and which cheap change would raise the signal? (iteration 3) | E4 measured ρ₈ = 0.13 at the hint start, and the learning curve was flat. | E10 (from saved data), E11 (in real gradients) |
| Would credit per move raise the signal and separate arms I and B? (iteration 3, second runs; revisited with M4, state-value credit, in E10's fifth run and E11's fourth run) | No cheap lever passed E11's first screen, and arms I and B made the same update. M1 and M2 still gave each move its game's outcome (`docs/findings-2026-12-16-step-level-credit.md`). | E10 (from E11's per-move logs), E11 (in real gradients) |
| If the base reward is re-priced toward M (a larger move cost c, or a discounted success reward), does arm B's update still add up over a run and point more at wasted moves? Which bonus form (realized information over λ and δ, question quality, a waste penalty; in the return or with its own normalized advantage) then separates from the base? (iteration 3, E10's third run; its fourth run adds a third draw, E11's third run) | Arm B is about nine times more averse to losses than M, while most of M's room to improve is wasted moves in won games. | E10 (from the gradient dot products every E11 run saves; each run is one draw, and every pick is cross-fitted across draws) |
| Does arm B's play improve in a short real run, at a higher learning rate (1e-4) or a re-priced move cost (c = 0.05)? (iteration 3) | Every measurement of the signal was at learning rate 0, and no run from the hint start has improved play; the learning rate was never varied there. | E12 |
| Does M4, the per-move credit, improve learning, and separate arms I and B, in real training, with significance over training seeds? (iteration 3) | E12's one learning setting did not cut the wasted questions with 2 left, and per-game credit cannot single out the question that separates the last two candidates. M4 credits it directly, but had only been measured at learning rate 0. | E13 (closed at its partway check) |
| Which move cost, learning rate, KL weight and temperature make arm B learn within 60 updates? At that setting, does the information bonus (arm I, λ = 1) save at least 10% of the moves (H1)? | One setting learned once, on one seed (E12's third run). H1 cannot be tested at a setting that may not learn, and trying settings by hand is slow. | E14 (finished 2026-12-18: the default; no gain as large as 10%) |
| Do H1 and H2 hold, with M4 credit in every arm, at E13's setting? (the main run, decided 2026-12-17) | The project is wrapping up, and E8, which would have sized the main runs, never ran. E13 measured the seed spread that sizes this run. | E15 |

## 9. What each notebook decides

| Notebook | Hardware | Time | Run after | Decides (keys in `shared.json`) |
|---|---|---|---|---|
| `E1_t4_memory_and_cost` | GPU | ~60 min | — | `model.revision`, `model.fallback_revision`, `model.gradient_checkpointing`, `grpo.micro_batch`, `grpo.groups_per_update`, `cost.seconds_per_update`, a first `grpo.updates_per_run` |
| `E2_reward_signal` | CPU | ~3 min | — | `reward.move_cost`; confirms `reward.information_weight` and `reward.information_discount` |
| `E3_sft_warm_start_and_headroom` | GPU (Colab) | ~75 min | E1 | `sft.start`, `shared_store.artifacts` (SFT adapter, probe states, held-out demonstrations) |
| `E4_grpo_update_audit` | GPU | ~1 h (iteration 3's short run, with the gradient check) | E3 | `grpo.group_size`, `grpo.scale_rewards`, `grpo.loss_type`, `grpo.beta`, `grpo.learning_rate`; E4's sibling samples |
| `E5_reward_arm_pilot` | GPU | ~90 min | E4 | freezes `reward.*` and the `eval` protocol; flags exploits |
| `E6_learning_curve_forecast` | GPU | ~60 min | E5 (or provisional settings) | `grpo.updates_per_run` |
| `E7_rollout_throughput` | GPU | ~30 min | E3 | `rollout.driver` (keep the cached driver, or go back to the reference one) and `rollout.share_prompt_per_group` (both are code changes, in its decision record; `shared.json` has no `rollout` section) |
| `E8_seed_variance_and_power` (never run) | GPU | ~90 min | E4 | `seeds.sampling`, and the main-run design: seeds per arm, test games, arms kept, interval method, seed protocol (`main.*` in its decision record; `shared.json` has no `main` section yet) |
| `E10_signal_screen_cpu` | CPU | ~5 min; the third to sixth runs ~10 min | E4 (it reads E4's saved samples and gradients); its second run also reads E11's first run, and its third to sixth runs every E11 run listed in its `e11_draws` | no key: a diagnostic screen of the learning signal (which games carry it, the guess's luck, filtering, PODS, the expected-outcome return, c and λ); second run: per-move credit at the advantage level, and how often states recur; third run: reward forms in real gradients (bases: the move cost c, a discounted success reward; bonuses: realized information over λ and δ, question quality, a waste penalty, each in the return or decoupled), picked by cross-fitting across E11's runs, and the start's headroom; fourth run: the same over three draws, with a pooled held-out check; fifth run: M4, state-value credit (the policy's own values V(k), left one game out), credit by kind of move with 2 left, and a move-budget counterfactual, on the three draws at T = 1.0; sixth run: the same, with rare states pooled |
| `E11_signal_screen_gpu` | GPU (Colab) | ~80 min; the second run ~3 h; the third run ~1 h; the fourth run ~1 h | E10 (the first run read nothing from it; the second takes its methods and predictions from E10's second run; the third reads nothing from it; the fourth reads the state values of E10's sixth run) | no key: a diagnostic screen of the same levers and the sampling temperature, in real gradients at learning rate 0; second run: per-move credit against the bar; third run: one more draw for E10 (T = 1.0, 96 games, per-game gradients only); fourth run: M4, state-value credit (`sv_own`, `sv_task`), against the bar read in two halves (T = 1.0, 48 games) |
| `E12_arm_b_learning_probe` | GPU (Colab) | ~1 h 45 min to 2 h 5 min per setting (all four runs); four settings, one per fresh runtime | E10's fourth run (it names c = 0.05); E3's artifacts and E4's update settings | no key: a diagnostic probe; arm B trained for 60 updates at c in {0.01, 0.05} × learning rate in {2e-5, 1e-4}, with greedy dev M, sampled endgame waste, probe EIG and KL measured at updates 0, 20, 40 and 60 |
| `E13_per_move_credit_in_training` | GPU (Colab) | ~1 h 50 min per run (stage 1's six runs: 110 to 112 min each on a T4); a queue of 12 runs, about 22 T4-hours over several sessions (6 runs, 11 h 10 min in one session, when its partway check stopped it) | E12 (its third run: c = 0.05 at 2e-5, and the reference run its first run must reproduce); E3's artifacts and E4's update settings; E11's fourth run (M4) | no key: a diagnostic; arms B and I × per-game credit and M4, 3 training seeds each, 60 updates at c = 0.05 and 2e-5; verdicts on learning (moves saved) and separation (early question EIG) from t intervals over seeds; its outcome goes to a team decision on the trainer's credit rule |
| `E14_automatic_search` | GPU (Colab, T4 or L4), several sessions at once | ~2 h per run on a T4; 18 search runs (about 29 T4-hours), then I-vs-B pairs of about 4 T4-hours each until people stop. Measured: a search run took about 56 min on the L4 (103 on the one T4 run that reached update 60), and a test run about 60 on the L4 and 113 on a T4; 17 scored search runs and 10 pairs, 43.4 GPU-hours in all | E12 (its four runs are the search's first data); E3's SFT adapter and E4's update settings; E13's arm B runs at seeds 1 and 2, if they are on Drive | no key: it picks the setting of its own H1 test by a rule fixed before the runs. It picked the default, which the main run already uses, so no setting changed |
| `E14_analysis` | CPU | ~10 min | every E14 session has stopped | no key: the comparison of all runs, the verdict on H1, and the costs |
| `E14_search_review` | CPU, run locally | minutes | the search's runs, copied from Drive into `temp/E14-search/` | no key: a description of the 17 scored search runs (arm B only): their scores, the choice, the spread between seeds, the L4 offset, how the runs failed, and the costs |
| `E14_pairs_review` | CPU, run locally | under a minute | `E14_analysis`'s official run (in the record folder), and the test runs copied from Drive into `temp/E14-pairs/` | no key: recomputes the verdict on H1 with the same function, checks it against the official run, and describes its robustness, precision, learning, play and training |
| `E15_main_run_h1_h2` | GPU (Colab, T4 only) | ~1 h 45 min per run; the start and 10 runs, about 18 T4-hours (one Colab Pro+ session, or several). Measured: 109 to 114 min per run, 18 h 44 min for the whole queue in one session | E13 (its setting, its seed spread, and the start its first item must reproduce); E3's artifacts and E4's update settings; the M4 decision (`docs/decision-2026-12-17-step-level-credit.md`) | no key: the main run; verdicts on H1 and H2 from arms B, I and U with M4 credit, 4, 4 and 2 seeds, 60 updates at c = 0.05 and 2e-5, by the rule in `docs/decision-2026-12-17-main-run.md` |

**Run order.** This is the order for a fresh start; all runs but E8 are done. E1 and E2 can run
first, in parallel. E3 needs E1. E4 and E7 need E3 (E7
plays from E3's start; it uses the current `grpo.group_size`, which E4 may still change). E5
needs E4. E6 needs E5, or runs in parallel with provisional settings. E8 needs E4 (it uses
E4's update settings) and runs alongside E5 and E6; finish it before the main runs fix how
many seeds each arm gets. E10 and E11 are diagnostic screens: they run after E4's gradient
check, E10 first (minutes on a CPU), then E11. Their second runs, the per-move credit screen,
go in the order E11's first run, E10's second run, E11's second run. E10's third run, the
reward-form screen, comes after both E11 runs, whose saved gradients it reads; a later E11 run
joins it as one more draw (E11's card says how). E11's third run is such a draw: it runs
after E10's third run, and E10's fourth run reads it. E12 runs after E10's fourth run, each
of its four settings in its own fresh runtime (Disconnect and delete runtime in between, so the
setup clones the repository again), the control (c0.01_lr2e-5) first. The state-value
screen goes E10's fifth run, its sixth run (rare states pooled), then E11's fourth run, which
reads the sixth run's `state_value_sums.csv`. E13 runs after E12's four runs and E11's fourth
run: Run all in a fresh session, and again in a new session after any end, until it reports its
queue finished or stopped at its partway check. E13 stopped there and was closed. E14 can run
beside E13: it needs E12's results only. Anyone may start or stop a session of
`E14_automatic_search` at any time; `E14_analysis` runs once, after the last one has stopped, and
the two reviews run locally after it. E15
runs after E13, in the same way as E13, from the link in the central history; it finished in one
session on 2026-12-18. They change no setting;
each record names the next step and the notebook that owns it. One later read is optional: E7's coverage section uses E4's
sibling samples (`e4_siblings`) once they are registered. A notebook that needs an
undecided value stops in its "required values" cell and names the notebook to run first
(see the `pending` map in `shared.json`). When a later notebook finds a problem that needs
an earlier setting changed, the [decision tree](#when-a-notebook-finds-a-problem-the-decision-tree)
says which notebooks must run again.

**Numbering.** A question-preference (DPO) notebook was retired on 2026-12-13, and the
seed-variance notebook took its number, E8. Run records and notebooks made before that date
call the seed-variance notebook E9 and the retired DPO notebook E8. The name E9 is
therefore not reused: the two signal screens added on 2026-12-14 are E10 and E11.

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
used in E1–E8 or E10–E13. There are two exceptions, and both play the same 500 test games.
E14 uses the test split by design: its I-vs-B runs play the 500 test games once, after their
last update, because its second part is a test of H1 (at λ = 1, within 60 updates), not a pilot.
E15, the main run, plays all 500 of them at the start and once per run after the last update,
because H1 is about the test games. No setting is chosen on them, and the two are reported
apart. A later main run plays new test games, or its report says that E14 and E15 played these
500 first. What E14's test can claim is in its entry in `results/experiments/README.md`.

**Separate seeds** (`seeds` in `shared.json`) for each source of randomness: controller
players, policy sampling (the same seed for a given seed index in every arm), the S-arm
shuffle, bootstrap resampling, and the SFT train/validation split. The manifests themselves
are fixed.

**No checkpoint or resume.** Each notebook fits in one session, with three exceptions: E13,
E14 and E15.

E14 resumes inside a run. Every 10 updates a run saves its adapter, optimizer, learning-rate
scheduler, loss scaler, random state and logs to the shared Drive folder, as one zip whose name
holds its hash. If a session ends, any session on the same GPU type continues the run from its last undamaged save, so
at most about 15 minutes of training are lost. Before the first search run, a check on each GPU type
proves that a continued run plays exactly the same next games as an uninterrupted one. The
sessions share no file that two of them write, so they need no coordination.

E13 and E15 are queues of runs of about 2 hours each (E13 12 runs; E15 the start and 10 runs),
so they resume at the run level. After each run the notebook zips
the run's folder, copies the zip to the queue's folder in the shared Drive, checks the copy's
sha256, and records the run as done in that folder's `progress.json`. A new session reads the
file, checks every done run's zip, and starts the next run; a run cut off partway starts again
from its beginning. Nothing inside a run is resumed. A new commit or configuration starts a new
queue, in a new folder. Every other notebook: its time budget
(`TIME_BUDGET_MIN`) is not a hard stop. It is checked only between units of work (a model,
a player, an arm, a seed pair), and a unit that has started always finishes, so a run can
go over by up to one unit. The clock starts in the cell that creates the run folder, so
time spent waiting between cells counts too. Rows already written to the run folder are
kept when a run stops. What the budget does differs by notebook, and a comment above
`TIME_BUDGET_MIN` in each one says which:
- **Sizes the work up front:** E6 sets its number of updates from it, and E8 works out how
  many seed pairs fit.
- **Starts no new unit once it runs low:** E1 (the next model), E2 (the next player) and E8
  (the next seed pair).
- **Stops with an error before work that may not fit:** E4 (the arm-I updates), E5 (all
  arms up front, then each arm) and E8 (if fewer than two seed pairs fit). Where equal work
  per condition matters, the work is fixed before it starts: E5 gives every arm the same
  number of updates, so a short budget stops the notebook rather than shortening one arm.
- **Only displayed,** as "min left": E3 and E7. Nothing stops on it; size these runs
  with their ⏱ keys.

**Adding a notebook, or a new measured section to one,** follows the rules and the guidance in
[Adding an experiment](#adding-an-experiment).

## Run length

The times above are the defaults, sized to fit 1–1.5 hours. They are targets, not
measurements, except E4's: its ranges come from its iteration-2 T4 run. Every notebook's
config cell marks the keys that set its run time with ⏱ and gives rough totals for longer
settings. A "Run length" table under the config cell says what each longer setting buys.

- **Assumed unit costs.** About 90 s per GRPO update (A1), about 1.5 s per greedy dev game at
  batch 32 (A2), and about 1 minute per probe pass over 128 states (A3). After E1, rescale
  every range by measured ÷ assumed. A1 and A2 were set before the chat format and before
  games kept their KV cache from move to move; E1 measures the real costs.
- **Measured unit costs** (T4). An update takes about 88 s on games of about 11 moves (E1's
  random-controller workload), about 57 s at the pre-hint SFT start's 5-move games (E4,
  iteration 1) and about 87 s at the hint start's games of about 9 moves (E4, iteration 2);
  a sampled game takes about 0.45 s at batch 32. An update costs more the longer the games,
  so A1 fits the hint start. Only E4's ranges use these numbers so far.
- **Raise `TIME_BUDGET_MIN` together with any ⏱ key.** Otherwise the time checks stop the run
  early (E1, E2, E4, E5, E8) or shrink it (E6: fewer updates; E8: fewer seed pairs). In E3
  and E7 the budget is only displayed. Only E6 turns extra time into more training by
  itself; E8 runs at most its `training_seeds` pairs.
- **Game counts have a ceiling.** With 16 candidates, the dev split has 200 games and the test
  split 500 (train: 2,000). Any dev-game key (`eval_games`, `probe_games`) tops out at 200;
  asking for more stops the notebook with an error.
- **No resume,** except in E13, E14 and E15 (section 10). A disconnect loses the run. Run anything longer than about 3 hours on Kaggle
  as a background run (Save Version → Save & Run All). Kaggle allows about 12 hours per GPU
  session (some sources say 9) and about 30 GPU hours a week per account; check your account
  panel.
- **Where extra time pays, most first:**
  1. E6 `TIME_BUDGET_MIN` 180: the forecast is checked near the main-run length (about 100
     updates) instead of about 20.
  2. E8 `training_seeds` 4–6: the seed SD, which sets how many seeds each main arm needs, is
     known within [0.57, 3.7] × its estimate at 4 seeds instead of [0.52, 6.3] at 3.
  3. E5 `arm_minutes` 40: the arms are compared after about 27 updates instead of about 13.
  4. E4's ~3.3 h option (`updates` 96, `sibling_games` 200, `gradient_groups` 128): the KL trajectory under the decided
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
   no GPU. A notebook that reads a file from the shared Drive folder runs on Colab (next section).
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

**`GIT_REF`.** The notebooks in this folder clone `main`. For any run whose numbers you report, set
`GIT_REF` to a full commit SHA in the first cell, so the code can be fetched again exactly.
`environment.json` records the commit that actually ran. E13, E14 and E15 go on across sessions:
pin the same commit in every session, because a new commit starts a new queue or search.

**To repeat a past run, do not use the notebooks in this folder.** Open the version at that run's
commit: [`docs/REPRODUCING.md`](../../docs/REPRODUCING.md) has the link for each run.

### Opening notebooks in Colab from GitHub

Open notebooks straight from the repository; don't upload copies to Drive, which go out of
date when the branch changes.

- **How.** In Colab: File → Open notebook → GitHub tab → `jiayi-ong/entropy-guided-grpo`,
  branch `main`, then `notebooks/experiments/E#_….ipynb`. A direct link also works:
  `https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/main/notebooks/experiments/<file>.ipynb`.
- **`GIT_REF` while testing.** Leave it as `main`. The notebook you open and the code its first
  cell fetches both come from the tip of that branch, so they match. If someone pushes to the
  branch after you opened the notebook, reopen it before running. To test another branch, name
  it in both places.
- **`GIT_REF` for a reported run.** Pin both to the same commit: open the notebook through
  the link with `main` replaced by the full commit SHA, and set `GIT_REF` to that SHA.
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
3. Set General access to Columbia University, as viewer. Anyone signed in with a Columbia
   account can then open the folder by its link.

Each teammate, once: in Drive, right-click `egrpo-shared` → Organize → Add shortcut → My
Drive. On Colab it then appears at `/content/drive/MyDrive/egrpo-shared`. A reader who can only view
the folder makes a copy instead: see [`docs/REPRODUCING.md`](../../docs/REPRODUCING.md), section 4.

**Where a notebook can run.** Outside Colab, a notebook downloads its shared files by their ID,
without signing in. That needs files that anyone with the link can open, and the folder is open only to
Columbia accounts. So a notebook that reads a shared file runs on Colab with Drive mounted. E10 to E13
and E15 can also run locally from a copy of the folder (`LOCAL_SHARED_DIR`).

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
   `configs/experiments/shared.json`, with the file ID pasted in:
   `"sft_adapter": {"file_name": "<printed>", "drive_file_id": "<ID>", "sha256": "<printed>"}`.
3. Commit the change. On Colab, later notebooks read `artifacts/<file_name>` from the
   mounted folder; elsewhere they download the zip by its ID, which works only for a file that
   anyone with the link can open. Either way they refuse it if the sha256 differs.

## Recording a decision

**How to write.** Write every record, and the central history, in simple and plain language
that keeps the technical terms.
- Say what was measured, then what it showed, then what it means.
- Put one idea in each sentence, in full sentences. Do not use arrows in place of verbs or chains
  of abbreviations.
- Define each technical term (ρ₈, probe EIG, dr_grpo and so on) in plain words the first time it
  appears.
- Next to each interval, say in words how sure we are, for example "one seed, so weak
  evidence".
- Slightly longer text is fine when it reads more easily.

**Steps.**
1. Fill in the five open sections of the decision-record cell and run it again:
   - **Why this run:** the question, what prompted the run now (the first pass, a re-run after
     a named change, or a diagnostic), and the earlier run or document that led to it;
   - **Interpretation**, **Alternative explanation**, **Decision** (or **Next step**) and
     **Confidence and caveats**.

   In the Decision section, also state:
   - **every edit made in the notebook** before or during the run. Examples are a new
     `TIME_BUDGET_MIN`, a larger game count, a learning-rate override, or an added analysis
     cell. `config.json` records changed configuration keys, but not added cells or other code
     edits;
   - **what changed, if `environment.json` shows `git_dirty: true`.** The flag means a file
     tracked by git changed in the cloned repository. It does not see edits made in the open
     notebook. One known cause, until the file was regenerated on 2026-12-18,
     was the data rebuild, which rewrites `data/processed/uci_zoo/profile_audit.json`;
   - **any prediction, gate or rule changed or overridden after the data were seen,** with its
     old and new form and the reason;
   - **any value that differs between the record and `summary.json`.** For example, a gate
     input set by hand after the gate ran (E3's `MASKS_INSPECTED`) shows in the record but not
     in `summary.json`. Likewise, a proposed value that is not copied stays in `summary.json`'s
     `decides`.
2. Create the run's folder in the current iteration,
   `results/experiments/iteration-<N>-<slug>/<run folder name>/`, and copy into it:
   - `decision.md`, `summary.json`, `config.json`, `environment.json` and `figures/`. The
     predictions are in `summary.json`; E1 also writes them to `predictions.json`;
   - the small raw files the record cites (under 256 KB each; for example E1's
     `memory.jsonl`, or E6's `trainer/metrics-0.jsonl`);
   - the executed notebook, saved as `notebook.ipynb` (Colab: File → Download → .ipynb).

   The large raw rows stay in the Drive zip. A run that crashed but informed a decision
   gets a folder too.
3. In `configs/experiments/shared.json`, change the decided keys and remove them from
   `pending`. In `provenance`, point every key the run decided *or confirmed* to it:
   `"grpo.learning_rate": {"iteration": 2, "source": "<run folder name>"}`.
4. Add the run to the central history,
   [`results/experiments/README.md`](../../results/experiments/README.md):
   - a row in the timeline;
   - a block in its iteration's section, in the form given in that document's Appendix B. The
     block names the run's Drive zip and the sha256 that the notebook's last cell printed;
   - its row in the appendix table of settings: its status, and every key it changed, with the
     old and the new value;
   - if it set or confirmed a setting, the new value and its reason in the table of the current
     design.
5. **If the run changes how an earlier record should be read,** add a dated note at the end of
   that earlier record, under "Note added after the record (YYYY-MM-DD)". An example is a later
   run that reads an earlier result differently. Leave the earlier text unchanged.
6. Commit everything together, with the run folder name in the commit message.

**Diagnostic runs** (E10, E11, E12, E13) decide no key. Skip step 3, give the run the status
*diagnostic* in step 4, and name the next step and the notebook that owns it in the record.
**The main run E15** decides no key either. Skip step 3 and give it the status *main run*; its
record states the three verdicts. **E14's test of H1** decides no key either: skip step 3 and
give it the status *test of H1*.

**Runs that are not kept** get no folder. They still get a row in the central history's
timeline, with the status *not kept*, a one-line result and the name of their Drive zip, so that
the count of runs stays complete.

## When a notebook finds a problem: the decision tree

The notebooks settle the main-run settings one block at a time, each with the earlier
blocks held fixed. So a problem found late (E6 running out of memory, a flat learning
curve) often needs a setting that an earlier notebook owns. Changing that setting can
invalidate the results of every notebook that used it. This section says which.

### How the notebooks feed each other

```mermaid
flowchart LR
    D["Design decisions<br/>(game, candidate hint,<br/>token limits)"] --> E1
    D --> E3
    E1 -- "model, checkpointing,<br/>micro_batch, groups_per_update" --> E3
    E1 -- "seconds_per_update" --> E5
    E2 -- "move cost c" --> E4
    E3 -- "warm start,<br/>probe states" --> E4
    E3 -- "warm start" --> E7
    E4 -- "G, scaling, loss,<br/>β, learning rate" --> E5
    E4 -- "update settings" --> E8
    E5 -- "frozen reward,<br/>eval protocol" --> E6
    E6 -- "updates_per_run" --> M["Main runs"]
    E7 -- "rollout driver" --> M
    E8 -- "seeds, arms" --> M
    E4 -. "G, β" .-> E1
    E4 -. "G" .-> E2
    E4 -. "saved samples,<br/>gradient check" .-> E10
    E10 -.-> E11
    E11 -. "per-move logs,<br/>saved gradients" .-> E10
    E11 -. "levers that pass" .-> T["Team decision"]
    E10 -. "c to test" .-> E12
    E12 -. "settings that learn" .-> T
    E11 -. "M4 credit" .-> E13
    E12 -. "c, reference run" .-> E13
    E13 -. "credit rule" .-> T
    E12 -. "four scored settings" .-> E14
    E13 -. "arm B, two more seeds<br/>(if finished)" .-> E14
    E14 -. "a setting that learns,<br/>verdict on H1" .-> T
    T -- "M4 for every arm" --> E15["E15, the main run"]
    E13 -- "setting, seed spread,<br/>start to reproduce" --> E15
```

Settings also pass on indirectly (E5, E6 and E8 also use E1's and E3's settings), so the
table below is the full list. The two dashed arrows into E1 and E2 are loops:
- a new group size G or β changes E1's memory and cost;
- a new G changes the within-group spread that sets E2's move cost.

The dashed paths from E4 through E10 to E13 and to E14 change no setting. What these notebooks
find goes to a team decision, which names the owner of any change. E15, the main run, takes
E13's setting and the team's choice of M4, and gives the verdicts on H1 and H2.

### Who decides each setting, and whose results depend on it

| Setting (`shared.json`) | Decided by | Results that depend on it |
|---|---|---|
| `environment.show_remaining`, `model.max_completion_length`, `model.max_context_tokens` | a design decision (`docs/decision-2026-12-08-candidate-hint.md`) | E1, E3–E8, E10–E15 |
| `data.*` (candidate count, move limit, games) | the data decisions; E3 may switch to 32 candidates | all |
| `model.name`, `model.revision`, `model.gradient_checkpointing` | E1 (E3 may switch the model) | E3–E8, E10–E15 |
| `grpo.micro_batch` | E1 | E3 (its fine-tuning steps), E4, E5, E6, E8, E12, E13, E14, E15 |
| `grpo.groups_per_update` | E1 | E4–E8, E10–E15 (E10's and E11's ρ is for an update of that many groups) |
| `cost.seconds_per_update` | E1 | E5 (budget gate), E6, E8 and E12 (their time budgets) |
| `reward.move_cost`, `reward.information_weight`, `reward.information_discount` | E2; E5 freezes them | E4, E5, E6, E8, E10, E11; E12 (its control's c); E13 (δ only: it sets c and λ itself). Not E14 or E15: they set c, λ and δ themselves |
| `sft.start` and E3's artifacts (adapter, probe states, held-out demonstrations) | E3 | E4–E8, E10–E15 (E14: the adapter) |
| `grpo.group_size` | E4 | E1, E2, E5–E8, E10–E15 |
| `grpo.scale_rewards`, `grpo.loss_type` | E4 | E5, E6, E8, E10–E15 |
| `grpo.temperature` | E4 (until iteration 3 an initial design value, never tested) | E1 (game length sets memory and time), E5, E6, E8, E11, E12, E13, E15 |
| `grpo.beta` | E4 | E1 (the reference pass), E5, E6, E8, E12, E13, E15 |
| `grpo.learning_rate` | E4 | E5, E6, E8; E12 (its control's learning rate). E1 reads it, but its memory and time do not depend on it |
| `eval.dev_games`, `eval.decoding` | E5 freezes them | E5, E6, E12, E13, the main runs (E15) |
| `grpo.updates_per_run` | E6 (first value from E1) | E5's budget gate, the main runs |
| rollout driver (code, not in `shared.json`) | E7 | every notebook that plays games: E1, E3–E6, E8, E11–E15 |
| `seeds.sampling`, `main.*` | E8 | the main runs; E13 (its training seeds). E15 takes its seeds and design from `docs/decision-2026-12-17-main-run.md` instead, since E8 never ran |

E14 takes the move cost, the learning rate, β, the temperature, λ, δ, its seeds and its evaluation
games from its own file, `configs/experiments/search.json`, so a change of those keys in `shared.json`
does not touch it.

### What to do when a notebook finds a problem

1. **Record the evidence.** Use a findings document if the problem is not trivial (for
   example `docs/findings-2026-12-13-e6-oom.md`).
2. **Diagnose before changing anything.** Find which setting, or which piece of code,
   would fix the problem. If that is unclear, add a diagnostic section; do not try values
   one after another.
3. **Find the owner of that setting** in the table above. If the new value lies outside the
   owner's pre-registered rule, write the new rule into the owner notebook before running
   it. For example, E4's rule only allows *halving* the learning rate, so raising it is a
   new rule.
4. **Open a new iteration.** Raise `iteration` in `shared.json`. Start its section in
   [`results/experiments/README.md`](../../results/experiments/README.md) with the problem that
   opened it and the planned re-runs. Put the setting in `pending` with its owner.
5. **Re-run the owner,** then record its decision ("Recording a decision" above).
6. **Re-run every notebook that already ran and depends on the changed setting,** in run
   order. Then do the same for any setting those re-runs change.
   - A dependent notebook may be skipped only with a written argument and evidence in the
     owner's decision record, for example: "under `dr_grpo`, 2 × 16 micro-batches give the
     same update as 4 × 8, and a gradient test confirms it".
   - Notebooks that have not run yet simply run with the new value.
7. **Close the iteration** when every re-run passes its gates. In the central history, end its
   section with what the iteration found and why the direction changed. A new problem opens
   the next iteration.

### Worked paths

| Problem | Setting to change | Run first | Then re-run | May be skipped, with an argument |
|---|---|---|---|---|
| E6 runs out of memory at the completion cap | `grpo.micro_batch`, or the logits code | E1 (§5b, at the new value) | E6, which never finished | E3–E5 and E8, if the update is unchanged. If the loss code changes, E4 re-runs to audit it |
| E6's learning curve is flat | diagnose first (E4's gradient check, §5); if it is `grpo.learning_rate` | E4, with a new rule and its KL check | E5, E6, E8 | E1. E2, E3 and E7 do not use it |
| E3: no warm start passes | `data.candidate_count` = 32, which needs a longer context | E1 (memory at the new context), then E2 and E3 | E4–E8 | none |
| E4 prefers G = 8 | `grpo.group_size`, and `grpo.micro_batch` 8 | E1 (memory and cost), E2 (move cost) | E4–E8 | none |
| E5 flags a reward exploit | `reward.*` | E2 | E4 (its scaling rule uses the reward), E5, E6, E8 | E1, E3, E7 |
| E7: the cached driver is not exact | rollout driver (code) | E7 | E1, E3–E6, E8 (they played with that driver) | E2 |
| E12: a setting of arm B learns | `grpo.learning_rate`, `reward.move_cost`, or both (E12's card says which) | E4 (a new learning-rate rule and its KL check) for the learning rate; E2 (exploit checks at the new c) for c, then E4 | E5, E6, E8 | E1 (memory and time do not depend on either), E3, E7 |
| E13: M4 works | the trainer's default credit rule (code, `RunConfig.credit`), through a team decision (`docs/decision-2026-12-17-step-level-credit.md`) | E4 (audits the new update) | E5, E6, E8 | E1, E2, E3 and E7: memory, rewards, the start and the driver do not change |
| E14: a searched setting learns (not triggered: the search chose the default) | the searched keys (`reward.move_cost`, `grpo.learning_rate`, `grpo.beta`, `grpo.temperature`), through a team decision | E2 (exploit checks at the new c), then E4 (audits the update at the new setting) | E5, E6, E8 | E1, if games do not get longer; E3 and E7 |
| E8: the planned matrix is underpowered | `main.*` (seeds, test games, arms) | E8 | nothing upstream | all |
| A design change outside the notebooks (iteration 2: the candidate hint) | `environment.*`, token limits | the design decision | E1, E3–E8 | E2, and E7 only with a written argument |

### Iterations and where each setting came from

An *iteration* is one pass of runs made under one state of `shared.json`, opened by a
problem or a design change. Three records keep the history traceable:
- **`shared.json`** holds the current `iteration` and a `provenance` map.
  - The map names, for every decided setting, the iteration and the run (or design
    document) that last set or confirmed it.
  - Settings not in the map are initial design values (sections 4 and 7) that no run has
    changed.
  - Every run copies the whole config into its `config.json`, so each run records which
    earlier runs set the values it used.
- **[`results/experiments/README.md`](../../results/experiments/README.md)** is the central history
  of the exploratory runs. It is written for a researcher who audits the project. It holds:
  - a timeline of every run, kept or not;
  - the current design, with the source of each setting and the reason for it;
  - for each iteration: why each run was made, what it showed, what it set, and why the
    direction changed;
  - an appendix with every setting each run changed, with the old and the new value.
- **`results/experiments/iteration-<N>-<slug>/<run folder name>/`** holds each run that informed
  a decision: its record, small files and executed notebook.

To trace a value, for example the learning rate in a main run:
1. Look up `grpo.learning_rate` in the `provenance` map of that run's `config.json`.
2. Open the named run's `decision.md`.
3. Read the central history for the earlier history.

**Is this a hyperparameter sweep?** E14's first part is one: an automatic search over four settings,
where each next run is chosen by a model of all finished runs (Bayesian optimization). Its card
states the number of runs and every rule in advance, and it sees arm B only. The other notebooks
differ from a sweep in four ways:
- **It is sequential.** Each notebook sets a few settings with the earlier ones held fixed,
  in dependency order. It is closer to tuning one block at a time than to a grid search:
  the order matters, and changing an earlier setting can undo later choices. The decision
  tree above tracks exactly that.
- **Many steps are checks, not tuning.** Masks, invariants, exploits, driver parity and
  memory are pass/fail tests.
- **Each choice follows a rule written before the run,** with its own criterion: fit,
  headroom, signal or forecast stability.
  - No step may choose a setting by its effect on the comparison the main runs test
    (I − B, H1). That would tune the design on the result.
- **Every iteration is a choice the researchers made.** The central history (its timeline)
  also records how many configurations were tried, which the report should state.

## Adding an experiment

This section applies to every experimental addition: a new notebook, and a new measured
section in an existing notebook (as E4's gradient check was in iteration 3). It has two
parts:
- **the rules,** a fixed protocol that every addition follows;
- **the guidance,** about what kind of experiment to add, and what to avoid.

Steps marked *new notebook only* do not apply to a section added to an existing notebook.

### The rules

1. **Say what the addition builds on.** The question card names the notebooks, the past runs
   and the findings reports that touch its question, and says in a sentence or two why they do
   not already answer it. Look for past runs in the timeline and the open questions of the
   central history, [`results/experiments/README.md`](../../results/experiments/README.md).
2. **Declare what it decides and what it reads.**
   - It decides either named keys of `shared.json`, or "no key" (a *diagnostic*).
   - It lists every key, artifact and saved run it reads.
   - Every key has one owner notebook. Deciding a key that another notebook owns needs a
     written team decision first (guidance 3 below).
3. **Update the maps in this README:**
   - section 8 (the open questions);
   - section 9 (what each notebook decides, and the run order);
   - the dependency diagram and the table "Who decides each setting, and whose results depend
     on it", in the [decision tree](#when-a-notebook-finds-a-problem-the-decision-tree);
   - a new row of "Worked paths", if the addition creates a new case of re-runs.

   Also add the notebook to the notebook table in section 2 of the central history.
4. **Number and name it** (*new notebook only*). Use the next unused number. Numbers are never
   reused: E9 is retired (see "Numbering" in section 9), so the next notebook is E16. Name the
   file `E<n>_<short_question_in_snake_case>.ipynb`.
5. **Use the shared layout** of [section 10](#10-how-every-notebook-is-built):
   - copy the setup cell unchanged from an existing notebook;
   - put every input path in one "Inputs and paths" cell, which prints the paths and saves them
     to `inputs.json`. Copy its form from E10 or E11;
   - copy the decision-record cell from an existing notebook, with its five open sections,
     starting with "Why this run";
   - end with the prediction check, the gates, the decision record and the export.
6. **Pre-register.** The predictions, the gates and the decision rule are in the config cell,
   and they are committed before the first pilot run. A diagnostic has a *reading rule*
   instead of a decision rule: it says which result points to which next step. Any change made
   after the data are seen is recorded, as [Recording a decision](#recording-a-decision) says.
7. **Put shared logic in `src/`, with tests.** Reuse what exists rather than writing a
   competing version. For example:
   - `play_games` (`src/rl_pipeline/rollout.py`) plays games with the policy;
   - `GameGRPOTrainer` (`src/rl_pipeline/trainer.py`) makes GRPO updates;
   - `SuccessReward`, `SpeedReward`, `InformationReward` and `shuffle_information`
     (`src/reward_design/rewards.py`) score the arms;
   - `start_run` and `check_table` (`src/integration/runs.py`) start the run record and check
     predictions and gates;
   - `fetch_artifact` and `package_run` (`src/integration/shared_store.py`) read registered
     artifacts and export the run.

   The notebook holds only the steps of the method it studies.
8. **Respect the data splits and the seeds.**
   - Use train games for updates, and dev games for evaluation and probe states.
   - Never use the test split or the reserved profiles. There are two exceptions: E14's I-vs-B
     runs, a test of H1 by design, and a main run that tests H1, such as E15 (section 10, "Data
     use").
   - Take every seed from `seeds` in `shared.json`, one seed for each source of randomness.
   - Conditions that are compared with each other share their seeds, their games and their
     start.
9. **Size the run.**
   - A comment above `TIME_BUDGET_MIN` says what the budget does in this notebook (section 10,
     "No checkpoint or resume").
   - The keys that set the run time are marked ⏱, with a "Run length" table under the config
     cell.
   - The default run fits one T4 session, about 1 to 1.5 hours. Estimate it from the measured
     unit costs in [Run length](#run-length).
10. **Pass the smoke run** (*new notebook only*).
    - The notebook runs from top to bottom with `EXPLORE_MODE=smoke` on a CPU, and writes
      `summary.json`, `decision.md` and `environment.json`.
    - `tests/test_explore_notebooks.py` finds the notebook by its `E*` file name, so no test
      needs editing.
    - If the notebook reads saved data, add small fixture files under `tests/fixtures/`, as was
      done for E10.
    - Run `RUN_NOTEBOOK_SMOKE=1 pytest tests/test_explore_notebooks.py` before the first pilot.
11. **Commit before the first pilot.** Commit the notebook, its code in `src/` and its tests,
    and set `GIT_REF` to that commit for the run. This commit is the pre-registration. There is
    no separate review step.
12. **Record every run** as [Recording a decision](#recording-a-decision) says, including the
    entry in the central history.

### The guidance

1. **Extend before adding.** If the question is about a setting that an existing notebook owns,
   add a section to that notebook, as E4's gradient check was added in iteration 3. Add a new
   notebook only when the question is new, needs other hardware or other inputs, or would make
   the owner notebook too long to follow.
2. **Do not repeat past probes.**
   - Before designing a measurement, check the central history (its timeline, its threads and
     its open questions) and the findings reports in `docs/findings-*.md`.
   - Reuse saved data before spending GPU time: the run zips on the shared Drive and the
     registered artifacts.
   - Screen on a CPU first, then on a GPU, as E10 and then E11 did.
   - Measure something again only when a named condition has changed. A repeat after such a
     change is a re-run of the owner notebook, not a new notebook.
3. **Keep to the current design, and do not change it on your own.**
   - The five arms (T, B, I, U, S) are as defined in
     [section 5](#5-the-reward-arms-t-b-i-u-and-s). Their scorers are in
     `src/reward_design/rewards.py`, and their values (c, λ, δ) are in `shared.json`.
   - The same holds for the hypotheses H1 and H2 (section 6), for the frozen reward and
     evaluation settings, and for the plan agreed on 2026-12-15 for per-move credit
     ([section 4](#per-move-credit-screened-in-iteration-3-trained-with-in-e15)); the team revisited that plan
     on 2026-12-17 ([credit decision](../../docs/decision-2026-12-17-step-level-credit.md)).
   - A notebook may *screen* a variant: it measures the variant and labels it a candidate, but
     it decides nothing. Examples are E10's expected-outcome return, and the average-information
     bonus in `docs/findings-2026-12-13-arm-separation.md`.
   - Adopting a change to an arm, a frozen setting or a hypothesis needs a written team
     decision first, in `docs/decision-YYYY-MM-DD-<topic>.md`, as the candidate hint had. The
     [decision tree](#when-a-notebook-finds-a-problem-the-decision-tree) then says which
     notebooks must run again.
4. **Never choose a setting by its effect on the comparison the main runs test** (arm I against
   arm B, H1). That would tune the design on the result. See "Is this a hyperparameter sweep?"
   under [Iterations and where each setting came from](#iterations-and-where-each-setting-came-from).
5. **Diagnose before optimizing.** When a problem appears, first find its cause with controlled
   probes. Change one factor at a time, report sampled behaviour (at the training temperature)
   and not only greedy play, and include a check that reproduces a number from saved logs.
6. **Isolate the variable.** Conditions differ only in the factor the experiment studies. They
   use the same start, the same games and the same seeds. Arms are compared after the same
   number of updates (section 5.3).
7. **Ask a question whose answer can change a decision.**
   - Give predictions with numbers and intervals.
   - Say which result would change the next step, and how.
   - Name the other explanations that the design cannot rule out.
   - Remember that a pilot sets the design. It is never an effect estimate, and it is never
     evidence for or against H1 or H2. E14's second part is not a pilot: it is a test of H1 (at
     λ = 1, within 60 updates) whose setting, seeds, games and verdict rule are fixed before its
     first run.
8. **Keep it lean.**
   - Ask one question per notebook.
   - Leave out side issues that do not change what the notebook measures or decides.
   - Prefer a fixed process step to a new automated check. Do not add tests of notebook style;
     the smoke run is the check.
9. **Plan for the platform.**
   - A GPU notebook must run on Colab without edits. It mounts the shared Drive folder, reads
     artifacts through `fetch_artifact`, keeps scratch files on the VM's disk (never on Drive),
     and exports its zip to `SHARED_DIR/E#`.
   - A CPU notebook can run locally only if its inputs are reachable there. The registered
     artifacts on Drive are open only to Columbia accounts, and the download does not sign in, so
     a notebook that reads one runs on Colab, or locally from a copy of the folder.
10. **Weigh the cost against the main runs.** Exploratory GPU time comes from the same T4 hours
    as the main runs. The main matrix of 12 runs of 150 updates takes about 44 of 60 T4-hours
    (E1, iteration 1). Before planning more than one session, say what the answer is worth.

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
  precipice. (E8)
- Ahmadian, A., et al. (2024). Back to basics: revisiting REINFORCE-style optimization for
  learning from human feedback in LLMs. RLOO. (E4)
- Chen, M., et al. (2021). Evaluating large language models trained on code. pass@k. (E7)
- Gao, L., Schulman, J., and Hilton, J. (2023). Scaling laws for reward model
  overoptimization. (E5)
- Henderson, P., et al. (2018). Deep reinforcement learning that matters. (E8)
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
- Schulman, J., et al. (2017). Proximal policy optimization algorithms. PPO's clipped
  surrogate. (E4)
- Shao, R., et al. (2025). Spurious rewards: rethinking training signals in RLVR. (arm S)
- Shao, Z., et al. (2024). DeepSeekMath: pushing the limits of mathematical reasoning in
  open language models. GRPO. (E2, E4)
- Yu, Q., et al. (2025). DAPO: an open-source LLM reinforcement learning system at scale.
  (E4)
