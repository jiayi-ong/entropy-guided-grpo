# Decision (2026-12-17): the main run, E15, tests H1 and H2 under M4 credit in about 18 T4-hours

**Status.** Decided by the team on 2026-12-17, before any data of the run. This record fixes the
design of the main run: its arms, seeds, run length, measurements, interval method and verdict
rules. The notebook that runs it, `notebooks/experiments/E15_main_run_h1_h2.ipynb`, repeats the same
design in its card. Its pre-registration is the commit that sets its `GIT_REF`.

## In short

- **What runs.** Arms B, I and U are trained for 60 updates each, all with M4 credit. Arm B gets
  4 runs, arm I 4 and arm U 2, at new training seeds 40 to 43. That is 10 runs of about 1 hour
  45 minutes each on a T4, about 18 T4-hours in all.
- **What it answers.**
  - **H1:** does the information bonus (arm I) lower M on the 500 test games by at least 10%
    against arm B, without losing more than 2 percentage points of wins?
  - **H2, first half:** does the bonus lower the area under the learning curve?
  - **H2, second half:** does the discounted bonus (arm I) beat the undiscounted one (arm U) on
    that area?
- **How each answer reads.** Each hypothesis gets one of three verdicts, fixed now: *supported*,
  *no* (the effect, if any, is smaller than the bar), or *inconclusive*.
- **What it is not.** E15 is not a pilot. Its verdicts are the project's evidence on H1 and H2,
  at this setting. E14's H1 test, at its own searched setting, stays separate (below).

## Why now

The project is wrapping up. The guided-GRPO direction, per-move credit with M4, needed an
answer rather than an open end.
- E13 trained arms B and I with per-game credit, three seeds each. It stopped at its partway check
  before any M4 run, because runs of the same setting ended far apart: the seed spread of greedy
  dev M at update 60 was 0.36 moves (record `E13-17ab8db-818f76f0-pilot`).
- The open draft `docs/decision-2026-12-17-step-level-credit.md` recommended setting M4 aside,
  because a test of M4 against per-game credit would cost about 41 more T4-hours.
- The team chose another question, one that fits the remaining budget of 16 to 18 T4-hours: with
  M4 as the trainer's credit rule, do H1 and H2 hold? That question compares arms, not credit
  rules, and E13's spread says how many runs it needs.

E13 is closed with this decision. Its stage 2 (the M4 runs at seeds 0 to 2) will not run.

## The design

### What every run shares (E13's setting)

- Qwen2.5-1.5B with LoRA, from E3's SFT adapter, with the candidate hint on.
- Move cost c = 0.05 and learning rate 2e-5, as in E12's third run and E13.
- β, the group size G = 4, 8 groups per update, the temperature and the micro-batch come from
  `configs/experiments/shared.json`, unchanged.
- 60 updates, on the same 480 training games. Runs with the same seed see them in the same order.
- **M4 credit** (Eq. M4, `notebooks/experiments/README.md`, section 4). Each move gets
  A_t = r_t + V(k_{t+1}) − V(k_t) + b_t, with V = 0 after the last move.
  - r_t is arm B's reward on the move.
  - b_t is the arm's bonus on the move: 0 for arm B.
  - V(k) is the average task reward still to come with k candidates left. It comes from the run's
    own samples of the current update and the 3 before it, with the scored game left out. Rare
    states are pooled until each value rests on at least 30 moves.
  - This is the `sv_task` form: the values come from arm B's task reward, so each arm's bonus is
    paid per move, on top of the same task credit.

### The arms

| Arm | Return | Runs | Seeds |
|---|---|---|---|
| B | R = 1[win] − c·M | 4 | 40, 41, 42, 43 |
| I | B + λ Σ_t δ^(t−1) ΔH_t / H0, with λ = 1 and δ = 0.95 | 4 | 40, 41, 42, 43 |
| U | the same as I, with δ = 1 (undiscounted) | 2 | 40, 41 |

- **The queue order** interleaves the arms, so that a queue cut short still holds every arm:
  B40, I40, U40, B41, I41, U41, B42, I42, B43, I43.
- **The seeds are new.** No pilot used them, and E14's T4 pairs use seeds from 11 upward (10 plus
  the pair number), so seeds 40 to 43 keep the two H1 tests apart. A seed sets a run's LoRA initialization, its rollout
  sampling and the order of its training games.

### What is measured

- **The start, once for the whole queue.** Greedy play on the 200 dev games and on all 500 test
  games, plus probe EIG (the expected information gain of the policy's next question, averaged
  over 128 fixed positions from E3). Every E13 run measured exactly the same start (dev M 8.84,
  probe EIG 0.58657), so measuring it once loses nothing. Its gates compare it to those numbers.
- **After updates 20 and 40:** greedy dev play and probe EIG.
- **After update 60:** greedy dev play, greedy play on the 500 test games, and probe EIG.
- **Each run's final LoRA adapter is saved** in its zip, so the run can be scored again later
  (E13 saved none, so its runs cannot be scored on the test games).
- Sampled dev play, which E13 measured at every point, is left out. It saves about 3 minutes per
  point, and no verdict uses it.

### The endpoints

- **For H1:** M on the 500 test games after update 60, and the share of those games won
  (success@20). M is the mean number of failure-penalized moves: a won game counts its moves, a
  lost one counts 21.
- **For H2:** the area under the dev learning curve, divided by its length:
  A = (½ M₀ + M₂₀ + M₄₀ + ½ M₆₀) / 3, from greedy dev M at the four points (trapezoids). E14 uses
  the same definition. A lower area means the run learned more, or sooner.

### The verdict rules (fixed before any data)

Each contrast gets a 95% t interval. The variance is pooled over all 10 runs, so it has
10 − 3 = 7 degrees of freedom.

| Hypothesis | The difference D | *Supported* | *No* | Otherwise |
|---|---|---|---|---|
| H1 | M_B − M_I (test, update 60) | the interval is above 0, D ≥ 10% of M_B, and the win share of arm I minus that of arm B is at least −2 points | the whole interval is below 10% of M_B ("no gain as large as 10%") | *inconclusive* |
| H2, first half | A_B − A_I | the interval is above 0, and D ≥ 5% of A_B | the whole interval is below 5% of A_B | *inconclusive* |
| H2, second half | A_U − A_I | the interval is above 0, and D ≥ 5% of A_U | the whole interval is below 5% of A_U | *inconclusive* |

- Each M_ and A_ is the mean over that arm's runs.
- A positive D means arm I is better.
- The H1 rule is E14's Eq. E14.2, with an interval over runs instead of over pairs.
- The three verdicts are read at 95% each. No correction is made for testing three hypotheses;
  the record says so.
- *No* rules out gains as large as the bar. It does not mean the bonus has no effect.
- **The endpoints stay hidden while runs remain.** Until the queue is finished, stopped or ended
  by the team, the notebook shows the queue, the start, the health stop and each run's gates,
  but no endpoint, prediction, figure or secondary result. Ending the queue early and replacing a
  run whose gates failed are then decided without the results in view. A run whose gates failed
  is judged from its gates alone.

### How precise this is

From E13's spread, which rests on only three seeds per arm (4 degrees of freedom), so the true
spread could be anywhere from about 0.6 to 2.9 times it:

| Hypothesis | Seed spread used | Interval (±) | Bar | If the bonus does nothing: chance of *no* | If the true gain is 1.5 times the bar: chance of *supported* |
|---|---|---|---|---|---|
| H1 | 0.36 moves | 0.60 moves | about 0.83 moves | about 80% | about 93% |
| H2, first half | 0.12 moves | 0.20 moves | about 0.42 moves | about 98% | about 98% |
| H2, second half | 0.12 moves | 0.25 moves | about 0.42 moves | about 94% | about 96% |

- At a true gain exactly at the bar, *supported* has a 50% chance, by the rule's design.
- **In learning terms, the bars ask a lot.** In E13, arm B's own gain was about 0.56 moves in M
  at update 60 and 0.36 in the area. So *supported* needs arm I to learn about 2.5 times as much
  as arm B for H1, and about 2.2 times as much as the reference arm for H2. Simulated with E13's
  spread:

  | If arm I learns … as much as the reference arm | H1: *supported* / *no* | H2, first half | H2, second half |
  |---|---|---|---|
  | 1 times (no effect) | 0% / 79% | 0% / 99% | 0% / 93% |
  | 1.5 times | 2% / 46% | 0% / 69% | 1% / 52% |
  | 2 times | 14% / 15% | 23% / 9% | 27% / 8% |
  | 3 times | 87% / 0% | 100% / 0% | 100% / 0% |

  A bar tied to the learning itself, such as half of arm B's gain in the area (0.18), would sit
  inside the interval's half-width (±0.20), so 10 runs could then never give a firm *no*.
- If M4 runs spread more than per-game runs did, the intervals widen. H1's chance of a firm *no*
  falls to one half if the spread reaches about 0.50 moves. The record reports the spread each
  arm had.

### The health stop

After the first run of each arm (B40, I40 and U40), the queue stops if any of these holds for
that run:
- a gate of the run fails, M4's own gates included (the credits add up to each game's return
  minus V at its start, and every value rests on at least 30 moves);
- fewer than 95% of the actions in greedy dev play at update 60 are valid;
- greedy dev M at update 60 is more than 1 move above the start's.

The runs of arms I and U are checked too, because under M4 their bonus is credited per move and
not centred (see "What the design cannot rule out"), which no run has trained with before. A
stop after B40 would mean that M4 does not train at this setting; a stop after I40 or U40, that
the bonus credited per move does not. No verdict is then read. What to run instead, such as
per-game credit, is a new team decision. No automatic fallback is built.

## Why these choices

**Arms B, I and U; T and S left out.** H1 needs arms I and B. H2 needs arm U for its second half.
The control S (the shuffled bonus) and the success-only arm T do not fit the budget. Without S,
a gain of arm I could come from extra reward variation rather than from information. This record
names that gap rather than closing it.

**4, 4 and 2 runs.** Among the splits of 10 runs, this one covers H1 and both halves of H2. Five
runs each of arms B and I, with no arm U, would narrow H1's interval to ±0.53 moves (about 89%
chance of a firm *no* if the bonus does nothing), but leave H2's second half untested. Three runs
of each arm would leave H1 at ±0.72 moves (about 64%). Arm U can do with two runs because the
learning-curve area spreads three times less than M at one point, and the pooled variance lends
it the precision of the other arms.

**60 updates, not the planned 150.** The main runs were planned at 150 updates (E6 kept 150 as a
budget ceiling). 60 updates is the only length with measured learning at this setting (E12's
third run and E13), and with a measured seed spread. 150 updates would allow 4 runs in the budget,
too few for any interval. The verdicts therefore say "within 60 updates at learning rate 2e-5".

**Intervals over runs, not over pairs.** The project planned paired differences: arms B and I at
the same seed form a pair (README, section 6). E13 showed that pairing buys nothing here.
- Runs of the same seed parted from the second update: E13's arm B at seed 0 and E12's third run
  played the same first update token for token, and no training game was the same from the
  fifth.
- In E13, the differences between arms B and I at the same seed spread by 0.55 moves. That is what
  two unrelated runs give (√2 × 0.36 = 0.51), so pairs share nothing measurable.
- Unpaired intervals pooled over all runs have 7 degrees of freedom instead of 3, so they are
  narrower for the same runs.

The arms still share their seeds, which costs nothing. E8, which owns the main-run design keys
(`main.*`), never ran; this record takes its place for E15.

**H2 on the learning-curve area, with a bar of 5%.** H2 states no smallest effect. Its second half
("discounting beats an undiscounted bonus") names no endpoint, and the README's section 6 says
"lower M". A verdict of *no* needs a bar, so the team fixed one:
- Both halves are read on the area, which is H2's own endpoint for its first half. The area
  averages three points of training, so it spreads three times less than M at one point.
- The bar is 5% of the comparator arm's area, about 0.42 moves: half of H1's 10%, because the area
  includes points that had less training. That is more than arm B's whole gain in the area in
  E13 (0.36), so a *no* on H2 means that arm I did not learn about twice as much as the reference
  arm or more (the table under "How precise this is").
- Reading the second half on final test M instead would give an interval of about ±0.74 moves
  with two U runs, most likely *inconclusive*.

**M4 credit for every arm.** This revisits the direction that the draft of
`docs/decision-2026-12-17-step-level-credit.md` recommended setting aside; that record now
carries the team's choice. M4 has never been trained with: no run measured its stability or its
spread. Under its `sv_task` form, arm I's bonus becomes a nudge on each move, so the verdicts on
H1 and on both halves of H2 read "with the bonus credited per move". M4 was designed to separate arms I and B, which comes
close to choosing a setting by its effect on the comparison H1 tests (README, "Adding an
experiment", guidance 4). It was chosen from screens at learning rate 0 (E10, E11), before any
training data of it existed, and the record says so.

**λ = 1, not the abstract's 0.2.** E13 and E14 both use λ = 1. At λ = 0.2 the bonus moved the
update too little for the arms to differ at all (E4: a cosine of 0.9992 between their
advantages).

**The test games.** H1 is about the 500 test games. E15 plays them once per run, after update 60,
and once at the start. No setting is chosen on them. E14's paired H1 test plays the same 500
test games at its own searched setting. The two tests are reported apart and never pooled, and
whichever plays the test games second says so in its record.

## What the design cannot rule out

- **The spread comes from per-game runs.** M4 runs may spread differently. The verdict rules
  still hold; only their chance of a firm answer changes.
- **No control arm.** Without arm S, a gain of arm I cannot be traced to information rather than to
  reward variation.
- **M4's own effect is not tested.** Every arm uses M4, so E15 says nothing firm about whether M4
  learns faster than per-game credit. The record compares the M4 arms with E13's per-game runs on
  the dev games as a description only: different seeds, different sessions, and pilot data.
- **One setting.** The verdicts hold for c = 0.05, learning rate 2e-5, λ = 1 and 60 updates.
- **Greedy play.** M is read from greedy play, as the evaluation protocol fixes. Sampled play can
  differ.
- **The bonus is not centred under `sv_task`.** The values come from the task reward alone, so
  every informative question gets a positive credit on top of its task credit, adding up to as
  much as λ = 1 per game (close to 1 for arm U, whose bonus is not discounted). Arms I and U
  therefore get a push toward their own sampled questions that arm B does not get. A difference
  between the arms may come from this push rather than from information as such, and no run has
  trained with it before.

## Cost

About 1 hour 45 minutes per run: about 87 minutes of training (60 updates at about 87 seconds
each, E13's measured rate) and about 17 minutes of measurement. With the start and the session
setup, about 18 T4-hours. The queue resumes at the run level across sessions, as E13's did, so a
disconnect loses at most the run in progress.

## Where it lives

- **Notebook:** `notebooks/experiments/E15_main_run_h1_h2.ipynb`.
- **Statistics:** `src/statistical_analysis/main_run.py` (the curve area, the pooled contrast and
  the verdict rule), tested in `tests/test_main_run_stats.py`.
- **Earlier records it builds on:**
  - E13's record, `results/experiments/iteration-3-memory-and-curve/E13-17ab8db-818f76f0-pilot/`;
  - `docs/decision-2026-12-17-step-level-credit.md`;
  - `docs/findings-2026-12-16-step-level-credit.md`;
  - E14's design (branch `feat/hyperparameter-tuning`, `notebooks/explore/README.md` there).

## Note added after the run (2026-12-18)
E15 ran as decided here: the start and all 10 runs, in one T4 session (the queue ran from 22:20 UTC
on 2026-12-17 to 17:04 UTC on 2026-12-18). Every gate passed in every run, the health stop passed after B40, I40
and U40, and every cell's source was the same as at the link commit `3682f35`. The record is
`results/experiments/iteration-3-memory-and-curve/E15-f8c706a-d29714d5-main/`. The text above is
unchanged.

**The verdicts, by the rule above:**

| Hypothesis | D (95% interval) | Bar | Verdict |
|---|---|---|---|
| H1 | M_B − M_I = 8.25 − 7.36 = 0.89 (0.63 to 1.16); arm I wins 0.8 points more | 0.82 | *supported* |
| H2, first half | A_B − A_I = 8.54 − 8.41 = 0.13 (−0.15 to +0.41) | 0.43 | *no gain as large as the bar* |
| H2, second half | A_U − A_I = 8.27 − 8.41 = −0.14 (−0.48 to +0.21) | 0.41 | *no gain as large as the bar* |

**How the design held up:**
- **Precision.** The seed spread of test M came out at 0.16 moves, not the 0.36 that sized the
  run, so H1's interval was ±0.27 instead of ±0.60. The curve area spread more than planned (0.17
  against 0.12), so H2's intervals were ±0.28 and ±0.34 instead of ±0.20 and ±0.25; both still
  lie below their bars by the rule above. The first half's lies only 0.018 below: under the other
  interval methods the record applies to H1 (Welch, Bonferroni, arms B and I alone), or with any
  one of 9 of the 10 runs left out, it reads *inconclusive*. The verdict of record stays the
  rule's.
- **H1 just clears its bar.** The gain is 10.8% of arm B's M, with an interval of 7.6% to 14.1%.
  The interval excludes 0 under every method the record tried, but not gains below 10%. As this
  record says, at a true gain exactly at the bar *supported* has a 50% chance. The intervals
  cover new training seeds on these 500 test games. Allowing for a new draw of test games as well
  gives 0.59 to 1.19. On the dev games the gain at update 60 is 5.7% of arm B's dev M.
- **What the design could not rule out, as measured:** arms I and U moved three to four times
  further from the start than arm B (KL over the last third 0.054 and 0.045, against 0.014), the
  push this record names under "The bonus is not centred under `sv_task`". There is no arm S.
  No measure separated arm U from arm I (2 runs of arm U), and arm U shares that push, so it
  cannot tell the two readings apart. The record weighs these readings.
- **The predictions.** H1's prediction (*no*) failed. Both of H2's held. 2 of the 4 arm B runs
  learned on the dev games (3 were predicted). The KL bound of 0.02 failed in all six runs of arms
  I and U.
- **E14's test of H1, side by side (a description, never pooled).** With per-game credit and
  otherwise this setting (λ = 1, c = 0.05, 2e-5, 60 updates, the same 500 test games), E14's 10
  pairs found no gain as large as the bar: D = −0.06 (−0.32 to +0.21), against a bar of 0.85.
  Its record is `E14-c43aa2b-f21c0a69-pilot`, on `feat/hyperparameter-tuning`. The two differ in
  credit, seeds, GPUs, code and design. Side by side they suggest that the bonus lowered M only
  when credited per move. M4 was adopted by this decision, chosen at learning rate 0 for its
  promise to separate the arms, so H1's support holds for that choice of credit.
