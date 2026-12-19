# Decision (2026-12-17, decided): test M4 at more seeds, or set it aside?

**Status.** Decided on 2026-12-17. It began as a draft for the team decision that E13's card names ("its outcome goes to a
team decision: whether the main runs use M4"). E13's queue stopped at its partway check, after
stage 1, so it gives no verdict on M4. By the card's reading rule, whether a larger queue is
worth its cost is the team's call. This document brings together what E13 found, what a
decisive test would cost, and the options. Nothing in `configs/experiments/shared.json` changes. The
section "The decision" near the end was left for the team to fill in. **Decided on
2026-12-17:** neither option A nor B as written. M4 becomes the credit rule of the main run, E15,
which tests H1 and H2 (see "The decision").

## In short

**The question.** M4 is per-move credit from the policy's own state values: each move gets its
reward plus the change in the average task reward still to come, by candidates left
(`notebooks/experiments/README.md`, section 4). Does it, in real training, (1) improve learning, or
(2) make arm I's early questions differ from arm B's more than per-game credit does?

**The result: no verdict.** E13 first trained the two per-game cells, arm B and arm I at three
training seeds each (c = 0.05, learning rate 2e-5, 60 updates). Runs of the same cell ended far
apart. The seed spread of greedy dev M at update 60 is 0.36 moves, and that of E (the early
question EIG) 0.029 bits. Three seeds settle a test only if these are at most 0.16 moves and
0.008 bits. So the queue stopped before any M4 run, as pre-registered. M4 has still never been
trained with.

**What a decisive test would take.** About 7 seeds per cell for the learning test (22 more runs,
about 41 T4-hours, if stage 1's six runs are kept), and about 13 for the separation test (46
more, about 86 T4-hours). Both are planning numbers from a spread measured with 4 degrees of
freedom. At the two ends of that spread's 95% interval, the learning test needs 4 to 36 seeds.

**Recommendation (for the team to accept or change).** Set M4 aside, and record why: it is
untested in training because a decisive test costs more than it is likely to return. Its
separation half had already shrunk to almost nothing in real gradients (E11's fourth run). Its
learning half would cost more GPU time than the re-run chain that the re-pricing decision would
start, and could still end inconclusive.

## What E13 found

From the record (`results/experiments/iteration-3-memory-and-curve/E13-17ab8db-818f76f0-pilot/`):
the partway check is pre-registered; everything after it comes from post-run checks
(`post_run_check.py` there), which describe the runs and decide nothing.

- **The check.** Seed spreads of 0.36 moves for M (95% interval 0.22 to 1.04) and 0.029 bits for
  E (0.017 to 0.082). Even at the low ends, learning needs 4 seeds and separation 6. Every gate
  passed in all six runs. 4 of the 6 runs learn by E12's rule.
- **Per-game training at c = 0.05 and 2e-5 improves play on average, but not in every run.** The
  six runs changed greedy dev M by −0.76 to +0.035 at update 60, from the same start (8.84). Over
  the three seeds, the two arms' mean change is −0.41 at update 40 (95% t interval over seeds
  −0.72 to −0.09) and −0.53 at update 60 (−1.10 to +0.05).
- **The spread is in the policies, not in the measurement.** Every run turned 4 to 9 of the
  start's 9 losses into wins, with little spread between seeds. Almost all of the spread is in
  how much won games shortened (−0.62 to +0.15 moves). Averaging M over updates 40 and 60 barely
  narrows it (0.33 instead of 0.36). One run (arm I, seed 2) switched its opening question from
  Q0 to Q7, more informative on the games it opened. Its games then got longer, and its dev M
  did not improve.
- **A seed does not repeat a run.** E13's arm B at seed 0 repeats E12's third run: the same
  start, the same first update (all 32 games token for token), the same game order. From the
  second update the two runs parted, and from the fifth no training game was the same. They
  reached the same greedy dev M at update 60 (8.09 and 8.10) by different paths.
- **Arms I and B do not differ under per-game credit** at λ = 1: means of +0.07 moves in M and
  −0.005 bits in E, with 95% t intervals over seeds of about ±1.4 moves and ±0.10 bits.

## Why a test costs so much

The cost is in runs, not in measurement. Each cell's runs end with different policies, so a
better reading of each run (more points, the same 200 dev games read differently) would not
narrow the spread much. Only more runs would. Each run is about 112 minutes on a T4, and a
session of the queue's default 12 hours holds about 6 runs (stage 1's six took 11 hours 10
minutes).

| Test | Seeds per cell | Runs in all (more, if stage 1 is kept) | T4-hours in all (more) |
|---|---|---|---|
| Learning (smallest effect 0.5 moves) | 7 | 28 (22) | about 52 (41) |
| Separation (smallest effect 0.05 bits) | 13 | 52 (46) | about 97 (86) |
| Learning, if M4 runs spread half as much as per-game runs (unknown until M4 runs exist) | 5 | 20 (14) | about 37 (26) |
| Learning, for a smallest effect of 1 move | 4 | 16 (10) | about 30 (19) |

The last row is cheap, but a gain of 1 move within 60 updates is twice what per-game training
itself gained (about 0.5 moves), so it is an unlikely effect to test for.

**A larger queue needs two things first:**
- a team decision on more seeds (`seeds.sampling` in `shared.json`);
- a new queue. The queue's identity covers its configuration, so more seeds start a new queue.
  Keeping stage 1's six runs means copying them into the new queue's store, as a named step.

## Options

| Option | What happens next | For | Against |
|---|---|---|---|
| **A. Set M4 aside** (recommended) | The central history records M4 as untested in training, with the cost of a test. H1 and H2 keep per-game credit | No more GPU time. The separation half is already answered in real gradients (distinct share 0.0039, E11's fourth run). Stage 1 already serves the re-pricing decision and E8 | M4's effect on learning stays unknown. A real gain in learning speed would be missed |
| **B. Learning test at 7 seeds** | A new E13 queue: per-game cells at seeds 3 to 6, and M4 cells at seeds 0 to 6, with a check after the per-game runs | The only way to a verdict on learning | About 41 T4-hours, several times the re-run chain that re-pricing would start (E2, then one run each of E4, E5, E6 and E8); 7 seeds may still be too few (4 to 36); no answer on separation |
| **C. A cheaper look first** | One more E11 run at learning rate 0, with 96 new games and only the h and `B_sv` blocks (about 70 minutes on a T4, E11's fourth-run record), pooled with that run | Shows whether M4's gain in ρ₈ (+0.064, SE 0.052) is real, for about 1 T4-hour | Does not answer the training question: a better signal per update does not show that runs learn faster. E13 shows runs differ a lot for other reasons |

**Recommendation: A.** The reasons:
1. **Separation** is H1's main obstacle, and M4 does not address it. Its separation at the
   advantage level (0.083) shrank to 0.0039 in real gradients (E11's fourth run), and a test in
   training would need about 13 seeds per cell. The remaining candidates for separating the
   arms are reward forms (E10's fourth run), not credit rules.
2. **Learning** already happens at c = 0.05 with per-game credit: about 0.5 moves on average in
   60 updates (stage 1). M4 would have to add 0.5 moves more to count, and a test of that costs
   about 41 T4-hours and could still end inconclusive.
3. **Stage 1's main value is already in hand:** the first measured seed spread (for E8), and
   three more runs at c = 0.05 for the re-pricing decision.

**What would change it.** If the main runs turn out to be limited by learning speed (for
example, if E6 at c = 0.05 shows a flat curve after 150 updates), M4's learning test becomes
worth its cost. Option C is then a cheap first step.

## The decision

- **M4:** another choice, D. M4 (the `sv_task` form) is the credit rule of every arm of the main
  run, E15. There is no separate test of M4 against per-game credit.
- **E13:** closed at its partway check. Its stage 2 (the M4 runs at seeds 0 to 2) will not run.
- **Decided by, and when:** the team, on 2026-12-17.

**Why the team chose D.** The project is wrapping up, and the remaining budget is 16 to 18
T4-hours. Option B would need about 41 T4-hours, more than twice that, for a question about the
trainer, and could still end inconclusive. Option A would leave the guided-GRPO direction
without an answer. Option D revisits the direction that option A set aside, with a question that fits the budget: with M4 as
the credit rule, do H1 and H2 hold? That question compares arms, not credit rules. E13's measured
spread shows that 10 runs can answer it (`docs/decision-2026-12-17-main-run.md`).

**What D gives up.**
- M4's own effect on learning, against per-game credit, stays untested. E15's record compares its
  M4 arms with E13's per-game runs on the dev games as a description only (different seeds and
  sessions, and pilot data).
- M4 has never been trained with. E15 stops after its first run if M4 breaks training (its
  "health stop").
- Under `sv_task`, arm I's bonus is paid on each move, so a verdict on H1 reads "with the bonus
  credited per move".

## Also from E13's stage 1 (for other decisions)

- **Re-pricing** (`docs/decision-2026-12-16-reward-pricing.md`, open; a dated note is added
  there). Arm B at c = 0.05 and 2e-5 now has four runs, counting E12's third run. Three of them
  learn by E12's rule (seed 1 does not), with a mean change at update 60 of −0.60 (95% t
  interval over runs −0.93 to −0.28). The control at c = 0.01 still has one run.
- **E8** (seed variance) gets the first measured seed spread at the hint start: 0.36 moves in
  greedy dev M after 60 updates at c = 0.05 and 2e-5.
- **Comparisons of single runs.** An interval over dev games covers the choice of games, not the
  run: two runs of the same setting, even of the same seed, differ by more than such an
  interval allows. A difference between two single runs varies with an sd of about 0.51 moves,
  which is the size of E12's effect of c. Any comparison of settings needs several runs each.

## Costs and caveats

- **The spread comes from three seeds per cell** (4 degrees of freedom), so the seeds each test
  needs are rough. The stop itself holds even at the favourable end of the spread's interval.
- **M4 runs might spread differently** from per-game runs. The check could only use the per-game
  cells.
- **60 updates at 2e-5 are 40% of a main run.** Runs might come together, or drift further apart,
  over 150 updates.
- **The post-run checks were chosen after the data.**

## Where it lives

- **Notebook:** `notebooks/experiments/E13_per_move_credit_in_training.ipynb`. Its card, predictions,
  verdict rule and partway check were committed in `48cf7f8`; the queue ran the code at `17ab8db`
  (`GIT_REF`), with every session opened from the link at `7232195`.
- **Record:** `results/experiments/iteration-3-memory-and-curve/E13-17ab8db-818f76f0-pilot/`, with
  its `decision.md`, executed notebook, `post_run_check.py` and the six runs' summaries.
- **The queue's store:** `egrpo-shared/E13/17ab8db-818f76f0-pilot/` (`progress.json`,
  `check.json`, one zip per run, the session zip).
- **The central history:** `results/experiments/README.md`, iteration 3.
- **Earlier documents it builds on:**
  - `docs/decision-2026-12-15-per-move-credit.md` (closed for M1 and M2);
  - `docs/findings-2026-12-16-step-level-credit.md` (the case for M4);
  - E10's fifth and sixth runs and E11's fourth run (M4 at the advantage level and in real
    gradients at learning rate 0).

## Note added after E15 (2026-12-18)
E15, the main run, trained every arm with M4 (`sv_task`), the first training with M4 (record:
`results/experiments/iteration-3-memory-and-curve/E15-f8c706a-d29714d5-main/`). The text above is
unchanged.
- **M4 trains stably at this setting.** In all ten runs (arms B, I and U, 60 updates at c = 0.05
  and 2e-5), every gate passed, M4's own gates included: every value rested on at least 30 moves,
  and every game's credits added up to its return minus V at its start.
- **With M4, the bonus separated the arms.** Arm I's test M ended 0.89 moves below arm B's (0.63
  to 1.16), and H1 is *supported* by the main-run rule, just at its bar. Under per-game credit,
  E13's three seeds per arm could not tell the arms apart (arm I minus arm B +0.07 moves, with an
  interval of about ±1.4). E14's ten pairs, with per-game credit and otherwise E15's setting,
  found no gain on the same test games: arm B minus arm I −0.06 (−0.32 to +0.21), against a bar
  of 0.85 (`E14-c43aa2b-f21c0a69-pilot`, on `feat/hyperparameter-tuning`; a description beside
  E15, never pooled).
- **M4 against per-game credit is still untested.** As a description only (other seeds, sessions
  and code), greedy dev M at update 60, per-game (E13) minus M4 (E15), is −0.05 for arm B (−0.72
  to +0.62) and +0.49 for arm I (−0.16 to +1.13). With E14, this suggests that M4 helps arm I
  more than it helps arm B. It does not show it, and it does not show why: credit for information
  per move, and the push from a bonus that is not centred (next point), are both open readings.
  M4 was chosen at learning rate 0 for its promise to separate the arms, so H1's support holds
  for that choice of credit.
- **Under `sv_task` the bonus is not centred,** and arms I and U moved three to four times
  further from the start than arm B (KL). In arms I and U the credit per move has a mean of +0.10
  to +0.12, all of it from the bonus. The record weighs whether part of the gain comes from that
  push; arm S or a centred bonus under M4 would settle it, and neither was run.
