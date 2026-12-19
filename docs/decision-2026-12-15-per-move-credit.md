# Decision (2026-12-15): screen credit per move before changing the trainer

**Status.** Closed. The screen ran in iteration 3, as the second runs of E10 and E11, both on
2026-12-15. Neither method passed the bar. So per-move credit is not adopted, and the
changes to the arms described below, which were planned only for a pass, do not apply. No
setting in `configs/experiments/shared.json` changes.

## In short

Today GRPO gives every move of a game the same credit: one advantage, computed from the game's
total reward. We decided to test giving each move its own credit instead, which the literature
calls per-move (or per-turn) credit. We expected it to help with both problems iteration 3
measured: updates that carry almost no consistent signal, and arm I making nearly the same
update as arm B.

We tested it before writing any trainer code, as new runs of the diagnostic notebooks E10 (on a
CPU) and E11 (on a T4), against a bar fixed in advance. Had a method passed, every arm would have
trained with per-move credit, and one arm would have been added: I-game, arm I's reward with
today's per-game credit.

Neither method passed:
- **E10** found that states recur often enough for the GiGPO method (M2). But at the level of
  advantages, neither method makes arm I's update differ from arm B's.
- **E11** found, in real gradients, that neither method raises the signal either. Any gain in
  ρ₈ is at most about 0.05, and arms I and B still make the same update.

So the trainer stays as it is, no arm is added, and H1 and H2 stay as written, with per-game
credit for every arm. What to do next about the signal and the separation of arms I and B goes
to iteration 3's team decision.

## Why: the problem we were in

Before the screen, iteration 3 had found two separate problems at the hint start
(`results/experiments/README.md`, iteration 3):

1. **Almost no learning signal.** Two independent updates of 8 groups agreed only about 2% at
   temperature 1 (ρ₈ = 0.02 pooled over E4 and E11's first run, interval −0.05 to 0.09). No
   cheap lever reached the screen's target of ρ₈ = 0.5. A larger learning rate would mostly make
   the noise larger.
   - E11's second run later measured 0.125 at temperature 1 on the same games. At this sample
     size a single draw is weak evidence. Pooled over the three draws, ρ₈ is between 0.03 and
     0.09, depending on how the draws are weighted. Either way it is far below 0.5.
2. **Arms I and B make the same update.** Their gradients have a cosine of 0.999 on the same
   samples. The arm-separation report (`docs/findings-2026-12-13-arm-separation.md`) found the
   reason: at the hint start, 93.9% of won games resolve all uncertainty, against 0.9% of lost
   games. So the information a game gathers mostly repeats whether it won. Without separation,
   the main runs could not tell the information bonus apart from the speed baseline, however
   well training worked.

One habit stays nearly unpunished. With 2 candidates left, the start policy asks about 1.9
questions per game that cannot tell those two apart (E11's first run, at T = 1), and each costs
only c = 0.01. One advantage per game cannot point at those moves, because every move of the
game gets the same credit.

## The idea: credit for each move

This takes up the direction the literature review set out as its Step 2
(`docs/findings-2026-12-14-literature-review-no-learning.md`). Its most consistent advice for
multi-turn agents is to give each move its own credit. The game makes this cheap: it gives
exact per-move quantities (the bits a question rules out, the candidates left), so no learned
reward model or critic is needed.

**Why it could have helped the signal.** A wasted question and the question that found the
animal would get different credit, even within one game. The update could then push on the
decisions that matter instead of on whole games.

**Why it could have helped the bonus: the shaping argument.**
- Arm U's bonus, summed over a game, is the bits ruled out from start to end. That sum depends
  only on the game's final set of candidates. In the language of reward shaping (Ng et al.,
  1999; the review's reference [26]), it is *potential-based*. Such a bonus cannot change which
  play is best; it can only change how fast that play is learned. Arm I's bonus is nearly the
  same, with a discount on later moves.
- Summed into one return, as today, the bonus collapses into a reward on the final state, which
  at the hint start mostly repeats the outcome. Paid per move, as reward-to-go, it could give
  credit to the question that earned it. This was the reason to expect per-move credit to give
  the bonus a way to act.

**What this meant for the hypotheses.** H1 says arm I lowers the move count M (by at least 10%)
without costing wins, against arm B. H2 says the bonus speeds up learning, and that the
discounted bonus (I) beats the undiscounted one (U). By the argument above, a bonus that cannot
change the best play acts mainly through learning speed. So H2 was the natural test, and H1's
lower M would have to come from faster learning within the fixed number of updates. The
argument still holds with per-game credit kept. The screen's finding is that, at λ = 0.2,
paying the bonus per move did not give it enough weight to change the update.

## What we expected before committing (2026-12-15)

These were expectations, not measurements. They are recorded here as they stood before E10's
second run.

1. **Signal.** Per-move credit would raise ρ₈ above per-game credit on the same games. This is
   what the literature most consistently reports for multi-turn agents.
2. **Separation.** Paying the bonus on the move that earned it would make arm I's update differ
   from arm B's. The target was a distinct share of at least 0.01, against about 0.002 under
   per-game credit. (The distinct share is 1 − cos² between the two arms' updates: the part of
   one that the other cannot reproduce.)
3. **States recur.** Sibling games share their target, and with 2 candidates left the policy
   repeats questions that rule nothing out. So moves from the same set of remaining candidates
   would be common, which the GiGPO method (M2) needs.
4. **M1 would be the noisier method.** At the same move number, sibling games are usually in
   different states, so comparing them mixes different situations.

E10's three predictions (in its question card) put expectations 2 and 3 into numbers. The bar
(below) was set so that a method must meet expectations 1 and 2 together.

**How they fared** (details in the two sections on the runs, below):
- expectation 3 held;
- expectations 1 and 2 did not hold;
- expectation 4 was not supported.

## Options considered, and what was chosen

| Question | Options | Chosen | Why |
|---|---|---|---|
| Keep the hypotheses? | Keep H1 and H2, or restate them | Keep both as written | Your decision |
| How many new arms? | — | At most one | Your decision (cost of the main runs) |
| Where does per-move credit go? | (1) every arm, plus one arm with today's credit; (2) only a new arm | (1) | With (2), the new arm against B would change the reward and the credit at once, so it could not support H1. And H1 and H2 would still be tested where the signal is near zero and I ≈ B, so they would likely come out null |
| How does each move get its credit? | M1: a move-number baseline; M2: anchor states (GiGPO); method 3: the exact value of a state under the greedy controller | Screen M1 and M2 | M1 is the plain version of "reward each move". M2 is the literature's method built for GRPO, and it compares exactly the wasted questions above. Method 3 waits until both fall short: it assumes the greedy controller's values are close to the policy's own |
| When does the trainer change? | Now, or after a screen | After a screen | Per-token advantages mean overriding part of TRL's scoring, then E4's audit and new main-run pilots. A screen from saved data and real gradients costs a few hours |

## The arms a pass would have brought (not adopted)

No method passed, so these arms are not adopted. The table records the plan that a pass would
have set in motion.

| Arm | Reward (unchanged per game) | Credit | Role |
|---|---|---|---|
| B | success and move cost | per move | baseline for H1 |
| I | B plus the discounted information bonus | per move | H1 (against B), H2 |
| U | B plus the undiscounted bonus | per move | H2 (against I) |
| S | B plus arm I's bonus, shuffled within the group | per move | control: is it information, or just extra reward variation? |
| T | success only | per move | the abstract's reference |
| **I-game** (new) | as I | **per game** (today's) | I against I-game: does paying information per move matter? |

Every comparison among B, I, U, S and T would still have differed only in the reward, because
every arm would have been trained the same way. Only I against I-game would have differed in the
credit.

## Per-move rewards: the reward shaping that was screened

Each arm's total per game stays exactly what it is today. Only its split over the moves is new.
Game i plays moves t = 1 … m. Values: c = 0.01, λ = 0.2, δ = 0.95, H0 = 4 bits (16 candidates).

| Arm | Reward on move t |
|---|---|
| T | +1 on a winning guess, else 0 |
| B | −c on every move; +1 on a winning guess; on a loss's last move, also −c·(21 − m), so that every loss costs 21 moves |
| I | B's, plus λ·δ^(t−1)·ΔH_t/H0, where ΔH_t is the bits move t's answer ruled out (0 for anything but a new, valid question) |
| U | as I with δ = 1 |
| S | B's, plus the group's per-move information payments of arm I, dealt at random over the group's moves that could earn one |

- **Checked on real data.** On all 768 samples of each of E11's two runs, the per-move rewards
  add up to the stored returns, for arms I and B (a gate in E10 and in E11).
- **Arm S's definition is the least certain one.** It keeps the amount and the spread of the
  bonus, but breaks the link between a question and what it revealed. It is defined, not
  implemented: the screen covered only arms I and B.
- **Arm T changes only through its baseline.** It has no per-move reward except the win.

Each move's credit is computed from its *reward-to-go*, the rewards from that move on, without a
discount, in groups of 4, and without dividing by a standard deviation (E4's choice):
- **per-game** (today's): every move gets the game's return minus the group's mean return;
- **M1:** each move's reward-to-go minus the mean over the group's games still playing at that
  move number, itself included. A move only one game reached gets 0;
- **M2:** today's per-game advantage, plus the move's reward-to-go minus the mean over the
  group's moves made from the same set of remaining candidates. Repeats within one game are
  pooled with the rest. A state reached only once adds nothing.

The full definitions are in `notebooks/experiments/README.md`, section 4, "Per-move credit".

## The bar

A method passes at a temperature if, on all groups, both hold:
- **Signal:** for arm I and for arm B, ρ₈ under the method minus ρ₈ under per-game credit, on
  the same games, has a paired 95% interval above 0;
- **Separation:** the distinct share between arms I and B under the method is at least 0.01.

Both are needed. A method that raises the signal but leaves I ≈ B would make training work
without letting the main runs answer the research question.

## What E10's second run found (2026-12-15)

Record: `results/experiments/iteration-3-memory-and-curve/E10-20261215T201144Z-906ab6b-pilot/`. It
read E11's first-run logs (48 training games, 8 plays each, at T = 1.0 and 1.3), on a CPU.

- **Expectation 3 holds: states recur.** 82% of moves after the first start from a state that
  another move of their group also starts from, and 98% of moves with 2 candidates left. So E11
  kept M2.
- **Expectation 2 does not hold at the level of advantages.**

  | Credit | Distinct share, T = 1.0 | T = 1.3 |
  |---|---|---|
  | per-game | 0.0017 | 0.0015 |
  | M1 | 0.0060 | 0.0032 |
  | M2 | 0.0015 | 0.0012 |

  M1 raises it about 3.5-fold, but stays below 0.01. M2 does not raise it.
- **An explanation that fits the numbers (not a measured cause).** The reward-to-go has no
  discount, so every move's credit still carries the game's outcome: +1 for a win, −0.21 for a
  loss. Arm I's bonus over a whole game is at most λ = 0.2. Paying it per move changes *where*
  the credit lands, but not what it is mostly made of: the outcome, which both arms share. This
  revisits the arm-separation report's finding in a new setting: the bonus still repeats the
  outcome.
- **E10 could not test expectations 1 and 4.** It measures advantages, not gradients, so it
  cannot measure ρ₈ under per-move credit. E11's second run tested them.

## What E11's second run found (2026-12-15)

Record: `results/experiments/iteration-3-memory-and-curve/E11-20261215T203138Z-ac4acad-pilot/`. It
played a new draw of samples of the same 48 training games, 8 plays each, at T = 1.0 and 1.3. It
computed real gradients at learning rate 0, on a T4.
- All five of its gates passed.
- Independent code reproduced its per-move numbers from the saved gradients.

**Neither method passes the bar, at either temperature.** Both halves of the bar fail every time.

**Expectation 1 does not hold: per-move credit does not raise the signal.** The table gives ρ₈
on all groups of 4, for arm I; arm B is within 0.01 of it. The *gain* of a method is its ρ₈
minus per-game credit's ρ₈, on the same groups.

| T | Per-game | M1 | Gain of M1 (95% interval) | M2 | Gain of M2 (95% interval) |
|---|---|---|---|---|---|
| 1.0 | 0.125 | 0.122 | −0.002 (−0.059 to +0.054) | 0.099 | −0.026 (−0.083 to +0.031) |
| 1.3 | 0.071 | 0.083 | +0.012 (−0.027 to +0.051) | 0.077 | +0.006 (−0.015 to +0.027) |

- Every interval contains 0, for arm I and for arm B.
- The gains are paired on the same samples, so their intervals are narrow. From one draw of 48
  games, this is fairly firm evidence against a gain larger than about 0.05. It is not evidence
  against a smaller one.
- A gain of 0.05 would not matter much against a target of 0.5.

**Expectation 2 does not hold in the gradients either.**

| Credit | Distinct share, T = 1.0 | T = 1.3 |
|---|---|---|
| per-game | 0.0006 | 0.0006 |
| M1 | 0.0017 | 0.0008 |
| M2 | 0.0007 | 0.0007 |

All are far below 0.01, as E10 predicted.

**Expectation 4 is not supported.** M1 was no noisier than M2. Its ρ₈ was no lower than M2's:
0.122 against 0.099 at T = 1.0, and 0.083 against 0.077 at T = 1.3. The two were not compared on
a paired interval.

**Why so little changes** (found after the run).
- Per-move credit barely turns the update. For each arm, the check compares the update of the
  whole batch under M1 or M2 with the update under per-game credit.
- At T = 1.0 their cosine is 0.98: only 3–4% of the update is a new direction. At T = 1.3 the new
  part is 12% for M1 and 3% for M2.
- A likely reason is E10's explanation (above): every move's reward-to-go still carries the
  game's outcome. The parts that differ between moves are small next to it: a move cost of 0.01,
  and at most 0.05 of bonus for a question asked with 2 candidates left. This explanation fits
  the numbers, but it is not a measured cause.

**E10's predictions.**
- Both distinct-share predictions held.
- The two predictions on the sign of the gain at T = 1.3 are not decided by the data: above 0
  for M2, and at or below 0 for M1. Both intervals contain 0.

**A finding beyond per-move credit: the hotter sampler's gain did not replicate.**
- On the same games, ρ₈ under per-game credit at T = 1.0 came out at 0.125, against 0.005 in
  E11's first run. At T = 1.3 it replicated: 0.07, against 0.10.
- Within the second run, T = 1.3 is not above T = 1.0.
- At T = 1.0 the signal sits in about 13 games. So one draw of 48 games is weak evidence for any
  single ρ₈ there.
- What replicated is that T = 1.3 doubles the share of groups with a win and a loss.

## What follows

E11's reading rule for this result reads: "Nothing rises: M1 and M2 do not fix the signal; method
3 or another design change goes to the team decision."

**Not adopted.** Per-move credit by M1 or M2 is not adopted. These were planned only for a pass,
and they do not happen:
- the trainer change (per-token advantages in `GameGRPOTrainer`), E4's audit of it, and the
  re-runs of E1, E5, E6 and E8;
- the I-game arm.

Every arm keeps per-game credit, and H1 and H2 stay as written.

**What goes to iteration 3's team decision** (`results/experiments/README.md`, "Where iteration 3
stands"):
- **Method 3.** It subtracts the exact value of each state under the greedy controller, so it
  takes more of the outcome out of each move's credit than M1 or M2 do. It is untested, and it
  assumes that the greedy controller's values are close to the policy's own. A discount on the
  reward-to-go is a cheaper variant in the same direction, also untested.
- **Separation needs a design change,** whatever is done about the signal.
  - If arms I and B still made the same update, the main runs would likely find no difference
    between them on either H1 or H2. This holds with per-game credit and with any per-move
    credit.
  - Such a result could not tell "the bonus does not help" apart from "this design cannot show
    it". So a signal lever alone would not be enough for the main runs.
  - Two changes are on the table:
    - **A larger λ.** E10's first run found that a larger λ raises the distinct share under
      per-game credit. Per-move credit at a larger λ could be screened on the saved logs, on a
      CPU, as a new E10 section, before E2's exploit checks.
    - **A bonus for average question quality** (`docs/findings-2026-12-13-arm-separation.md`,
      section 7), which repeats the outcome less.
- **Signal screens need more games.** At 48 games per temperature, ρ₈ at T = 1.0 cannot rank
  levers whose values differ by less than about 0.2.

## Costs and caveats

- **Nothing has been trained.** E10 and E11 measure one update at the start policy. Whether
  per-move credit would help over a whole run, as the policy changes, is not tested.
- **The screen rules out M1 and M2 as built, not per-move credit in general.** Both keep the
  whole outcome in every move's reward-to-go, use groups of 4, and were screened at the frozen
  λ = 0.2. Method 3, a discount, larger groups and a larger λ were not screened.
- **E10's comparison stood in for the gradients, and E11 checked it.**
  - E10 weights each move by its token count.
  - In E11's gradients the per-move distinct shares were lower than E10's: 0.0017 against
    0.0060 for M1, and 0.0007 against 0.0015 for M2, at T = 1.0. These come from different
    draws of samples.
  - Both levels agree that neither method reaches 0.01.
- **One gradient check is limited.** E11's weighted-gradient gate uses equal weights on every
  move, so it cannot see half-precision (fp16) rounding on small, uneven per-move weights. Such
  rounding would most likely blur the small per-move terms. That works against a gain, so it
  could hide a small one.
- **M1 gives no credit to a move only one game reached**, for example a losing game's last guess
  after its sibling games had all finished. That is part of M1's definition.
- **The bar is a screen, not a test.** Two methods, two temperatures and two arms were read
  without a correction for multiple comparisons. A correction would only make a pass harder, and
  no method passed without one.
- **Part of E10's input was seen before its run.** The notebooks' smoke tests use a real slice
  of E11's first-run logs (2 of the 48 games). Their values were seen during development, after
  E10's predictions were fixed; the predictions were not changed (E10's record, "Confidence and
  caveats"). None of E11's second-run data was seen before that run.

## Where it lives

- **Definitions:** `notebooks/experiments/README.md`, section 4, "Per-move credit".
- **Shared code** (tested): per-move rewards in `reward_design.rewards` (`move_rewards`), the
  credit methods in `rl_pipeline.advantages`, game replay in `game_environment.replay`, and
  per-token gradient weights in `rl_pipeline.gradients`. The screen used them; no trainer code
  uses them.
- **Notebooks:** `notebooks/experiments/E10_signal_screen_cpu.ipynb` and
  `notebooks/experiments/E11_signal_screen_gpu.ipynb`. Each question card holds its second run's
  predictions.
- **Commits:**
  - `906ab6b`: the code and the notebooks. E10's second run ran at it.
  - `ac4acad`: E10's record and E11's predictions. E11's second run ran at it.
- **Records:**
  - E10: `results/experiments/iteration-3-memory-and-curve/E10-20261215T201144Z-906ab6b-pilot/`;
  - E11: `results/experiments/iteration-3-memory-and-curve/E11-20261215T203138Z-ac4acad-pilot/`,
    with its `post_run_check.py`;
  - the central history: `results/experiments/README.md`, iteration 3.

## Revisited (2026-12-16)

This direction is revisited with a third kind of credit, M4. It credits each move with its
reward plus the change in the policy's own value of the state, so the game's later luck no
longer enters a move's credit. It is screened as E10's fifth run (CPU) and E11's fourth run
(T4). The reasons, and why method 3 is not built, are in
`docs/findings-2026-12-16-step-level-credit.md`. The definitions are in
`notebooks/experiments/README.md`, section 4, "Per-move credit". This decision stands for M1 and
M2.

## Revisited in training (2026-12-17)

E13 was built to train with M4, at three seeds per cell, and to give verdicts on learning and on
the separation of arms I and B. Its queue stopped at the partway check, before any M4 run:
runs of the same per-game cell differ too much for three seeds to settle either test. Whether
to test M4 at more seeds is an open team decision,
`docs/decision-2026-12-17-step-level-credit.md`. This decision still stands for M1 and M2.

## Revisited after E15 (2026-12-18)

The open team decision named above was taken on 2026-12-17: M4 became the credit rule of every
arm in the main run, E15 (`docs/decision-2026-12-17-step-level-credit.md`). This decision still
stands for M1 and M2. E15 (`results/experiments/iteration-3-memory-and-curve/E15-f8c706a-d29714d5-main/`) trained with M4 stably in all ten runs. With it, arm I
played the 500 test games in 0.89 fewer moves than arm B (95% interval 0.63 to 1.16), so H1 is
*supported*, just at its bar. M4 was not tested against per-game credit in training. E14, with
per-game credit, found no gain of arm I over arm B on the same test games (−0.06 moves, −0.32 to
+0.21; on `feat/hyperparameter-tuning`), a description beside E15 only. The text above is
unchanged.
