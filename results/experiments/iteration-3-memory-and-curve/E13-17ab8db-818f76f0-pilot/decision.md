# E13 decision record (queue 17ab8db-818f76f0-pilot; session 20261217T035058Z-17ab8db-pilot, mode pilot)

## Why this run
E13 asks whether M4, the per-move credit that gives each move its own share of the game's
reward, does two things in real training that per-game credit does not: improve learning
(fewer moves per game after 60 updates), and separate the arms (arm I's early questions differ
from arm B's more than under per-game credit). It is a diagnostic and decides no key.

What prompted it:
- E12's four runs trained arm B with per-game credit, one run per setting. Only c = 0.05 at
  learning rate 2e-5 learned by E12's rule (greedy dev M −0.74), and no setting cut the
  questions asked with 2 candidates left that rule nothing out.
- E10's fifth and sixth runs found, from saved games, that M4 singles out the question that
  separates the last two candidates (+0.165, against −0.010 for a wasted one). E11's fourth run
  found that in real gradients at learning rate 0, M4 about doubles ρ₈ (how far two independent
  updates agree), but the gain was not shown at 48 games, and the arms barely separate (distinct
  share 0.0039). By E11's rule M4 was set aside.
- The findings of 2026-12-16 (`docs/findings-2026-12-16-step-level-credit.md`) argued that
  per-game credit cannot single out the separating question, and that only training can show
  whether M4's sharper signal changes play.

E13 would be the first training with M4. It is a replicated 2 × 2: arm B or arm I, per-game
credit or M4, three training seeds each, all at c = 0.05, learning rate 2e-5 and 60 updates,
with λ = 1 for arm I. The card, its predictions, the verdict rule and the partway check were
committed in `48cf7f8`, before any run; the reviewed code is at `17ab8db` (`GIT_REF`). Stage 1
is the six per-game runs. Before any M4 run, the partway check asks whether three seeds can
settle either test. If neither can, the queue stops.

## Observed
Queue status: stopped at the check. Runs done: 6 of 12. Trained in this session:
['B_game-s0', 'I_game-s0', 'B_game-s1', 'I_game-s1', 'B_game-s2', 'I_game-s2']. Stopped early: the partway check stopped the queue: 3 seeds cannot settle either test.

The queue:
 order   cell  seed  stage status gates_passed  minutes                        session
     1 B_game     0      1   done         True 111.2090 20261217T035058Z-17ab8db-pilot
     2 I_game     0      1   done         True 111.7430 20261217T035058Z-17ab8db-pilot
     3 B_game     1      1   done         True 112.3847 20261217T035058Z-17ab8db-pilot
     4 I_game     1      1   done         True 112.0822 20261217T035058Z-17ab8db-pilot
     5 B_game     2      1   done         True 110.2994 20261217T035058Z-17ab8db-pilot
     6 I_game     2      1   done         True 112.2143 20261217T035058Z-17ab8db-pilot
     7   B_m4     0      2  to do         None      NaN                            NaN
     8   I_m4     0      2  to do         None      NaN                            NaN
     9   B_m4     1      2  to do         None      NaN                            NaN
    10   I_m4     1      2  to do         None      NaN                            NaN
    11   B_m4     2      2  to do         None      NaN                            NaN
    12   I_m4     2      2  to do         None      NaN                            NaN

Endpoints at update 60 (greedy dev play):
  cell  seed     M      E  gates_passed
B_game     0 8.090 0.7785          True
B_game     1 8.530 0.7514          True
B_game     2 8.225 0.7629          True
I_game     0 8.080 0.7770          True
I_game     1 8.085 0.7855          True
I_game     2 8.875 0.7159          True

Partway check: {"sd_M": 0.3606706715735744, "sd_E": 0.028542931512834734, "df": 4, "n_learning": 7, "n_separation": 13, "tests": [], "continue": false}

Final results: not yet
Runs whose gates failed: none

Queue predictions:
            name  observed op  threshold  passed
            sd_M    0.3607 >=       0.16    True
  learning_works       NaN ==       1.00   False
separation_works       NaN ==       1.00   False

Decides: no key in configs/explore/shared.json (a diagnostic).

## Interpretation
- **No verdict on M4. The queue stopped at the partway check, as the card's rule requires when
  three seeds can settle neither test.** The seed spread is how much runs of the same cell
  differ from each other, pooled over B_game and I_game (4 degrees of freedom). For greedy dev M
  at update 60 it is 0.36 moves, against the 0.16 that three seeds would need. For E, the mean
  EIG of the questions asked with more than 2 candidates left, it is 0.029 bits, against 0.008.
  With these spreads, a decisive test needs about 7 seeds per cell for learning and 13 for
  separation (planning numbers, at 80% power). No M4 run was trained, so M4 has still never
  been trained with.
- **The predictions.** The card predicted that the check would stop the learning test (a
  spread of at least 0.16 moves): that held. It made no prediction for the separation test,
  which stopped too: E's spread is 3.5 times its bar. The verdict predictions (both tests
  "work") were not tested; the notebook's table shows them as failed, with no observed value. Per run,
  4 of the 6 runs learn by E12's rule (B_game s1 and I_game s2 do not), and all 6 keep the KL
  over the last 20 updates at or below 0.02 (0.007 to 0.016). Every gate passes in every run,
  including the reproduction of E12's first update.
- **The stop is not a fluke of the small sample** (post-run check 1, not pre-registered). The
  95% interval of each spread, from its 4 degrees of freedom, is 0.22 to 1.04 moves for M and
  0.017 to 0.082 bits for E. Even at their low ends, learning needs 4 seeds and separation 6.
  Arm B's own spread, the smaller of the two cells', would still need 4 and 5.

What stage 1 shows about per-game training at c = 0.05 and 2e-5 (post-run checks in
`post_run_check.py`, with its output in `post_run_check_output.txt`; none pre-registered):
- **Runs of the same setting end far apart.** From the same start (greedy dev M 8.84), the six
  runs changed greedy dev M by −0.76 to +0.035 at update 60. Over the three seeds, the mean
  change of the two arms is −0.36 at update 20 (95% t interval over seeds −0.71 to −0.02), −0.41
  at update 40 (−0.72 to −0.09) and −0.53 at update 60 (−1.10 to +0.05). Three seeds, so weak
  evidence: on average the policy improves, but not every run shows it.
- **Arm B at this setting now has four runs.** With E12's third run, they changed greedy dev M
  by −0.74, −0.75, −0.31 and −0.615 at update 60: a mean of −0.60 (95% t interval −0.93 to
  −0.28). Three of the four learn by E12's rule. Two of them share their start, first update
  and game order (below), so the interval is somewhat too narrow.
- **The spread is in the length of won games, not in losses** (check 4). Every run turned 4 to
  9 of the start's 9 losses into wins, and that part varies little between seeds (spread 0.08
  moves). The change on the games won both at the start and at update 60 varies much more
  (spread 0.35): from −0.62 to +0.15. Averaging M over updates 40 and 60 hardly narrows the
  spread (0.33). So the runs end with different policies; it is not a noisy reading at one
  point.
- **One run shows how a policy can part ways** (check 5). Between updates 20 and 40, I_game s2
  switched its opening question from Q0 (hair) to Q7 (toothed): in 37 of the 200 dev games at
  update 20, 198 at update 40 and 166 at update 60. At update 60, Q7 was the more informative
  first question on the games it opened (EIG 0.97 bits, against 0.90 for Q0 on the 20 games
  the run still opened with it). But the games Q7 opened were longer (M 9.00, against 8.45),
  and their later early questions were less informative (E 0.716 against 0.741). These are
  different games, so the comparison is rough. That run's dev M did not
  improve (+0.035), and its E fell (−0.023). B_game s1 began the same switch (16 games at
  update 60). An interpretation: the start learned its later questions after Q0, so a policy
  that changes its first question asks later questions that fit less well.
- **Arms I and B do not differ under per-game credit** (check 3). Arm I minus arm B at update
  60, by seed, is −0.01, −0.45 and +0.65 moves in M, and −0.002, +0.034 and −0.047 bits in E.
  The means (+0.07 moves and −0.005 bits) have 95% t intervals of about ±1.4 moves and ±0.10
  bits, so three seeds say nothing about a difference of the size the card cares about. In
  both arms the early questions became a little more informative on average (E +0.025 for arm
  B, +0.021 for arm I).

The repeat of E12's third run (check 2):
- **The seed fixes the start, not the run.** B_game at seed 0 trains on the same training
  games, in the same order, as E12's third run. Its first update played all 32 games token for
  token the same (the gate). The second update played 31 of the 32 the same, the third all 32,
  the fourth 29, and from the fifth update on none. An interpretation: a tiny difference in
  floating-point arithmetic flips one sampled token, and from there the two runs sample
  different games. The difference could come from GPU arithmetic that is not bit-for-bit
  repeatable, or from the small differences between E12's and E13's code. One more run on the
  same code would tell the two apart.
- **The two runs reached the same greedy dev M by different paths.** E13 minus E12 is +0.25 at
  update 20, +0.14 at update 40 and −0.01 at update 60 (95% interval over dev games −0.33 to
  +0.30). At update 60 they played 97 of the 200 dev games move for move the same. Their E
  differs at every point, by +0.015 to +0.021 bits, with intervals over dev games entirely
  above 0.

What this means for comparisons of single runs (an interpretation):
- An interval over dev games covers the choice of games, not the run. Two runs of the same
  setting, here even of the same seed, differ by more than such an interval allows (E, above).
- Across seeds, one run's greedy dev M at update 60 varies with an sd of about 0.36 moves. So
  the difference between two single runs varies with an sd of about 0.51 moves, the size of the
  effects the project has looked for. E12 compared its four settings with one run each. Its
  effect of c at 2e-5 (−0.56 moves at update 60, against the control) is about one such sd.

## Alternative explanation
- **M4 runs might spread less than per-game runs** (the card's caveat: the check reads the
  per-game cells only). A sharper per-move signal could make runs agree more. Nothing here
  measures that. Even if M4 runs spread half as much, the learning test would need about 5
  seeds per cell.
- **The pooled spread leans on one run.** Without I_game s2 the spread would be smaller. But
  arm B's own spread (0.23 moves, from three runs that all behaved normally) would still need 4
  seeds. And every gate of I_game s2 passed: its rewards, learning rate, seeds and advantages
  match its cell, and its KL (0.004, 0.019 and 0.016 by window) is like the other arm I runs'.
  Its switch of opening question is a change in the policy, not a fault in the measurement.
- **60 updates at 2e-5 may be too early.** Runs might come together over a main run of 150
  updates, or drift further apart. E13 cannot say.
- **E12's third run and B_game s0 may differ for a reason other than arithmetic.** The
  per-game training path was not meant to change between the two code versions: in every run
  the logged advantages match TRL's (a gate), and the first update matched exactly. A second run
  of the same code would settle it. Either way, a tiny numerical difference grew into a
  different run within a few updates.

## Next step, and the notebook that owns it
- **By the card's reading rule** for a stop at the check: report the spread and the seeds each
  test would need (above); whether a larger queue is worth its cost is the team's call. The
  team decision is drafted in `docs/decision-2026-12-17-step-level-credit.md` (open), with the
  options and what each would cost. A learning test alone, at 7 seeds per cell, is 22 more runs
  (about 41 T4-hours) if stage 1's six runs are kept; the separation test, at 13 seeds, is 46
  more (about 86 T4-hours). The draft recommends setting M4 aside: untested in training,
  because a decisive test costs more than it is likely to return. The team accepts or changes
  it.
- **Stage 1 also informs two other decisions:**
  - the re-pricing draft (`docs/decision-2026-12-16-reward-pricing.md`, open) gets a dated
    note. The cheaper form of its option B, c0.05_lr2e-5 at more seeds, is now done: that
    setting learns at seed 2 and not at seed 1. The control at c = 0.01 still has one run;
  - E8 (seed variance) gets the first measured seed spread at the hint start: 0.36 moves in
    greedy dev M and 0.029 bits in E, after 60 updates at c = 0.05 and 2e-5.
- **A dated note goes to the end of E12's third run's record:** E13 repeated it at seed 0 and
  reached the same dev M at update 60 by a different path.
- **Edits to the notebook: none.** Every session opened it from the link at `7232195`, with
  `GIT_REF` `17ab8db`. Every cell's source in the executed notebook is the same as at
  `7232195` (checked after the run). The session settings were at their defaults
  (`SESSION_BUDGET_MIN` 720, `RETRY_FAILED` false), and the whole stage ran in one session.
  `environment.json` shows `git_dirty: false`. No prediction, gate or rule was changed after
  the data were seen. This record's open sections were filled in after the run (2026-12-17),
  and the saved notebook's decision cell, its source and its printed output, holds the filled
  record. The Observed section is as the notebook printed it.
- **Values that differ between the record and `summary.json`:** none. Both show the verdict
  predictions as failed with no observed value; they were not tested.
- **Decides:** no key in `configs/explore/shared.json` (a diagnostic).

## Confidence and caveats
- **The stop is firm.** It follows the pre-registered rule, and it holds at the favourable end
  of the spreads' intervals.
- **Everything else is descriptive and rests on three seeds per cell.** The means over seeds
  have wide t intervals (t = 4.30 with 3 seeds), and the checks were chosen after the data.
- **E rests on few questions.** It averages the EIG of the questions asked with more than 2
  candidates left, only a few per game, so one changed opening question moves it a lot.
- **Greedy play only.** The measures are greedy play on the 200 dev games, the whole dev split.
  Sampled play is in the notebook's tables but was not analysed further.
- **Time and memory.** The six runs took 110 to 112 minutes each, 11 hours 10 minutes in all,
  in one Colab session on a T4. Updates took 86.5 to 88.3 s on average. Peak GPU memory
  allocated was 7.92 to 7.97 GiB in every run, with no memory error. The memory reserved by
  PyTorch's allocator peaked at 14.37 GiB, the largest over the six runs of the session's one
  process.

## Note added after the record (2026-12-17)
- **E13 is closed.** The team did not run its stage 2. In its place, the main run E15 tests H1
  and H2 with M4 credit in every arm (`docs/decision-2026-12-17-main-run.md` and
  `docs/decision-2026-12-17-step-level-credit.md`).
- **What E15 takes from this run:** the setting (c = 0.05, 2e-5, λ = 1, 60 updates), the code,
  the start that E15's first item must reproduce (greedy dev M 8.84 and probe EIG 0.5866 on the
  same games), and the seed spread that sizes E15 (0.36 moves in greedy dev M at update 60, and
  0.12 in the area under the dev learning curve).
- **What E15 reads from this run:** section 5 of E15 compares its M4 runs with this run's six
  per-game runs, from their `summary.json` files in this folder, as a description only.
- **The text above is unchanged.**

## Note added after E15 (2026-12-18)
- **E15 measured the seed spread again, with M4 credit** (record
  `E15-f8c706a-d29714d5-main`, pooled over arms B, I and U, 7 degrees of freedom). Greedy dev M at
  update 60 spreads 0.30 moves, close to the 0.36 measured here. Test M over the 500 test games
  spreads 0.16 moves (95% interval 0.11 to 0.33), less than half as much by the estimates, though
  not firmly. Part of the difference is the number of games: runs of one arm differ game by game,
  on the same games, by about 0.14 moves in M on the 200 dev games and about 0.10 on the 500 test
  games, and that is part of the seed spread. So the spread measured here, on the dev games,
  overstated the spread of M on the test games, and E15's H1 interval came out at ±0.27 moves
  instead of the planned ±0.60.
- **E15 compared its M4 runs with this run's per-game runs,** as a description only: greedy dev M
  at update 60, per-game minus M4, is −0.05 for arm B (−0.72 to +0.62) and +0.49 for arm I (−0.16
  to +1.13).
- **E14 compared the arms with per-game credit at ten pairs** (record
  `E14-c43aa2b-f21c0a69-pilot`, on `feat/hyperparameter-tuning`): arm B minus arm I on the 500
  test games was −0.06 moves (−0.32 to +0.21). That is the per-game evidence on H1; this run's
  three seeds per arm could not settle it.
- **Memory.** The trainer never resets its peak memory counters, and the six runs here shared one
  process. So each run's peak of 7.92 to 7.97 GiB allocated is the session's largest so far, as
  its reserved peak is.
- **The text above is unchanged.**

## Note added after E14 (2026-12-18)

E14's test of H1 trained arm B ten more times at this run's setting with per-game credit (its own
code; seeds 11 to 14 on T4s and 61 to 66 on an L4; record
`results/explore/iteration-3-memory-and-curve/E14-c43aa2b-f21c0a69-pilot/`).
- **The seed spread replicates.** Over those ten runs, greedy dev M at update 60 has an sd of 0.37
  moves, against the 0.36 measured here. On the 500 test games, test M has an sd of 0.27 for arm B
  and 0.35 for arm I, and the difference within a pair varied by 0.37.
- **Learning by the rule is rarer than this run's three seeds suggested.** 2 of the 10 runs pass
  Eq. E12.3's bar on the dev games (mean change −0.20, −0.47 to +0.06), while M on the 500 test
  games fell by 0.50 (−0.69 to −0.31).
- E14's search found no setting that its model judged better than this one. The text above is
  unchanged.

## Note added in the final audit (2026-12-18)

The note above gives E14's interval for arm B on the dev games as −0.47 to +0.06. Unrounded it is
−0.4645 to +0.0605, so it rounds to −0.46. Nothing else changes, and the text above is unchanged.
