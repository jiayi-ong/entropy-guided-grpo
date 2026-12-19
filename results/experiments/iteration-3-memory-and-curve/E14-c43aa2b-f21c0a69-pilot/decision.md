# E14 decision record: the test of H1 (search `c43aa2b-f21c0a69-pilot`)

*An independent review checked this record on 2026-12-18. It changed neither the search's choice
nor the verdict. Its corrections, and the answers to the questions under "Next step", are in "Note
added after the review (2026-12-18)" at the end.*

## Why this run

E14 was pre-registered on 2026-12-17 (central history, E14's entry in section 7). It has two parts.

The first part is an automatic search over arm B's training settings. It chose the default
setting: c 0.05, learning rate 2e-5, β 0.04 and temperature 1.0. When the search chose, the best
searched setting had a 39% chance of beating the default, and the choice rule required 80%
(`docs/findings-2026-12-18-e14-search.md`).

The second part, recorded here, is a paired test of H1 at that setting:
- **The runs.** Arm I (information bonus, λ = 1, δ = 0.95) and arm B were trained in pairs with
  per-game credit, for 60 updates each, on new seeds: T4 pairs 1 to 4 at seeds 11 to 14, and L4
  pairs 51 to 56 at seeds 61 to 66.
- **The measurement.** Each run then played the 500 test games greedily.
- **Blinding.** The run notebook hid every result from the sessions, so that no session would
  stop or go on because of a result.
- **Fixed in advance.** The verdict rule (Eq. E14.2) and the target of at least 6 pairs were set
  before the first pair.

**What prompted it.** No exploratory run had shown robust learning. E11 had also found that at
λ = 1 the two arms' updates barely differ at the start. So E14 first looks for a setting at which
arm B learns, then tests H1 there. This second part is a test, not a pilot.

**How the verdict was computed.**
- **The verdict of record.** It comes from the official `E14_analysis.ipynb`. It ran once on
  Colab, on 2026-12-18 at 21:12 UTC, at commit `c43aa2b` with no local changes. Its output and its
  executed notebook are in `analysis/20261218T211251Z-c43aa2b-pilot/`.
- **The review.** `notebooks/explore/E14_pairs_review.ipynb` reads the same runs from a local
  copy. It recomputes the verdict with the same function (`h1_verdict`) and the rules in
  `configs/explore/search.json`: a bar of 10% of arm B's M, a success margin of 2 percentage
  points, and a 95% t interval. It checks that its pairs and verdict equal the official ones, and
  then probes the verdict.
- **M** is the mean number of moves over the test games, with a loss counted as 21 moves. Lower
  is better.

## Observed

**The runs.**
- 20 runs, all finished at update 60, in 10 complete pairs: 4 pairs on T4s and 6 on the L4. The
  untrained start was measured once, on a T4: test M 8.976, with 94.0% of games won.
- Every check passed:
  - every zip matches the sha256 recorded when it was exported;
  - every run used commit `c43aa2b`, the default setting, and its planned seed, GPU type, reward
    and per-game credit;
  - every run's test M and success equal the means over its 500 game records;
  - every run played the same 500 test games.
- **Pairs that did not finish:**
  - Pair 5's arm B run stopped at update 35, and its arm I run never started.
  - Pair 57's arm B run began 2 minutes before the official analysis, and the user then stopped it
    early. No pair may be added after the analysis, so pair 57 is not part of this test.

  No finished run is left without a partner.
- A second session continued five runs from their last save: B-p02 (after update 40), B-p03
  (after 20), B-p04 (after 40), I-p03 (after 50) and I-p55 (after 50).
- **Cost of the 20 test runs:** 27.0 GPU-hours, about $3.83 (an estimate). A run took about 113
  minutes on a T4 and 60 on the L4. The official analysis puts all of E14 at 43.4 GPU-hours, about
  $6.47: the search took 16.2 hours, and the test 27.2 hours, the start included.

**The verdict (pre-registered).**

| Pair | GPU | M_B | M_I | Moves saved, D = M_B − M_I | Success, I − B (points) |
|---|---|---|---|---|---|
| 1 | T4 | 8.218 | 8.218 | 0.000 | −2.2 |
| 2 | T4 | 8.568 | 8.388 | +0.180 | +2.8 |
| 3 | T4 | 8.456 | 8.216 | +0.240 | −0.8 |
| 4 | T4 | 8.676 | 8.316 | +0.360 | +2.0 |
| 51 | L4 | 8.336 | 9.254 | −0.918 | −4.4 |
| 52 | L4 | 8.744 | 8.654 | +0.090 | +1.4 |
| 53 | L4 | 8.554 | 8.932 | −0.378 | −0.8 |
| 54 | L4 | 8.488 | 8.482 | +0.006 | +0.4 |
| 55 | L4 | 8.826 | 8.712 | +0.114 | −0.6 |
| 56 | L4 | 7.918 | 8.168 | −0.250 | −1.2 |

- Mean M: arm B 8.478, arm I 8.534.
- D = −0.056 moves, with a 95% t interval from −0.323 to +0.212 (9 degrees of freedom).
- The bar, 10% of arm B's M, is 0.848.
- Success changed by −0.3 percentage points.

**H1: no gain as large as 10%.** The whole interval lies below the bar. The official run and the
review give the same pairs and the same verdict, to 1e-9.

**Checks of the verdict.** These are descriptive. They were chosen after the files were opened.
- **Every part of the data gives the same verdict:**
  - T4 pairs only: +0.195 (−0.044 to +0.434);
  - L4 pairs only: −0.223 (−0.635 to +0.190);
  - without the 4 pairs that hold a resumed run (6 left): −0.242 (−0.636 to +0.153);
  - each pair left out in turn: the mean runs from −0.102 to +0.040, and the highest upper end is
    0.271.
- **GPU types.** The T4 pairs and the L4 pairs differ at the edge of the usual 5% level: Welch's
  t = 2.36, p = 0.051.
- **Tests that do not assume normal differences.** Arm I needed fewer moves in 6 of 10 pairs,
  more in 3, and the same in 1. Sign test p = 0.51; Wilcoxon signed-rank test p = 1.00.
- **The relative saving.** As a share of each pair's own M_B: −0.7% (−3.9% to +2.5%).
- **Success,** arm I minus arm B: −0.34 points (−1.85 to +1.17).
- **New games.** Re-drawing the 43 target animals as well as the pairs (a two-level bootstrap)
  gives −0.361 to +0.219. That interval is 0.58 moves wide, against 0.53 for the t interval.
- **A saving of at least the bar is rejected:** one-sided t = −7.64, p = 0.00002.
  - The largest saving consistent with the data is 0.212 moves (2.5% of M_B), or 0.161 (1.9%) as
    a one-sided 95% bound.
  - "No saving" is not rejected: two-sided p = 0.65.
- **Spread and power.**
  - The sd of D was 0.37 moves, less than the 0.51 the plan assumed.
  - With 10 pairs, a true saving of 0.37 moves (4.4%) would be found 80% of the time, and one as
    large as the bar almost always.
- **Pairing.** The pairing helped a little: M_B and M_I correlate 0.30 across pairs, so the paired
  standard error is 0.118 against 0.141 unpaired.

**Did the arms learn?** These are changes from the start, with 95% t intervals over runs.

| Measure | Arm B | Arm I |
|---|---|---|
| Test M, all 10 runs | −0.498 (−0.689 to −0.306) | −0.442 (−0.695 to −0.189) |
| Test M, the 4 T4 runs (the start's GPU) | −0.497 (−0.809 to −0.184) | −0.692 (−0.824 to −0.559) |
| Dev M at update 60, all 10 runs (200 dev games) | −0.202 (−0.465 to +0.061) | −0.115 (−0.522 to +0.292) |

- **Test M by GPU type.**
  - Arm B scored the same on both types: 8.478 on the L4 and 8.479 on the T4s.
  - Arm I scored worse on the L4 than on the T4s: 8.70 (sd 0.37) against 8.28 (sd 0.08).
- On the dev games, neither arm's change is clear.
- The area under the dev curve, B − I: −0.101 (−0.278 to +0.075). No rule applies.

**Where the arms differed.**
- **How D splits:** −0.045 moves from losses (−0.242 to +0.152) and −0.010 from the length of
  wins (−0.177 to +0.156).
- **Flips.** Over all pairs, 95 test games were won by arm I only and 112 by arm B only. On
  average, the two runs of a pair used the same number of moves in 39% of the games.
- **Early-question EIG, the quantity the bonus pays for:** arm B 0.746 bits and arm I 0.748, so
  I − B = +0.002 (−0.014 to +0.018). The start had 0.729.
- **Play with 2 candidates left:** unchanged between the arms.
- **Losses at the move limit:** two arm B runs had them (B-p04: 6, B-p54: 18), against one game
  in all of arm I.

**Training.**
- **Health is similar in both arms:**
  - entropy 0.564 for arm B and 0.560 for arm I in updates 41 to 60;
  - about 97% of training games won.
- **KL late in training.** Arm I's median KL in updates 41 to 60 is 1.29 times arm B's (0.89 to
  1.86). One update of I-p54 reached a KL of 0.93 (update 59).
- **The bonus's size.** It paid 0.86 per game on average, next to a move cost of −0.44. But within
  a group its sd was 0.041, against 0.164 for the task reward.
- **The distinct share,** 1 − cos²(A_I, A_B), on arm I's own training games. This is the part of
  arm I's advantage that arm B's cannot reproduce:
  - 1.4% in updates 1 to 20 (from 0.97% to 1.7% across runs);
  - 1.4% in updates 21 to 40;
  - 1.3% in updates 41 to 60.

  The arm-separation report measured 3.1% at the start. The rebuilt advantages matched the logged
  credit in all 20 runs.

**Resumed runs.** All five continued from their trained weights:
- KL just after each resume (0.007 to 0.028, a mean over 3 updates) matched KL just before it
  (0.004 to 0.016).
- KL at the first update after each resume was above 0. A restart from the first weights would
  give exactly 0 there, as every run did at update 1.
- Without their pairs the verdict is the same.

**Next to E13 and E15 (never pooled).**
- E13's three per-game pairs at the same setting, on the dev games: B − I of +0.01, +0.445 and
  −0.65.
- E15 used per-move credit (M4) at the same setting, on the same 500 test games and from the same
  start, on T4s:
  - arm B 8.248, arm I 7.356;
  - a saving of +0.893 (0.626 to 1.160) against a bar of 0.825: supported.
- E14: arm B 8.478, arm I 8.534.

## Interpretation

- **No useful saving here.** At this setting, with per-game credit and λ = 1, the information
  bonus did not make the policy need fewer moves within 60 updates.
  - The data rule out a saving of 10% (p = 0.00002), and any saving above about 2.5%.
  - A small effect either way, between about −4% and +2.5%, remains possible.
- **A likely reason: the bonus hardly changed the update.**
  - On arm I's own training games, only about 1.4% of its advantage was something that arm B's
    advantage would not give.
  - Within a group, the bonus varied four times less than the task reward, and largely along with
    it, because winning fast means cutting the uncertainty fast. This matches the structural
    reason in the arm-separation report.
  - The trained policies asked equally informative early questions, and arm I's KL did not differ
    clearly from arm B's.
- **The precondition held on the test games.** Both arms played better than the start, by about
  0.45 to 0.5 moves (about 5%). The dev games did not show this clearly at update 60: there are
  fewer of them, and the start lost fewer of them (9 of 200, against 30 of 500 test games).
- **GPU types.**
  - The T4 pairs leaned toward arm I (+0.195) and the L4 pairs against it (−0.223), with p = 0.051.
  - The gap comes from arm I alone: arm B scored the same on both types.
  - Possible causes are chance among few seeds, the two seed sets, or the bonus acting differently
    with the L4's numerics. They cannot be told apart, because each GPU type ran its own seeds.
  - This comparison was chosen after the data and is at the edge of significance. Each type alone
    gives the same verdict.
- **Next to E15.** E15 found a saving of 0.89 moves with per-move credit (M4) on the same test
  games. Side by side, this suggests that the bonus helps only when the credit lets it act on
  single questions. That is a lead, not a finding:
  - E15 differs in its credit rule, its seeds, its GPUs and its design;
  - its arms I and U moved 3 to 4 times further in KL than arm B;
  - its `sv_task` bonus is uncentred;
  - the two experiments were not pooled or tested against each other.

## Alternative explanation

- **Too short to show.** 60 updates is 40% of a planned main run, and a gain could build up later.
  Against this: the dev curves give no sign of a growing gap, and the difference in early-question
  EIG at update 60 is near 0.
- **The wrong setting for arm I.** The setting was chosen for arm B. A setting that suits the bonus
  could give a different answer, for example a higher learning rate or a weight above 1.
- **GPU types.** On the T4s alone, arm I was ahead by +0.195 moves, with an interval up to +0.434.
  That is still about half the bar. Within a pair the type is the same, so it cancels in D.
- **The resumed runs.** A second session continued five runs. Their KL shows a continuation, not a
  restart, and without their pairs the verdict is unchanged.
- **The test games.** The verdict treats the 500 games as fixed. Re-drawing the target animals
  widens the interval only slightly.

## Decision

**No setting.** E14 decides no key; its verdict goes to the team. No main-run setting may be
chosen from this I-vs-B result (guidance 4 under "Adding an experiment" in
`notebooks/explore/README.md`). E14 and E15 have now both played these 500 test games. Later main
runs should play new test games, or their report must say that these were played first.

## Next step

Questions for the team:
1. Should H1 be reported with E14 (per-game credit) and E15 (M4) side by side? They would never be
   pooled.
2. Should one run test the credit-rule lead directly? It would train arms B and I with per-game
   and with per-move credit in one design, with both GPU types on the same seeds. Arm S would show
   whether E15's gain comes from information or from extra variation in the reward.
3. Does λ = 0.2, the planned weight, still need a test? At λ = 0.2 the bonus's distinct share at
   the start is 0.16%, 20 times less than at λ = 1. So with per-game credit a gain there seems even
   less likely. This is an interpretation, not tested.

## Confidence and caveats

- **Confidence is high within the verdict's scope.** There are 10 pairs, the whole interval lies
  below the bar, and every robustness check agrees.
- **The scope is narrow:** λ = 1, δ = 0.95, per-game credit, the default setting, 60 updates, these
  500 test games, and T4s and an L4. It does not cover the planned λ = 0.2, a main run's 150
  updates, or per-move credit.
- **H2 is not tested:** there is no rule and no arm U. The dev curve areas are a description.
- **When the results were opened.**
  - The local copy was first made while session `7f2195`, on the L4, was still running.
  - A first version of this record (local commit `d61efa1`) used the 9 pairs in that copy and gave
    the same verdict: −0.034 (−0.334 to +0.266), bar 0.854.
  - The session then finished pair 56, and the official analysis counted it under the rule. Pair 56
    trained and played by itself: nobody stopped or extended a session because of a result.
- **The official analysis warned** that pair 57's arm B run might still be running. The user
  stopped it afterwards, and it is not counted.
- **One local copy** of B-p02's zip differed from its export. It was copied again from Drive and
  then matched. Every zip the review read matches its export.
- **Changed after the data:** no rule, gate or prediction. Sections 3 to 8 of the review notebook
  were planned after the result files were opened. Some single test M values were seen while
  checking that the copy was complete. These sections describe, and they cannot change the verdict.
- **Serving cost is left out.** The official summary includes one, but its per-GPU fix was
  deferred.

## Files

- **The official analysis,** under `analysis/20261218T211251Z-c43aa2b-pilot/`: its `decision.md`,
  `summary.json`, `comparison.csv` (every search and test run), `config.json`,
  `environment.json`, figures, and the executed notebook (`notebook.ipynb`). The same folder is on
  Drive under the search's `analysis/` folder.
- **The review:** `notebooks/explore/E14_pairs_review.ipynb`, executed. It is not copied here. It
  wrote:
  - `pairs.csv`, the pair table;
  - `runs.csv`, one row per run, with each run's Drive zip and its sha256;
  - `test_games_M.csv`, M on every test game, for the start and all 20 runs;
  - `summary.json`, every number above;
  - `figures/`.
- The Drive zips are in `egrpo-shared/E14/c43aa2b-f21c0a69-pilot/results/`.

## Note added after the review (2026-12-18)

Three reviewers who had not written this record checked E14 on 2026-12-18: one checked the
method and the code, one the statistics and the claims, and one the recording. Two of them
recomputed the verdict from the run zips with their own code, and got the same numbers. They found
no error that changes the search's choice or the verdict on H1. This note corrects some readings
above, adds what was missing, and answers the questions under "Next step". The text above is
unchanged. The new numbers come from `notebooks/explore/E14_pairs_review.ipynb`, extended after
the review (so not pre-registered), and are saved in `summary.json`. The review notebook now reads
E13's and E15's numbers from their record folders, and they match the numbers typed in before.

**Corrections.**
- **The distinct share was not below the start's.** The arm-separation report's 3.1% was measured
  at a move cost c = 0.01, on E4's samples of the dev games. E14 trained at c = 0.05. A larger
  move cost widens the task reward's spread within a group while the bonus stays the same, and
  that alone lowers the share. On E14's own training games:
  - at c = 0.05, as trained: 1.7% at the first update, when the policy still equals the start,
    then 1.4%, 1.4% and 1.3% over the thirds of training;
  - at c = 0.01, on the same games: 5.3% at the first update and 4.5% in updates 1 to 20.

  So training did not shrink the share. It stayed near its start value, which is small because of
  the move cost. At λ = 0.2 and c = 0.05 the share would be 0.07% in updates 1 to 20, about 20
  times less than at λ = 1, as question 3 under "Next step" says.
- **The power of the verdict rule.** "A saving as large as the bar would be found almost always"
  is the power of a two-sided test of no saving, not of the verdict rule. If the true saving were
  exactly the bar, the rule would say "supported" about 50% of the time, "no gain as large as 10%"
  2.4%, and "inconclusive" 47% (simulated with 10 pairs at the observed sd; the success condition
  not simulated). What rules out a 10% gain here is the interval itself, whose upper end is 0.21
  moves, and the one-sided test (p = 0.00002). The sd of D, 0.37, has its own 95% interval of
  about 0.26 to 0.68.
- **The GPU gap is not shown to be arm I's alone.** Arm B's mean was the same on both GPU types,
  but its interval (±0.38 moves) cannot rule out a difference as large as arm I's (0.42).
- **New games.** The two-level bootstrap (0.58 wide) is better compared with the bootstrap over
  pairs alone (0.43 wide) than with the t interval: re-drawing the animals widens the interval by
  about a third. The verdict does not change.
- **After the resumes.** KL just after a resume did not always match KL just before it. I-p03's
  rose from 0.016 to 0.028, and its largest KL of all 60 updates (0.049) came at update 51, the
  first after its resume. That is within the spikes of runs never resumed, it is not the exact 0
  of a restart, and the verdict holds without the resumed pairs.
- **60 updates** are 40% of the 150 updates first planned for a main run. The main run, E15, used
  60 too.
- **`sv_task`** (under "Interpretation") is the form of M4 that E15 used: each move's credit comes
  from state values of arm B's task reward, so arm I's bonus is paid per move, and not centred.

**Added.**
- **The progress line leaked a stand-in for test M.** For test runs, the run notebook's progress
  line hid M and wins, but still printed how many seconds each measurement took. Longer games take
  longer to play, so at update 60 those seconds tracked test M: r = 0.80 over the 12 L4 runs, and
  0.20 over the 8 T4 runs. Nothing shows that anyone used them: sessions were stopped by the pair
  count, and the verdict holds on each GPU type alone and without any one pair.
  `rl_pipeline.progress.measure_line` now hides the seconds for test runs, with a test.
- **What the choice saw.** When the search chose (2026-12-17, 21:43 UTC), search-17 had not
  finished (it ended at 22:33). The recorded chance, 0.386, is the model fitted to 16 search runs
  and E13's two arm B runs. Every other mix of inputs also gives the default.
- **Search-18 was not finished.** The run notebook's card says that runs still training at the
  choice are finished and saved, but the code does not finish them, so search-18 stayed at update
  20. Had it finished at any plausible score, the choice would still have been the default (the
  method review refitted the model with scores from −1.5 to −0.2: at most a 75% chance, against
  the 80% needed).
- **The official analysis went on while a run was open.** It warned that pair 57's arm B run might
  still be running, and went on, as its code allows. The verdict is the same with 9 pairs, so the
  pair that finished last (56) does not decide it.
- **The pairing code.** `search_tables.pair_table` trusts the run names to pair the runs, and a
  pair is dropped after two failures of either run. Neither mattered: the review notebook checks
  every pair's seed and GPU type itself, and no test run failed.
- **Who played the test games first.** E14's start played the 500 test games on 2026-12-17 from
  21:45 to 21:56 UTC, before E15's start (22:20 to 22:30 UTC). Each run of both played them once
  more after its last update, in the following hours.
- **No edit in the notebooks that ran.** The official analysis ran at `c43aa2b` with no local
  changes (`environment.json`: `git_dirty` false), and its executed notebook differs from that
  commit's source only in `GIT_REF`, which the session's link set.
- The first version of this record is commit `d61efa1`, now in the branch's history.

**Answers to the questions under "Next step".**
1. **Report E14 and E15 side by side?** Settled by the main-run decision
   (`docs/decision-2026-12-17-main-run.md`): the two tests are reported apart and never pooled.
   Side by side they are a description only, as in E15's record.
2. **Test the credit-rule lead directly?** Not run, by design. The main-run decision spent the
   budget on E15. Any such test is a new, pre-registered run. The verdicts on H1 do not depend on
   it; the explanation of why E14 and E15 differ does.
3. **Does λ = 0.2 still need a test?** No. The main-run decision adopted λ = 1 in writing.

**Left open, and why.**
- **The serving cost** is left out. The official summary averages it over test runs on two GPU
  types with different prices and speeds, so it describes neither. No hypothesis depends on it,
  and no per-GPU version is planned.
- **New test games for any later main run.** A later main run plays new test games, or its
  report says that E14 and E15 played these 500 first. None is planned.
- **The `train_worker` resume fault.** E14's own resume code works around it, and all five
  continued runs used that code. Fixing `train_worker` and writing it up wait for the final round
  of documents, by the team's choice (2026-12-18).
- The list for the whole branch is in the central history, under "What
  `feat/hyperparameter-tuning` leaves open, and why".
