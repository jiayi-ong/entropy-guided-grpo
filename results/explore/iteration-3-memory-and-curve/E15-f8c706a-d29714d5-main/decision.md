# E15 decision record (queue f8c706a-d29714d5-main; session 20261217T221856Z-f8c706a-main, mode main)

## Why this run
E15 is the project's main run. With M4 as the credit rule of every arm, it asks whether the
information bonus helps:
- **H1:** does arm I lower M on the 500 test games by at least 10% against arm B, while its share
  of games won falls by no more than 2 percentage points?
- **H2, first half:** does arm I lower the area under the greedy dev learning curve by at least 5%
  against arm B?
- **H2, second half:** does the discounted bonus (arm I) beat the undiscounted one (arm U) on that
  area, by at least 5%?

M is the mean number of failure-penalized moves: a won game counts its moves, a lost one counts 21.
Lower is better. Each hypothesis gets one verdict, by a rule fixed before any data: *supported*,
*no gain as large as the bar*, or *inconclusive*.

What prompted it:
- E13 trained arms B and I with per-game credit, at three seeds each, and stopped at its partway
  check before any M4 run: runs of one setting ended far apart (a seed spread of 0.36 moves in
  greedy dev M at update 60). The team closed E13 and chose one main run that fits the remaining
  16 to 18 T4-hours (`docs/decision-2026-12-17-main-run.md`), with M4 for every arm
  (`docs/decision-2026-12-17-step-level-credit.md`).
- M4 gives each move its own credit: the move's reward, plus the change in V, the average task
  reward still to come with that many candidates left, plus the arm's bonus on that move. In its
  `sv_task` form the values come from arm B's task reward, so arm I's bonus is paid per move, on
  top of the same task credit. M4 had been measured only at learning rate 0 (E10's fifth and sixth
  runs, E11's fourth run), and no run had trained with it.

The design: arms B, I and U at 4, 4 and 2 runs (training seeds 40 to 43), 60 updates each at
c = 0.05, learning rate 2e-5 and λ = 1 (δ = 0.95 for arm I, 1 for arm U), from E3's SFT start, on
the same 480 training games. Each contrast gets a 95% t interval whose spread is pooled over all 10
runs (7 degrees of freedom). The card, predictions, verdict rules and health stop were committed
before any run. The code is at `f8c706a` (`GIT_REF`), and the session opened the notebook from the
link at `3682f35`. E15 decides no key.

## Observed
Queue status: finished. Runs done: 10 of 10. Done in this session:
['start-s0', 'B-s40', 'I-s40', 'U-s40', 'B-s41', 'I-s41', 'U-s41', 'B-s42', 'I-s42', 'B-s43', 'I-s43']. Stopped early: no.

The queue:
 order     item arm  seed status  gates_passed  minutes                       session
     1 start-s0 NaN   NaN   done          True  10.4504 20261217T221856Z-f8c706a-main
     2    B-s40   B  40.0   done          True 113.5967 20261217T221856Z-f8c706a-main
     3    I-s40   I  40.0   done          True 110.0597 20261217T221856Z-f8c706a-main
     4    U-s40   U  40.0   done          True 111.8827 20261217T221856Z-f8c706a-main
     5    B-s41   B  41.0   done          True 112.5383 20261217T221856Z-f8c706a-main
     6    I-s41   I  41.0   done          True 110.5697 20261217T221856Z-f8c706a-main
     7    U-s41   U  41.0   done          True 108.8866 20261217T221856Z-f8c706a-main
     8    B-s42   B  42.0   done          True 112.4465 20261217T221856Z-f8c706a-main
     9    I-s42   I  42.0   done          True 111.5028 20261217T221856Z-f8c706a-main
    10    B-s43   B  43.0   done          True 111.6165 20261217T221856Z-f8c706a-main
    11    I-s43   I  43.0   done          True 110.1552 20261217T221856Z-f8c706a-main

The start: {"step": 0, "started_utc": "2026-12-17T22:20:30.701380+00:00", "dev_M": 8.84, "dev_wins": 191, "dev_valid_rate": 1.0, "dev_wasted_two_left": 1.665, "dev_early_eig": 0.7389239101851197, "dev_minutes": 2.2391781034833342, "test_M": 8.976, "test_wins": 470, "test_success": 0.94, "test_games_played": 500, "test_valid_rate": 1.0, "test_minutes": 6.140921909533334, "probe_eig": 0.5865698901039713, "measured_utc": "2026-12-17T22:30:27.760008+00:00"}
Health stop: {"runs": ["B-s40", "I-s40", "U-s40"], "rules": [{"run": "B-s40", "name": "gates_passed", "observed": 1.0, "op": "==", "threshold": 1.0, "passed": true}, {"run": "B-s40", "name": "dev_valid_rate_last", "observed": 1.0, "op": ">=", "threshold": 0.95, "passed": true}, {"run": "B-s40", "name": "dev_M_above_start", "observed": -0.8849999999999998, "op": "<=", "threshold": 1.0, "passed": true}, {"run": "I-s40", "name": "gates_passed", "observed": 1.0, "op": "==", "threshold": 1.0, "passed": true}, {"run": "I-s40", "name": "dev_valid_rate_last", "observed": 1.0, "op": ">=", "threshold": 0.95, "passed": true}, {"run": "I-s40", "name": "dev_M_above_start", "observed": -1.0949999999999998, "op": "<=", "threshold": 1.0, "passed": true}, {"run": "U-s40", "name": "gates_passed", "observed": 1.0, "op": "==", "threshold": 1.0, "passed": true}, {"run": "U-s40", "name": "dev_valid_rate_last", "observed": 1.0, "op": ">=", "threshold": 0.95, "passed": true}, {"run": "U-s40", "name": "dev_M_above_start", "observed": -0.9950000000000001, "op": "<=", "threshold": 1.0, "passed": true}], "continue": true}

Endpoints (test M and win share after update 60, curve area of greedy dev M):
arm  seed  test_M  test_success   area  gates_passed
  B    40   8.070         0.994 8.3242          True
  B    41   8.246         0.988 8.5367          True
  B    42   8.328         0.956 8.8600          True
  B    43   8.350         0.992 8.4208          True
  I    40   7.506         0.986 8.4875          True
  I    41   7.472         0.990 8.3383          True
  I    42   7.280         0.990 8.4667          True
  I    43   7.164         0.996 8.3350          True
  U    40   7.218         0.992 8.1858          True
  U    41   7.538         0.956 8.3542          True

Verdicts: {"H1": {"mean": 0.8929999999999989, "low": 0.6261564300404303, "high": 1.1598435699595675, "se": 0.11284819132673016, "df": 7, "sd_pooled": 0.15959144266353564, "reference_mean": 8.2485, "treated_mean": 7.355500000000001, "n_reference": 4, "n_treated": 4, "sd_by_arm": {"B": 0.12713640968135986, "I": 0.1618589921299815, "U": 0.2262741699796954}, "bar": 0.8248500000000001, "success_change": 0.008000000000000118, "success_ok": true, "verdict": "supported"}, "H2 first half": {"mean": 0.12854166666666522, "low": -0.15211334119382008, "high": 0.40919667452715053, "se": 0.1186890507747433, "df": 7, "sd_pooled": 0.16785166531083087, "reference_mean": 8.535416666666666, "treated_mean": 8.406875000000001, "n_reference": 4, "n_treated": 4, "sd_by_arm": {"B": 0.2331750455169939, "I": 0.08152588489190062, "U": 0.11902964149973526}, "bar": 0.4267708333333333, "verdict": "no gain as large as the bar"}, "H2 second half": {"mean": -0.13687500000000163, "low": -0.4806057815074971, "high": 0.20685578150749384, "se": 0.14536380622670275, "df": 7, "sd_pooled": 0.16785166531083087, "reference_mean": 8.27, "treated_mean": 8.406875000000001, "n_reference": 2, "n_treated": 4, "sd_by_arm": {"B": 0.2331750455169939, "I": 0.08152588489190062, "U": 0.11902964149973526}, "bar": 0.4135, "verdict": "no gain as large as the bar"}}
Items whose gates failed: none

Queue predictions:
                  name  observed op  threshold  passed
            h1_no_gain    0.0000 ==        1.0   False
 h2_first_half_no_gain    1.0000 ==        1.0    True
h2_second_half_no_gain    1.0000 ==        1.0    True
   arm_b_runs_learning    2.0000 >=        3.0   False
             sd_test_M    0.1596 <=        0.5    True

Decides: no key in configs/explore/shared.json. The verdicts are the project's evidence on H1 and
H2 at this setting (a main run, not a pilot).

## Interpretation
(Filled in after the run, 2026-12-18. The post-run checks are in `post_run_check.py`, with its
output in `post_run_check_output.txt`; none of them was pre-registered.)

The verdicts, by the card's rule:
- **H1: supported.** After update 60, arm I's M on the 500 test games is 7.36, against 8.25 for
  arm B: a gain of 0.89 moves (95% interval 0.63 to 1.16), against a bar of 0.82 (10% of arm B's
  M). Arm I won 0.8 points more of the test games (99.05% against 98.25%), so the win condition
  holds. In plain terms: with the bonus credited per move, arm I needed about 11% fewer moves than
  arm B on games neither had seen.
- **H2, first half: no gain as large as the bar.** Arm I's curve area is 8.41, against 8.54 for
  arm B: a gain of 0.13 (−0.15 to +0.41), and the whole interval is below the bar of 0.43. Gains as
  large as 5% of the area are ruled out at 95%. This does not mean the bonus has no effect on the
  curve.
- **H2, second half: no gain as large as the bar.** Arm U's area is 8.27, against 8.41 for arm I:
  arm I is if anything slower, by 0.14 (−0.48 to +0.21), and the whole interval is below the bar
  of 0.41. Discounting the bonus did not help.

How sure H1 is (check 2):
- **That the gain is above 0: firm.** All four arm I runs end below all four arm B runs. An exact
  permutation test over the run labels gives p = 0.029, the smallest value 4 and 4 runs allow
  (2 of 70 splits). The interval stays above 0 under every other method tried: Welch 0.64 to 1.15;
  arms B and I alone 0.64 to 1.14; Bonferroni for three hypotheses 0.54 to 1.25; over seed pairs
  0.45 to 1.34. Leaving out any one run keeps the verdict *supported*.
- **That the gain reaches 10%: not firm.** The gain is 10.8% of arm B's M, with an interval of 7.6%
  to 14.1%. The rule reads *supported* because the best estimate reaches the bar; the data also fit
  a gain somewhat smaller than 10%. Without I-s43, for example, the gain is 0.829 against a bar of
  0.825.

The predictions:
- H1 *no gain as large as the bar*: failed. Both halves of H2 *no gain as large as the bar*: held.
- At least 3 of the 4 arm B runs learn (greedy dev M at least 0.5 below the start at update 60):
  failed, 2 of 4. B-s40 changed by −0.885 and B-s43 by −0.745; B-s41 by −0.42 and B-s42 by +0.02.
- The pooled seed spread of test M is at most 0.5: held (0.16).
- Every run wins at least 95% of the test games: held (95.6% to 99.6%). Every run keeps its KL to
  the start at most 0.02 over its last third: held for arm B (0.012 to 0.019), failed in all six
  runs of arms I and U (0.043 to 0.062).

What changed in play (checks 3 and 4, a description):
- **Every arm improved on the test games.** From the start's 8.98, arm B reached 8.25, arm I 7.36
  and arm U 7.38. Every run turned 22 to 29 of the start's 30 losses into wins.
- **Arm I's gain over arm B is mostly shorter won games.** Split by whether a game's outcome
  flipped from the start: of the 0.89 moves, 0.67 (0.50 to 0.85) come from games whose outcome did
  not change, and 0.22 (0.01 to 0.43) from games whose outcome flipped. On the games won both at
  the start and at update 60, arm B shortened its wins by 0.35 moves, arm I by 1.07 and arm U by
  1.27.
- **Arm I asks fewer and more informative questions.** On the test games it asks 6.30 questions
  per game, against 7.19 for arm B (0.88 fewer, 0.63 to 1.14). It asks 1.30 wasted questions with 2
  candidates left (questions that rule nothing out), against 1.59 (0.29 fewer, 0.12 to 0.47; the
  start asked 1.77). Its early questions carry 0.057 bits more information (0.045 to 0.069). The
  probe EIG, the expected information of the policy's next action at 128 fixed positions, rose by
  0.039 in arm I (0.032 to 0.047 over runs), against 0.013 in arm B (0.010 to 0.017).
- **The opening question is not what separates the arms.** Runs in every arm switched their
  opening question from Q0 to Q7 (B-s42, I-s41, I-s42, I-s43 and U-s41).
- **Losses.** All but one of the losses are early guesses (a guess while more than one candidate
  was left). B-s42 and U-s41 each lost 22 test games, 14 and 16 of them games won at the start;
  the other eight runs lost 2 to 7. The number of losses does not differ between the arms (arm B
  minus arm I: +4.0, −8.9 to +16.9).

Why H1 is supported but H2's first half is not (check 4):
- **Arm I's lead on the dev games builds late.** Arm B minus arm I in greedy dev M is −0.14 at
  update 20 (−0.67 to +0.39), +0.29 at update 40 (−0.16 to +0.74) and +0.47 at update 60 (−0.03 to
  +0.97). The curve area averages the four points, with updates 0 and 60 at half weight, and update
  0 is the same for every run. So a lead that appears after update 40 moves the area little.
- On the dev games at update 60 the gap (0.47) is about half the test gap (0.89), but the dev
  interval contains the test value. Dev M and test M at update 60 correlate at 0.74 over the 10
  runs. The dev split holds 200 games, the test split 500.

Arm U against arm I (check 5):
- **Arm U matches arm I on every measure:** test M 7.38 against 7.36 (U minus I +0.02, −0.30 to
  +0.35), the dev curve, questions per game, wasted questions and EIG.
- **A likely reason (an interpretation).** Arm U's bonus adds up, over a game, to the share of the
  start's uncertainty that the game's questions removed. A game won with one candidate left at the
  guess therefore earns 1, whatever the order of its questions. In training, arm U's won games
  earned 0.995 to 0.997 on average, and arm I's about 0.875. So arm U's bonus hardly differs
  between won games. What it changes is where the credit lands within the game: each question gets
  credit for the candidates it removes. Since arm U gained as much as arm I, the gain most likely
  comes from that per-move credit for information, not from paying more for information gained
  early, which is what the discount adds and what H2's second half tests.
- Under M4, the question that separates the last two candidates gets a credit of 0.36 to 0.40 in
  arm I and 0.39 to 0.46 in arm U, against 0.19 to 0.21 in arm B (by window). A wasted question
  gets −0.05, the move cost, in every arm.

M4 against per-game credit (a description only, not a test: other seeds, sessions and code):
- Against E13's per-game runs at the same setting, M4 changed little for arm B (greedy dev M at
  update 60, per-game minus M4: −0.05, −0.72 to +0.62) and more for arm I (+0.49, −0.16 to +1.13).
  Under per-game credit, E13 found arms I and B the same (+0.07 moves). Together these suggest,
  without showing it, that crediting the bonus per move is what let it act.

The seed spread (check 7):
- **Test M spreads less than planned.** The pooled spread of test M is 0.16 moves (arm B 0.13,
  arm I 0.16, arm U 0.23), less than half of the 0.36 that E13 measured for dev M and that sized
  E15. So H1's interval came out at ±0.27 moves, against about ±0.60 planned. On the dev games at
  update 60 the spread is 0.30, close to E13's. Part of the difference is the number of games: the
  choice of games alone moves one run's M by about 0.10 moves on the 500 test games and about 0.14
  on the 200 dev games.
- **The curve area spreads more than planned:** 0.17 (arm B 0.23, mostly from B-s42), against the
  0.12 planned. So H2's intervals (±0.28 and ±0.34) were wider than planned (±0.20 and ±0.25), and
  both still lie below their bars.

## Alternative explanation
- **No control arm S.** Without the shuffled bonus, a gain of arm I cannot be traced to
  information rather than to reward variation. Check 5 weakens the game-level form of that worry:
  arm U's return hardly varies between won games, and arm U gained as much as arm I. The per-move
  form, that any positive credit spread over the moves would do the same, is not ruled out.
- **The bonus is not centred under `sv_task`, and arms I and U moved further.** Every informative
  question gets a positive bonus on top of its task credit. Arms I and U moved three to four times
  further from the start than arm B (KL over the last third 0.054 and 0.045, against 0.014), and
  their sampling entropy fell more (0.50 against 0.54). Part of the gain may come from this
  larger, steady push toward the policy's own sampled questions rather than from information as
  such. Two observations speak against the push alone:
  - its direction is toward informative questions (fewer wasted questions, higher EIG, fewer
    questions per game), and arm B did not move that way;
  - earlier runs with advantages as large did not drift this far. E13's per-game runs had mean
    token advantages of 0.12 to 0.25 (arm I here: 0.15) at a KL of at most 0.019, and E12's arm B
    at five times the learning rate reached a KL of at most 0.024 without gaining more (dev M
    −0.49).

  Those runs used other seeds, code and credit, so this is weak evidence. An arm B run matched to
  arm I's KL, or arm S under M4, would settle it; neither was run.
- **V lags the policy.** The values come from the current update and the 3 before it. Arms I and
  U changed faster, so their values were older relative to their policy. Every value rested on at
  least 30 moves, and every game's credits added up to its return minus V at its start (gates),
  but the effect of the lag on the credits was not measured.
- **Two runs lost many games.** B-s42 and U-s41 lost 22 test games each, mostly games won at the
  start. That raises arm B's mean M and arm U's spread. Without B-s42 the H1 gain is 0.87 (0.55 to
  1.18), still *supported*.
- **One setting, 60 updates, greedy play.** c = 0.05, learning rate 2e-5, λ = 1 and 60 updates;
  the arms may come together, or move further apart, over a longer run. M is read from greedy
  play, as the evaluation protocol fixes; sampled play was not measured.

## Next step
- **The verdicts go to the project's report.** At c = 0.05, learning rate 2e-5, λ = 1 and 60
  updates, with the bonus credited per move by M4: H1 is supported, just at its bar; neither half
  of H2 reaches its bar. E14's test of H1 plays the same 500 test games with per-game credit, at
  the setting its search chose (the same default). The two are reported apart and never pooled.
  E15 played the test games from 22:30 UTC on 2026-12-17 (the start) to 17:04 UTC on 2026-12-18,
  and E14's pairs play them in the same days. No setting was chosen on the test games.
- **What would settle the attribution** (for the team; not planned): arm S under M4, or an arm B
  run matched to arm I's KL.
- **Dated notes** go to `docs/decision-2026-12-17-main-run.md` (the outcome),
  `docs/decision-2026-12-17-step-level-credit.md` (M4's first training),
  `docs/decision-2026-12-16-reward-pricing.md` (four more arm B runs at c = 0.05 and 2e-5) and
  E13's record (the spread E15 measured).
- **Edits to the notebook: none.** The session opened it from the link at `3682f35`, with
  `GIT_REF` `f8c706a`. Every cell's source in the executed notebook is the same as at `3682f35`
  (checked after the run). The session settings were at their defaults (`SESSION_BUDGET_MIN`
  1400, `RETRY_FAILED` false, `END_QUEUE_HERE` false), and the whole queue ran in one session.
  `environment.json` shows `git_dirty: false`. No prediction, gate or rule was changed after the
  data were seen. This record's open sections were filled in after the run (2026-12-18), and the
  saved notebook's decision cell, its source and its printed output, holds the filled record. The
  Observed section is as the notebook printed it.
- **Values that differ between the record and `summary.json`:** none.
- **Decides:** no key in `configs/explore/shared.json` (the main run).

## Confidence and caveats
- **The verdicts follow the pre-registered rule,** and the post-run check recomputes them from
  the per-game rows (check 1). `test_games.csv` in this folder holds the rows H1 rests on.
- **H1's direction is firm; its size is not** (above). The rule reads *supported* when the best
  estimate reaches the bar, so when the true gain is exactly at the bar, *supported* has a 50%
  chance by design.
- **10 runs.** The intervals rest on 7 degrees of freedom and assume the arms share one spread.
  The arms' spreads differ (test M 0.13 to 0.23, area 0.08 to 0.23); the Welch interval for H1
  agrees with the pooled one.
- **Three hypotheses, each read at 95%,** with no correction, as pre-registered. H1's interval
  stays above 0 with a Bonferroni correction.
- **The post-run checks were chosen after seeing the data,** and the comparisons with E12 and E13
  use other seeds, sessions and code: a description only.
- **E14 also plays the test games** (above).
- **Time and memory.** The queue ran in one Colab session on a T4, from 22:20 UTC on 2026-12-17
  to 17:04 UTC on 2026-12-18 (18 hours 44 minutes; about 18 T4-hours were planned). The start took
  10 minutes and each run 109 to 114 minutes. Updates took 92 to 96 s on average, rollout and
  update together. Peak GPU memory allocated was 7.92 to 7.97 GiB, with no memory error; the
  memory reserved by PyTorch's allocator peaked at 14.42 GiB over the session's one process.

## Note added after the review (2026-12-18)
Three reviewers who had not written this record checked it on 2026-12-18: one checked the analysis
code and method, one the interpretation, and one the recording. They found no error in the three
verdicts or in any pre-registered number. A separate recomputation from the run zips, with its own
code, gave the same numbers. This note corrects some readings above and adds what was missing. The
text above is unchanged, and the notebook's decision cell holds it as it was filled in. The new
numbers come from check 9 of `post_run_check.py`, added after the review and not pre-registered.

**H1 has two tests. They are shown side by side and never pooled.**
- **E15 (this record), with the bonus credited per move by M4:** *supported*, just at the bar. The
  gain D = M_B − M_I is 0.89 moves (95% interval 0.63 to 1.16), against a bar of 0.82.
- **E14's test of H1, with per-game credit:** *no gain as large as the bar*. Its 10 pairs give
  D = −0.06 (−0.32 to +0.21), against a bar of 0.85. Arm B's M is 8.48, and arm I's is 8.53. Arm
  I's early questions carry 0.002 bits more information than arm B's (−0.014 to +0.018). The record
  is `E14-c43aa2b-f21c0a69-pilot`, on the branch `feat/hyperparameter-tuning` (commit `9d291a7`).
- **What they share:** λ = 1 (the abstract's 0.2 was not tested), c = 0.05, learning rate 2e-5,
  60 updates (the design had planned 150), greedy play, the same start and the same 500 test
  games, played in the same days. E14's search chose this setting, the default, for arm B.
- **How they differ:** the credit rule, the seeds, the GPUs (4 of E14's pairs ran on T4s and 6 on
  an L4), the code and the design (pairs in E14, unpaired arms here). So comparing them is a
  description, not a test.
- **What they suggest together:** the bonus lowered M only when it was credited per move. They do
  not show why. M4 was chosen at learning rate 0 for its promise to separate the arms (the
  main-run decision says so), so H1's support here holds for that choice of credit.
- **Correction.** The Interpretation says that under per-game credit "E13 found arms I and B the
  same (+0.07 moves)". The +0.07 is arm I minus arm B, the reverse of the B − I used everywhere
  else here. Its interval was about ±1.4 moves, so E13's three seeds could not tell the arms
  apart. E14's ten pairs are the evidence for per-game credit: they found no gain, and they rule
  out gains above 0.21 moves.

**How large the H1 gain is.**
- **What the intervals cover.** Every interval in this record covers new training seeds on these
  500 test games. It does not cover a new draw of test games. The arms differ by more on some
  games than on others (an arm-by-game interaction, variance 1.70). Allowing for a new draw of
  games as well widens H1's interval to 0.59 to 1.19 moves, that is 7.2% to 14.5% of arm B's M. A
  bootstrap over both runs and games gives 0.61 to 1.18 (check 9b). The verdict does not change.
- **The dev games give a smaller gain.** On the 200 dev games, the same checkpoints give arm B
  minus arm I = 0.47 moves (−0.03 to +0.97). That is 5.7% of arm B's dev M, below the 10% bar
  (check 9g). The dev split held fewer of the start's losses to win back: 9 of 200 games, against
  30 of 500 test games.
- **So the size is near the bar, not firmly above it.** The direction of the gain is firm.

**H2's first half is a narrow *no*.**
- The interval's high end, 0.409, lies only 0.018 below the bar of 0.427. Check 2 tested H1 with
  other interval methods, but H2 was not tested that way. Under those methods H2's first half
  reads *inconclusive* (check 9a):
  - Welch's interval, which does not assume equal spreads: high end 0.48;
  - a Bonferroni correction for the three hypotheses: high end 0.50;
  - arms B and I pooled alone: high end 0.43;
  - leaving out any one of 9 of the 10 runs.
- Arm U's small spread keeps the pooled interval below the bar, though arm U is not part of this
  contrast.
- **The verdict of record stays the card's.** Read it as follows: no gain as large as 5% of the
  area was found, and gains near the bar are not firmly ruled out.
- **The second half is firmer.** It still reads *no* under the Bonferroni correction and with any
  one of 9 runs left out. It reads *inconclusive* under Welch (1.5 degrees of freedom) and without
  U-s40.
- Arm B's whole area gain over the start, 0.31, is smaller than the first half's bar of 0.43.
- **Correction.** "Gains as large as 5% of the area are ruled out at 95%" and "both still lie
  below their bars" hold by the card's rule only.

**Arm U against arm I: what the interval allows.**
- **Correction.** The Interpretation says "arm U matches arm I on every measure" and "the gain
  most likely comes from that per-move credit for information, not from paying more for
  information gained early". Read instead:
  - No measure detectably separates arm U from arm I. Arm U has two runs. Its test M minus arm
    I's is +0.02, with an interval of −0.30 to +0.35.
  - So the discount's extra weight on early information does not carry most of the gain.
  - The discount is mild over about six questions: each later question keeps at least 0.77 of
    its weight. So arms U and I were expected to be close.
  - Arm U shares arm I's uncentred bonus and its larger push (below). So arm U's match with arm I
    cannot tell credit for information apart from that push.
- **Correction.** "Discounting the bonus did not help" means it did not help by 5% of the area. A
  gain from discounting of up to 0.21 is not ruled out.

**The push from the uncentred bonus is not weakened by the size of the advantages.**
- **Correction to the second alternative explanation.** That explanation argued that earlier runs
  had advantages as large without drifting this far. The argument does not hold:
  - In arms I and U, the credit per move has a positive mean of +0.10 to +0.12, and all of it
    comes from the bonus. The task part has a mean of about 0 and a size of about 0.07, as in arm
    B (check 9c).
  - E13's per-game advantages are centred within each group.
  - So a mean size of 0.15 here and 0.12 to 0.25 in E13 measure different things.
- The only evidence left against a pure push is weak: one E12 run of arm B, at five times the
  learning rate, reached a KL of at most 0.024 and did not gain more.
- The push stays an open alternative. A constant offset in the credit adds nothing to the
  expected gradient, but it adds to each sampled move's step, and arms I and U did move further
  from the start. E15 cannot tell this apart from the reading that information is what was
  rewarded. Arm S under M4, or a centred bonus under M4, would settle it.
- **Correction.** The entropy figures above are levels (0.50 against 0.54). The falls from the
  first window of updates to the last are −0.053 for arm I, −0.048 for arm U and −0.026 for arm B
  (check 9e).

**Smaller corrections.**
- "The number of losses does not differ between the arms" should read "no difference was
  detected": arm B minus arm I is +4.0, with an interval of −8.9 to +16.9.
- **The opening question** (check 3; test games opened with Q7, of 500). Arm I: 3 of its 4 runs
  in every game (I-s41, I-s42, I-s43), and I-s40 in none. Arm B: B-s42 in 479, B-s41 in 121,
  B-s43 in 5 and B-s40 in none. Arm U: U-s41 in every game, U-s40 in none. I-s40 kept Q0 and
  still played the test games in fewer moves than every arm B run. So the switch does not
  explain arm I's lead.
- **The probe EIG intervals** in the Interpretation are t intervals over each arm's runs (3
  degrees of freedom), from the runs' summaries. No B − I contrast was computed for them.
- **The seed spread has its own uncertainty.** The spread of test M, 0.16, has a 95% interval of
  0.11 to 0.33 (check 9f). So "less than half of E13's 0.36" holds for the estimates, not firmly.
- **Check 7 measures something narrower than its label said.** Its 0.10 and 0.14 measure how
  runs of one arm differ game by game, on the same games. That is part of the seed spread. It is
  not the uncertainty from which test games were drawn, which check 9b estimates.
- Dev M and test M at update 60 correlate at 0.74 over the 10 runs, mostly because the arms
  differ. Within arms the correlation is 0.46 (check 9d).
- **Memory.** The trainer never resets either peak counter. So the per-run peaks of 7.92 to 7.97
  GiB allocated are the session's largest so far, as the reserved peaks are. The session's peak
  of 7.97 GiB allocated stands.
- **Time.** The start's measurement began at 22:20 UTC and was recorded at 22:30 UTC, and its test
  games were played between the two. "From 22:30 UTC" in Next step is the time it was recorded.
- **More dated notes.** Besides those listed in Next step, dated notes went to:
  - E11's fourth run's record;
  - and, after this review, `docs/findings-2026-12-16-step-level-credit.md`,
    `docs/findings-2026-12-13-arm-separation.md` and `docs/decision-2026-12-15-per-move-credit.md`.

**Terms used above:**
- **c:** the move cost.
- **λ:** the bonus weight.
- **δ:** the discount of the bonus per move.
- **KL:** how far training moved the policy from the start, as TRL logs it per token.
- **The card:** the notebook's pre-registered design.
- **The health stop:** the rules read after B40, I40 and U40, which would have stopped the queue
  if M4 did not train.
