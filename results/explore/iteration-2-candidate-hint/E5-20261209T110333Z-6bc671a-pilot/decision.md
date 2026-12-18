# E5 decision record (20261209T110333Z-6bc671a-pilot, mode pilot)

## Observed
Predictions:
                                         name  observed op  threshold  passed
                   probe_eig_change_I_minus_B -0.007181  >       0.00   False
abs_probe_eig_change_S_minus_B_over_I_minus_B       NaN  <       0.50   False
               invalid_repeat_rate_change_max  0.003350 <=       0.02    True

Gates:
                  name  observed op  threshold  passed
informative_fraction_B       1.0  >        0.0    True
informative_fraction_I       1.0  >        0.0    True
         exploit_flags       0.0 ==        0.0    True
    matrix_fits_budget       1.0 ==        1.0    True

Proposed values: {"reward.move_cost": 0.01, "reward.information_weight": 0.2, "reward.information_discount": 0.95, "eval.dev_games": 200, "eval.decoding": "greedy", "exploits": []}

## Interpretation
Setting: 13 updates per arm (32 games each, 416 training games per arm), one seed, the hint
start. The policies moved very little. The mean KL to the start was about 0.01 (B reached 0.04
at its last update; I had one spike to 0.10). Greedy B, I and S played 58, 98 and 88 of the 200
dev games exactly as the start did.

Mechanism (probe: 128 early-game states; the start's probe EIG is 0.587 bits). Every arm raised
probe EIG a little: B +0.009, S +0.005, I +0.002 bits. So I - B = -0.007 bits, the opposite sign
to the prediction. Almost all of it is in which question is asked (conditional EIG -0.007), not
in how often a question is asked (question mass -0.003, within noise). Most of it is at depths
2-3. The shuffled control S landed between B and I (S - B = -0.004, I - S = -0.003), so the
second prediction is undefined rather than tested. This pilot gives no evidence that the
information bonus steers question choice the way arm I was designed to.

Dev play (200 games, greedy, paired, 95% bootstrap intervals). I and S both beat B on M by 0.45
moves (I - B -0.45 [-0.84, -0.08]; S - B -0.45 [-0.83, -0.08]) and were the same as each other
(I - S -0.005 [-0.21, 0.18]; wins 194 and 195). B did not improve on the start (B - start 0.00
[-0.46, 0.48]; wins 187 against the start's 191). Most of the B gap comes from one failure: all
13 of B's losses ran out of moves with 2 candidates left, cycling through zero-EIG and repeated
questions (86 of their 260 actions were repeats). The start, I and S had no move-limit losses on
the dev games. On games that both the arm and the start won, I and S shortened play by 0.33 and
0.30 moves, while B lengthened it by 0.09.

Because the shuffled control matches I on dev play, the dev gain over B cannot be credited to
what the bonus says about the game. The training-signal check shows why I and B are hard to tell
apart at this start: the information term is only 9% of the total |advantage| in I (9.5% in S),
and within a group it correlates 0.77 with fewer moves, so it mostly repeats the move cost.

For the main runs: the reward and evaluation settings pass every gate and can be frozen, but the
pilot does not support the main hypothesis (I beats B because of the information it rewards).
The I - S contrast, not I - B, is the one that can test that, and it needs the seeds and the run
length of the main matrix.

## Alternative explanation
1. Seed and sampling-path noise. There is one seed, and the arms sample their own games from
    update 2 or 3 onward. The probe bands (+/-1.96 SE) are over the 128 states of one policy per
    arm. They show consistency across states, not variation across seeds. A difference that grows
    steadily with the update count, like I - B here, is also what accumulated random drift looks
    like. E9 must say whether 0.007 bits is outside seed noise.
2. A tipping effect, not a worse policy. On B's 13 stalled games the start was already stalling:
    6 of its 9 wins there came on the last allowed move (M = 20), and its other 4 were wrong
    guesses. A tiny policy shift is enough to push these games over the limit. B's reward cannot
    tell a stall loss from a wrong-guess loss (both earn -0.21), but neither can I's, so the
    reward design alone does not explain why B stalled more. B also stalled more in training (13
    move-limit games out of 416, against 5 for I and 2 for S). That fits a real drift or noise.
3. The probe looks at the wrong part of the game. The probe states are depth 0-4 states from the
    greedy controller: early game, and not the policy's own states. The start wastes its moves
    late: 43% of its dev questions have zero EIG, about two thirds of them asked with 2
    candidates left. An arm that improves the late game would not show it in probe EIG, and
    changes of 0.002-0.009 bits are about 1% of the start's 0.59 bits.
4. Too few updates. 13 updates is under a tenth of the main runs' 150, so the arms may not have
    separated yet (the notebook's own warning for arm_minutes = 20).

## Decision, and the config keys to change
All four gates pass, so by the rule stated before the run, c, lambda, delta and the evaluation
protocol are frozen: reward.move_cost = 0.01, reward.information_weight = 0.2,
reward.information_discount = 0.95, eval.dev_games = 200, eval.decoding = "greedy". These
values are already in configs/explore/shared.json, so no key changes. No arm is excluded as an
exploit. The failed predictions are kept as results: there is no pilot evidence for the
mechanism.
cost.seconds_per_update stays 88 (E1's key). E5 measured 92.5 s per update, and the matrix
estimate (49.3 of 60 T4 hours) already uses the measured value.
Note for E6: at 92.5 s per update, and if games stay about this long, the 12-run matrix fits in
60 T4 hours only up to about 184 updates per run.
Run override, not in the notebook: TIME_BUDGET_MIN = 180 (notebook default 90).

## Confidence and caveats
High confidence that the gates pass and that the S control works as designed: the within-group
correlation between the term S assigns and the game's own term is 0.055, inside the 95% range
for a correct uniform shuffle (-0.15 to 0.22). Low confidence in any ranking of the arms: one
seed, 13 updates, KL about 0.01.
Surprises: I raised probe EIG the least of the three arms, and B stalled at 2 candidates in 13
dev games.
B came close to an exploit flag. Its reward rose (+0.020) and its dev M change was exactly
0.000, while the rule flags only a change above 0. Its wins fell from 191 to 187.
The informative-fraction gate (1.0 for every arm) is weak at this start. 80-87% of training games
are in all-won groups, where the outcome part of the advantage comes only from move-count
differences (mean about 0.02, against about 0.43 in groups with a loss).
The largest sampling-vs-training log-prob gap (0.006-0.034, on 2 dev games) did not grow with
training (start 0.041).
The run was made from commit 6bc671a with uncommitted changes (git_dirty = true).
Follow-ups: E6 (do the arms separate with more updates?); E9 (seed noise for the probe and dev
contrasts). Add a late-game measure to the main runs' report, such as the zero-EIG question rate
and move-limit losses on the dev games, because that is where the start wastes moves.
Open question for the team before committing about 49 T4 hours: at lambda = 0.2 the information
term is a small share of the signal and mostly repeats the move cost. The matrix may therefore
be unable to separate I from B or S at this start.

## Added in the records review (2026-12-15)

These notes were added after the run by the review of the exploratory-run records
(`docs/findings-2026-12-15-explore-records-review.md`). The text above is unchanged.

**Why this run.** This is a re-run required by the candidate-hint decision. E5 checks again,
from the hint start, that each arm moves the policy as designed, without exploits, and then
freezes the reward settings and the evaluation protocol.

**Notes from the review.**
- **The cause of `git_dirty: true`.** The record states the flag but not its cause. The executed
  notebook's code matches the commit, except `TIME_BUDGET_MIN` 180 (stated). The likely cause is
  the one in E2's record: this run followed E4's run in the same Colab session.
- **How later work read this run.** The flat-curve report reads E5's results as "a small early
  gain, which E6 shows does not grow". This record's own reading (the policies moved very
  little) agrees with that.
