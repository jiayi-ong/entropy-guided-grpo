# E6 decision record (20261207T232307Z-1dc9167-pilot, mode pilot)

## Observed
Predictions:
                              name  observed op  threshold  passed
power_law_beats_constant_probe_eig         0 ==          1   False
    any_model_beats_constant_dev_M         0 ==          0    True

Gates:
                                 name  observed op  threshold  passed
              forecast_beats_constant  0.000000 ==        1.0   False
exponent_max_relative_change_drop_one  1.577217 <=        0.5   False

Proposed values: {"grpo.updates_per_run": 150}

## Interpretation
Run settings differed from the notebook defaults: TIME_BUDGET_MIN = 240 (default 60) and
eval_games = 200 (shared.json after E5).
With E1's 88 s per update this gave UPDATES_MAX = 146 and points 9, 18, 36, 73 and 146.
Everything else came from shared.json at
1dc9167 (git clean). The forecast was written at 00:50 UTC, 71 minutes before point 5 was
measured, so the check was prospective.

- There was no learning curve to forecast. Probe EIG stayed between 0.5455 and 0.5572 bits at
all six points (ceiling 0.886) and
ended at 0.5511, 0.0056 above step 0. That closed 1.6% of the gap to the ceiling in 146
updates. Probe EIG is computed exactly from
the policy's probabilities on fixed states, so these small moves are real policy changes. But
they go up and down with no trend.
- So all three models forecast "no change" (0.5557 to 0.5578), and the constant won by 0.002
bits. Prediction 1 failed because its
premise, a smooth rise toward the ceiling, was false. The fitted exponent is b = 0.006.
Dropping update 9 flips its sign (-0.003),
which is why the relative change is 1.58. At b = 0.006, closing 90% of the gap would need ln(t
+ 1) = 385, so it never closes.
The pre-registered rule therefore falls back to the current value, 150.
- Prediction 2 passed, but trivially. Every dev game at every point has exactly 5 moves (4
questions, then a guess), so dev M =
21 - 16 x win rate and only counts wins: 10, 9, 9, 9, 8 and 9 of 200. The forecast missed by
one game.
- The policy changed which questions it asks, not how it plays. The greedy opening switched
from Q0 Q1 Q5 Q6 (all 200 games at
step 0) to Q7 first (191 games at update 9, 200 at update 146). At update 73 there was a
detour: 131 games opened with Q5. This
repeats E5's arm-I change (Q7 first in 40 of 64 games after 27 updates) in a second run. The
new questions are not more
informative: the four questions gained 2.77 bits at step 0 and 2.70 bits at update 146 (mean
of log2(16 / candidates left)).
- The guess ignores the answers. At update 146 the guess is the same as at step 0 in 198 of
200 games, although every game now
opens with a different question. The 9 winning games are all among step 0's 10. Guess fit is
0.165, against a chance level of 0.175.
Picking at random among the candidates still possible would win about 47% of games. The policy
wins 4.5%, and a fully random
guess would win 6.25%.
- Training metrics agree. Over 4,672 sampled games (32 per update, temperature 1), the win
rate was 6.3% in the first 73 updates and
5.7% in the last 73 (z = -1.0). 15 updates had no win at all. Games stayed at 5.0 moves, the
information term stayed at 0.128 to
0.129 per game, and the token entropy stayed at 0.73. Every group had a reward spread
(frac_reward_zero_std = 0), so arm I got a
signal at every update. The KL to the start averaged 0.0075 (maximum 0.016, alarm 0.02).
- For the main runs: 150 updates is a budget ceiling, not a value backed by a learning curve.
At this start and learning rate,
four runs (E4's 80 updates, E5's three arms of 27, and this 146-update run) show no change in
wins or M. A main matrix on this
recipe would compare arms whose M does not move. H1 (M falls by at least 10%) would then fail
for a reason unrelated to the bonus.
Arm contrasts on probe EIG are also at risk. This run's probe EIG moved by up to 0.007 bits
between consecutive points and by
0.012 bits overall, which is more than E5's I - B contrast (0.0021 bits).

## Alternative explanation
1. The learning rate is too small. There is one optimizer step per batch of games, so the
probability ratio is always 1 and
clipping never binds (clip ratio 0). The step size is therefore set by the learning rate alone
(2e-5 with a rank-8 LoRA). The KL
stayed under the alarm for the whole run. A larger rate (E4's follow-up suggested 5e-5 or
1e-4) might produce a curve. Not tested.
2. The signal for the skill that matters is weak at any learning rate. The bottleneck is the
guess, and only the success term
rewards using the answers. Wins come at chance (about 2 per update), so they say little about
which guesses fit the answers. The
information bonus is present in every group, but it only shapes the questions, and the
questions are the only thing that moved.
3. The KL penalty holds the policy back. Unlikely: beta x KL is about 0.04 x 0.0075 = 0.0003
per token, against within-group
reward spreads of about 0.26.
4. A late take-off after update 146. This cannot be ruled out, but no training metric trends
in any 25-update block.
5. Seed. This is one run with one seed. But every run at this start (E4, E5's three arms, E6)
shows the same flat outcome.
6. The gate itself. The relative-change test divides by b, so it is unstable whenever b is
near 0 and would fail for any flat
curve. Here the failure means "no trend", not "an unreliable trend".

## Decision, and the config keys to change
In configs/explore/shared.json:
- grpo.updates_per_run: 150 (unchanged). The forecast gate failed, so the pre-registered rule
keeps E1's budget value. The FAIL is
understood (there was no trend to forecast), and copying the value changes nothing.
- pending: remove "grpo.updates_per_run": "E6" (pending becomes empty).
- cost.seconds_per_update stays 88 (E1's key). Measured here: 58.3 s per update over 146
updates (14.2 s of it rollout). This is
the third such measurement, after E4 (56.6 s) and E5 (56.9 s). At 58 s, E1's budget (12 runs,
60 T4-hours, training only) would
allow about 300 updates per run, but this run gives no reason to expect more updates of this
recipe to help.
- grpo.learning_rate and sft.start: unchanged here, but see follow-up 1. If either changes,
E6's result no longer applies: put
grpo.updates_per_run back into pending and re-run E6 with the new setting.

Recommendation: do not start the main matrix until a short run shows that some setting moves
dev wins or guess fit.

## Confidence and caveats
- High confidence that this run's curve is flat: six measurements, an exact probe, 200 dev
games per point, and flat training
metrics over 146 updates.
- High confidence that the guess ignores the answers (198 of 200 guesses unchanged under new
questions).
- Low confidence about why play does not improve (the learning rate, the weak signal for the
guess, or the warm start). This run
cannot tell them apart.
- One seed. The five points share its randomness, so the forecast error is a single draw.
- Cost: each measurement point took about 3.1 min (probe, 200 dev games, teacher NLL). The run
used 2.7 h of its 4 h budget,
because UPDATES_MAX was set from 88 s per update.
- Teacher NLL stayed at about 0.77 (0.775 at step 0, 0.768 at update 146). Probe action
entropy stayed between 2.31 and 2.38.
Follow-ups:
1. Before the main runs, do a short learning-rate check from the same start (for example 1e-4
for about 40 updates) and look at dev
wins and guess fit. If no rate moves them, revisit the warm start (E3) before the main runs.
2. If E6 is re-run, replace the relative-change gate with one that stays defined near b = 0.
For example, require b > 0 and require
the drop-one exponents to keep the same sign.
3. E9 should measure the seed-to-seed spread of probe EIG. This run's within-run moves (up to
0.012 bits) are larger than E5's
contrasts.

## Added in the records review (2026-12-15)

These notes were added after the run by the review of the exploratory-run records
(`docs/findings-2026-12-15-explore-records-review.md`). The text above is unchanged.

**Why this run.** This is E6's first pass, in iteration 1, run after E5 kept the reward settings.
E6 trains arm I for as long as its time budget allows. It checks whether early points of the
learning curve predict later ones well enough to set the number of updates per main run
(`grpo.updates_per_run`).

**Notes from the review.**
- **What followed from this run.** Its flat curve led to the learning-rate probe
  `E5-20261208T222936Z-1dc9167-pilot`. Its follow-up 2, a forecast gate that stays defined when the
  exponent is near 0, has not been made. E6's gate is unchanged as of 2026-12-15.
- **Where the large raw files are.** The evaluation rows (`eval_games.jsonl`, `eval_turns.jsonl`)
  and the trainer's per-batch files are only in the run's zip on the shared Drive.
