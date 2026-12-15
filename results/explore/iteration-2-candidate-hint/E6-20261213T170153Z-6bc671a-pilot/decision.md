# E6 decision record (20261213T170153Z-6bc671a-pilot, mode pilot)

## Observed
Written after the run, on 2026-12-13.
- The run ran out of GPU memory at update 140 of 142, before point 5 (update 142) and before
  the notebook's analysis cells.
- The tables below were computed afterwards from the saved files (`checkpoints_metrics.jsonl`,
  `forecast.json`, `config.json`), with the notebook's own functions (`power_law_exponent`,
  `check_table`).
- Values that need point 5 show as NaN and count as not passed.

Run settings:
- commit 6bc671a (git clean), arm I, learning rate 2e-5, 200 dev games;
- TIME_BUDGET_MIN = 240 (notebook default 60), which gave UPDATES_MAX = 142 and points at
  updates 9, 18, 36, 71 and 142;
- the forecast for update 142 was written at 18:58 UTC, after point 4.

Predictions:
                              name  observed op  threshold  passed
power_law_beats_constant_probe_eig       NaN ==          1   False
    any_model_beats_constant_dev_M       NaN ==          0   False

Gates:
                                 name  observed op  threshold  passed
              forecast_beats_constant       NaN ==        1.0   False
exponent_max_relative_change_drop_one  0.725949 <=        0.5   False

Proposed values: {"grpo.updates_per_run": 150}

Points (probe EIG ceiling 0.8856 bits):
 step  probe_eig  regret  dev_M  dev_success  valid_rate  teacher_nll
    0     0.5866  0.2964  8.840        0.955         1.0       0.5770
    9     0.5950  0.2890  8.760        0.955         1.0       0.5684
   18     0.5966  0.2873  8.345        0.975         1.0       0.5692
   36     0.5926  0.2915  8.560        0.965         1.0       0.5745
   71     0.5911  0.2927  8.680        0.955         1.0       0.5726

Forecasts for update 142 (`forecast.json`):
- probe EIG: constant 0.5911, log-linear 0.5899, power law 0.5898;
- dev M: constant 8.68, log-linear 8.579, power law 8.584.

## Interpretation
- **There was again no learning curve to forecast.**
  - Probe EIG stayed between 0.5866 and 0.5966 bits. By update 71 it had closed 1.5% of the
    gap to the ceiling.
  - The fitted power-law exponent is negative (b = -0.0081), which means the fitted gap
    grows. So the power law never closes the gap_fraction of 0.9.
  - Iteration 1's E6 found the same at the same learning rate, from the hint-free start: it
    closed 1.6% of the gap in 146 updates.
- **The forecast gate fails even without point 5.**
  - Dropping one fitting point changes the exponent by up to 73%, against a limit of 50%.
    The changes are 0.73, 0.18, 0.04 and 0.22 for dropping updates 9, 18, 36 and 71.
  - The gate needs both of its parts, so point 5 could not have rescued it.
  - The pre-registered rule therefore keeps E1's value, 150.
- **The predictions cannot be checked:** both compare forecasts with point 5.
- **Dev play did not improve measurably.** Paired against step 0 on the same 200 dev games
  (greedy decoding):

  | Update | Change in dev M (95% bootstrap interval) | Wins (191 at step 0) |
  |---|---|---|
  | 9 | -0.08 (-0.54 to +0.38) | 191 |
  | 18 | -0.50 (-0.97 to -0.04) | 195 |
  | 36 | -0.28 (-0.72 to +0.15) | 193 |
  | 71 | -0.16 (-0.56 to +0.25) | 191 |

  Only one of the four intervals excludes zero, which is consistent with chance, and there
  is no trend.
- **The policy changed, but did not improve.** At each point only 74 to 84 of the 200 dev
  games were played exactly as at step 0.
- **Training agrees.** Over windows of 20 updates:
  - the win rate was 0.96 to 0.997;
  - games took 8.3 to 8.85 moves. The trend is +0.22 moves per 100 updates, against the
    move cost's push toward shorter games;
  - KL was 0.006 to 0.017 (0.125 at its highest single update; 0.008 over the last 20);
  - entropy was 0.55 to 0.57, and gradient norms 0.0005 to 0.002;
  - no group had zero reward spread.
- **The crash.** At update 140, one game of 20 invalid actions made a 1,313-token
  completion, and the update ran out of memory. See `docs/findings-2026-12-13-e6-oom.md`;
  E1-20261213T220954Z-c951065-pilot reproduced it.

## Alternative explanation
- **Could the flat curve be measurement noise?** No. Probe EIG is computed exactly on fixed
  states, so its moves of about 0.01 bits are real policy changes. They go up and down with
  no trend.
- **Could the policy be improving on something the probes miss?** Dev M and dev wins do not
  move either. Training games did not get shorter.
- **Is the learning rate too low, or the signal too weak?** This run cannot tell. The
  candidates are not tested here:
  - **The learning rate of 2e-5.** In iteration 1, E5 at 1e-4 changed arm I's questions
    within 13 updates, but from the hint-free start.
  - **The small advantages in all-won groups.** E4 found about 80% of groups all won at this
    start.
  - **The tiny gradient norms** (0.0005 to 0.002), far below the clip of 1.0.
  - **The KL penalty (β = 0.04).** It is an unlikely cause: KL stayed near 0.01, so it adds
    little to the loss (an inference, not a measurement).
- **Could the crash have changed the points?** No. Points 0 to 4 were measured before it,
  and running out of memory stops a run without changing earlier results.
- **Was the forecast tuned to the answer?** No. It was written before point 5 was due, and
  the gate fails on its fitting points alone.

## Decision, and the config keys to change
In configs/explore/shared.json:
- `grpo.updates_per_run`: 150 (unchanged).
  - The forecast gate fails on exponent stability alone, so the pre-registered rule keeps
    E1's value.
  - Its provenance stays E1-20261207T031047Z-93f24be-pilot, because this run did not
    measure a better value.
- `pending`: keep "grpo.updates_per_run": "E6".
  - Iteration 3 changes the update: the memory remedy, and probably the learning rate or
    another setting after a diagnosis.
  - By the decision tree, E6 must run again after that. Its result here describes a run that
    barely learns.
- No other key changes.

Recommendation, as in iteration 1's E6: do not start the main matrix until a short run shows
that some setting moves probe EIG or dev play. Diagnose the flat curve first (the decision
tree in notebooks/explore/README.md).

## Confidence and caveats
- **High confidence that the gate fails.** The drop-one instability does not depend on the
  missing point.
- **Moderate confidence that the curve is flat.** It rests on four points after step 0, from
  one run, one seed, and arm I only. Two iterations agree at 2e-5, from different starts
  (hint-free and hint).
- **Multiple comparisons.** The paired dev-M intervals are not corrected for the four
  comparisons.
- **Not measured:** point 5, and any other learning rate from the hint start.
- **Follow-ups:**
  1. Choose and measure the memory remedy (E1).
  2. Diagnose the flat curve before changing a setting.
  3. Re-run E6 after both.

## Added in the records review (2026-12-15)

These notes were added after the run by the review of the exploratory-run records
(`docs/findings-2026-12-15-explore-records-review.md`). The text above is unchanged.

**Why this run.** This is a planned re-run of E6 after the candidate hint (commit `112f7b5` made
E6 play with the hint). It sets the number of updates per main run from the learning curve at
the hint start.

**Notes from the review.**
- **No `summary.json`, and no figures.** The run ran out of memory before the cells that write
  them. They are not recoverable as files. The record rebuilds the tables from the saved files
  with the notebook's own functions, and it says so.
