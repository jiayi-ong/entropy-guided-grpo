# E11 decision record (20261215T051847Z-8ec6b5c-pilot, mode pilot)

## Observed
Predictions:
                                  name  observed op  threshold  passed
      baseline_rho8_inside_e4_interval  1.000000 ==       1.00    True
                   rho8_mixed_arm_I_T1  0.054931 >=       0.30   False
rho8_mixed_expected_minus_sampled_B_T1 -0.024689  >       0.00   False
    mixed_share_rises_with_temperature  1.000000 ==       1.00    True
              same_batch_cosine_I_B_T1  0.999013 >=       0.99    True

Gates:
                    name  observed op  threshold  passed
parity_relative_residual  0.011726 <=       0.02    True
    logprob_gap_mean_max  0.002931 <=       0.01    True

Levers that pass the screen:
Empty DataFrame
Columns: [temperature, arm, G, selection, rho8, lower_95, x_today]
Index: []

Decides: no key in configs/explore/shared.json (a diagnostic screen).

The run used commit `8ec6b5c` with a clean working tree, on a Colab T4. It read E3's SFT
adapter from the mounted Drive folder (zip sha256 checked against `shared.json`), rebuilt the
game manifests (hash checked), and downloaded the model at its pinned revision. The executed
notebook (`notebook.ipynb`, downloaded from Colab after the run) differs from the committed one
in two lines: `GIT_REF` pinned to `8ec6b5c`, and `TIME_BUDGET_MIN` 240 instead of 100, which
only sets when the run stops early. From its start to the end of the screen, the run took
about 67 minutes (the notebook's time-left readings), setup and parity check included. Both gates
pass: the per-game gradients reproduce the trainer's at T = 1.6 in fp16 (residual 0.012, scale
0.9985 of −1/(G·L)), and the log-prob gap's mean is at most 0.003.

Other results of the run (48 training games × 8 samples per temperature, hint start).

*Source:* the tables the notebook printed, also saved in this folder as
`play_by_temperature.csv`, `screen.jsonl` and `screen_with_cost.csv`. The exceptions are marked
"(from `samples.jsonl`)": they come from `post_run_check.py` (below).
- **Play by temperature** (T = 1.0 / 1.3 / 1.6):
  - win rate 0.945 / 0.865 / 0.232; completion tokens per game 314 / 322 / 726;
  - share of moves that are neither a new valid question nor a guess (invalid, unparsed or
    repeated): 0.05 / 0.13 / 0.77;
  - games that ran out of moves: 2 / 10 / 271 of 384;
  - groups of 4 with a win and a loss: 0.19 / 0.38 / 0.56.
  - With 2 candidates left, 76% / 73% / 77% of new questions could not tell the two apart
    (zero EIG). At T = 1 that is 1.9 such questions per game (from `samples.jsonl`).
- **E10's assumptions, measured on training games:**
  - Assumption 1 holds at T = 1: no lost guess with more than one candidate left named a
    ruled-out candidate. It breaks as T rises: 10% at 1.3, 35% at 1.6.
  - Assumption 2 is broken at T = 1, as E10's post-run check found on dev games: 80% of the
    losses at the last move were wrong guesses (E10: 75%).
  - Eq. E10.3 (|C| from arm U's term) is exact at every temperature.
- **ρ₈, arm I, groups of 4** (95% interval; time per update from Eq. E11.6, a model):
  - T = 1.0: all groups 0.005 (−0.07 to 0.08); only groups with a win and a loss 0.055 (−0.40
    to 0.51), 2.0×.
  - T = 1.3: all 0.096 (0.01 to 0.18), 1.03×; win and loss only 0.23 (0.06 to 0.40), 1.42×.
  - T = 1.6: all 0.14 (0.09 to 0.19), 2.3×; win and loss only 0.22 (0.15 to 0.28), 2.7×.
  - The highest anywhere: groups of 8 with a win and a loss at T = 1.6, expected outcome,
    0.36 (0.27 to 0.44), at 5.0×.
  - No lever reaches 0.5, so none passes the screen.
- **Separation of arms I and B** (same-batch distinct share, 1 − cos²):
  - 0.002 at T = 1 (cosine 0.999);
  - every layout except PODS stays below 0.01 at every temperature, for I against B and for Ī
    against B̄;
  - PODS: 0.046 / 0.062 / 0.41.
- **The expected outcome against the sampled one**, arm B, groups of 4, all: same-batch cosine
  0.78 / 0.96 / 0.98.

**Found after the run** (2026-12-15). The notebook prints none of the numbers in this part.

*Source:* `post_run_check.py` in this folder computes them all; its docstring says how to run
it. It reads this run's own zip, `egrpo-shared/E11/20261215T051847Z-8ec6b5c-pilot.zip`
(sha256 `20158283…`, the copy the notebook exported). `samples.jsonl` and the three
`trajectory_gram_T*.npy` files are over 256 KB, so they stay in that zip; the script checks
each by its sha256.
- **The screen is reproduced.** The script recomputes ρ₈ and its jackknife SE for the 24 rows
  of groups of 4 with its own code, and all match the run's within 1e-6.
- **Paired differences** (same games, jackknife over games; arm B gives the same within 0.002):
  - expected minus sampled outcome, arm I, all groups: +0.05 (−0.04 to +0.14) at T = 1.0,
    +0.02 (−0.05 to +0.08) at 1.3, +0.02 (+0.003 to +0.04) at 1.6;
  - the same in groups with a win and a loss: −0.03 (−0.25 to +0.20), −0.04 (−0.14 to +0.06),
    +0.01 (−0.01 to +0.02);
  - only groups with a win and a loss minus all groups, arm I: +0.03 (−0.14 to +0.20) at
    T = 1.0, +0.07 (+0.03 to +0.12) at 1.3, +0.04 (+0.02 to +0.06) at 1.6.
- **Temperature** (independent samples), arm I, against T = 1.0 with all groups:
  - T = 1.3, all groups: +0.09 (−0.02 to +0.20);
  - T = 1.3, win and loss only: +0.23 (+0.04 to +0.41);
  - T = 1.6, all groups: +0.14 (+0.05 to +0.23).
- **E11 and E4 agree at T = 1, and pooled they are low:**
  - all groups: 0.005 here, 0.130 in E4 (z = 1.2). Pooled: 0.02 (−0.05 to 0.09);
  - win and loss only: 0.055 here, 0.50 in E4 (z = 1.4). Pooled: 0.31 (0.00 to 0.61).
- **What the extra losses at T = 1.3 hold** (from `samples.jsonl`): 36 of the 52 lost games
  contain a move that is neither a new valid question nor a guess, against 11 of 21 at
  T = 1.0, and 294 of 295 at T = 1.6.

## Interpretation
- **At T = 1, the start's update has almost no common direction.**
  - Two independent updates of 8 groups agree about 2% (pooled with E4, at most 9%).
  - At that level, getting to ρ = 0.5 by larger updates alone would take about 350 groups per
    update (B_noise = 8(1/ρ₈ − 1)), and at least about 80 at the interval's upper end. That
    is 10 to 45 times today's 8. This is arithmetic from Eq. E4.8, not a measurement.
- **Filtering at T = 1 stays uncertain.** E4's 12 groups gave 0.50, E11's 18 give 0.055, and
  together 0.31 (0.00 to 0.61). On these 48 games, filtering adds nothing measurable at T = 1
  (+0.03, −0.14 to +0.20).
- **A slightly hotter sampler is the only change here that measurably raises the signal while
  play stays intact.**
  - At T = 1.3 the share of groups with a win and a loss doubles (0.19 to 0.38), for 8 points
    of win rate and 3% more tokens.
  - Filtering then adds a measurable gain (+0.07). Together, ρ₈ = 0.23 (0.06 to 0.40), at a
    modelled 1.4× time per update.
  - That is still less than half of the reading rule's 0.5.
- **T = 1.6 is not a usable setting.** Three of four moves are malformed or repeated, and 271
  of 384 games run out of moves. Its higher ρ₈ most likely reflects a shared push toward
  well-formed moves, not toward better questions. This explanation fits the numbers but was
  not measured.
- **The expected outcome does not raise the signal measurably** at T = 1 or 1.3.
  - Prediction 3 (arm B, groups with a win and a loss, T = 1) failed: −0.025, with an
    interval from −0.26 to +0.21, so on its own it says little either way.
  - Over all groups the difference leans positive at every temperature, but only at T = 1.6
    (+0.02) does its interval exclude 0.
  - This fits E10: in groups with a win and a loss, the expected outcome mostly shrinks arm
    B's signal rather than removing noise from it.
- **No cheap change separates arms I and B.** All layouts except PODS keep the distinct share
  below 0.01. PODS separates them because each arm keeps its own 4 of 8 samples: the arms
  then train on different data, not with different weights on the same data.
- **The policy's clearest waste carries almost no reward.** At T = 1, with 2 candidates left,
  3 of 4 new questions cannot tell them apart (1.9 per game). Each wasted move costs 0.01, so
  these moves barely change any advantage. This may explain why the update has so little
  common direction, but it is an explanation, not a measured cause.

## Alternative explanation
- **Part of T = 1.3's gain may teach well-formed moves rather than better questions.** At
  T = 1.3, 36 of 52 lost games hold a malformed or repeated move, against 11 of 21 at T = 1.0.
- **The near-zero baseline may be specific to these 48 games.** E4's 64 games gave 0.13; the
  two agree within noise (z = 1.2), and the pooled value is low either way.
- **ρ₈ is measured at the start only.** It may change as the policy trains: the share of
  groups with a win and a loss, and what they teach, both move with the policy.
- **The times per update are modelled.** Eq. E11.6 scales E4's measured update by game length
  only. Filtering's extra rollouts at T = 1.3 have not been timed.

## Next step, and the notebook that owns it
- **The reading rule's row "No lever passes"** applies. Its next step is larger updates or a
  design change, as a team decision. Larger updates are not practical at T = 1 (above).
- **The options the team could weigh, with their owners:**
  - **T = 1.3 with filtering** (ρ₈ 0.23 at a modelled 1.4×):
    - `grpo.temperature` (owner E4), with a new pre-registered rule and Eq. E11.7's caveat:
      a run at 1.3 improves π₁.₃, so its evaluation runs at 1.3, or checks that gains carry
      over to T = 1;
    - filtering is new trainer code, then E4's audit.

    Expect a slow curve: ρ₈ stays below 0.5.
  - **A design change** (iteration 3's open decision): the start, credit per move, or the
    reward. One candidate is the average-expected-information bonus (arm-separation report,
    section 7), which needs E2's exploit checks first. The zero-EIG questions with 2 left are
    the behaviour such a change would target.
- **No evidence carries forward the expected-outcome return or PODS as signal levers.** PODS
  remains the only mechanism here that moves arms I and B apart.

## Confidence and caveats
- **The measurements are sound.** Both gates pass, and the 24 rows of groups of 4 are
  reproduced by independent code. The parity check ran on the T4 in fp16 at the hottest
  temperature.
- **The samples are modest.** There are 48 games per temperature, and at T = 1 the groups
  with a win and a loss come from only 14 games, so those intervals are wide.
  - Each temperature plays its own samples, so differences across temperatures carry both
    errors.
  - Comparisons on the same samples are paired (above).
- **Three of five predictions passed.** Both failures have wide intervals:
  - filtered ρ₈ ≥ 0.3 at T = 1 (0.055, −0.40 to 0.51);
  - expected minus sampled > 0 (−0.025, −0.26 to +0.21).
- **These are training games**, unlike E10's dev games.
- **Only the screen's own run time was measured** (about 67 minutes, setup included). The times
  per update are modelled (Eq. E11.6).
- **Large raw files stay in the run's Drive zip:** `samples.jsonl`, `sample_turns.jsonl`, the
  three Gram matrices, and the parity check's trainer folder (`parity/`).

## Added in the records review (2026-12-15)

These notes were added after the run by the review of the exploratory-run records
(`docs/findings-2026-12-15-explore-records-review.md`). The text above is unchanged.

**Why this run.** This is a diagnostic screen that follows E10. It measures the same levers, plus
the sampling temperature, in real gradients of the start policy, at learning rate 0, on new
training games.

**Notes from the review.**
- **The run's zip was checked.** The review's local copy of
  `egrpo-shared/E11/20261215T051847Z-8ec6b5c-pilot.zip` has the sha256 this record names
  (`20158283…`).

## Note added after the record (2026-12-15)
E11's second run (`E11-20261215T203138Z-ac4acad-pilot`) played a new draw of samples of the same
48 games, at T = 1.0 and 1.3. It changes how two points above should be read. The text above is
unchanged.
- **The near-zero signal at T = 1 belongs to this draw of samples, not to these games.** On the
  same games, the second run gives ρ₈ = 0.125 (SE 0.100) on all groups, against 0.005 here. On
  groups with a win and a loss it gives 0.513 (SE 0.212), against 0.055 here.
  - Both differences are within the two runs' noise: +0.12 (−0.09 to +0.33) and +0.46 (−0.16 to
    +1.08).
  - At T = 1 the signal sits in about 17 groups from about 13 games. So ρ₈ there depends on which
    few games happen to lose, and one draw is weak evidence.
- **T = 1.3's gain over T = 1.0 did not replicate.**
  - T = 1.3's own values do replicate: 0.071 and 0.171 in the second run, against 0.096 and 0.230
    here.
  - But within the second run, T = 1.3 is not above T = 1.0: −0.05 (−0.26 to +0.15) on all groups.
  - What replicates is that T = 1.3 doubles the share of groups with a win and a loss (0.18 to
    0.39 in the second run).
- **So the evidence is weaker than the Interpretation states** for "a slightly hotter sampler is
  the only change here that measurably raises the signal". The same holds for the Next step's
  option "T = 1.3 with filtering". Pooled with E4 and the second run at T = 1.0, filtering gives
  ρ₈ = 0.38 (0.13 to 0.62). That interval is still wide, so it is weak evidence for the value.
- The numbers are in the second run's record and its `post_run_check.py` (check 4).
