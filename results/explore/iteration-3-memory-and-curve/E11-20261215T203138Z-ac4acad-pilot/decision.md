# E11 decision record (20261215T203138Z-ac4acad-pilot, mode pilot)

## Why this run
**The question.** Does giving each move its own credit raise the learning signal, or separate
arms I and B? Two ways of doing so, M1 and M2, are measured in real gradients against a bar
written before the run.

**What prompted it now.** This run is a diagnostic. It is also a re-run of E11 after a named
change:
- **the change** is the per-move credit screen, the notebook's section 7, added in `906ab6b`;
- **its predictions** come from E10's second run, and were committed in `ac4acad` before this
  run.

**The runs and documents that led to it.**
- [E11's first run](../E11-20261215T051847Z-8ec6b5c-pilot/decision.md) found that no cheap lever
  reaches the bar of ρ₈ = 0.5, and that arms I and B make the same update. ρ₈ measures how far
  two independent updates of 8 groups agree, from 0 (pure noise) to 1 (a common direction).
- The [literature review](../../../../docs/findings-2026-12-14-literature-review-no-learning.md)
  found that the most consistent advice for multi-turn agents is to give each move its own
  credit.
- [E10's second run](../E10-20261215T201144Z-906ab6b-pilot/decision.md) found, from saved data,
  that states recur often enough for M2. It also found that neither method separates arms I and
  B in the advantages. It fixed four predictions for this run.

**The terms.**
- **Per-game credit** is today's rule: every move of a game gets the same advantage, the game's
  return minus its group's mean.
- **Per-move credit** gives each move its own advantage, from its *reward-to-go*: the rewards
  from that move to the end of the game.
  - **M1** compares a move's reward-to-go with the mean over the group's games still playing at
    that move number.
  - **M2** (anchor states, as in GiGPO) compares moves made from the same set of remaining
    candidates.
- **The bar.** A method passes at one temperature if both of these hold:
  - for arm I and for arm B, ρ₈ under the method minus ρ₈ under per-game credit, on the same
    groups, has a 95% interval above 0;
  - the *distinct share* of arms I and B is at least 0.01. It is 1 − cos² between the two arms'
    updates of the same batch: the part of arm I's update that arm B's does not share.

The run plays a new draw of samples (`play_seed` 1215) of the same 48 training games as the
first run, at T = 1.0 and 1.3. It also repeats the first run's lever screen on them.

## Observed
Predictions:
                                  name  observed op  threshold  passed
      baseline_rho8_inside_e4_interval  1.000000 ==       1.00    True
                   rho8_mixed_arm_I_T1  0.512639 >=       0.30    True
rho8_mixed_expected_minus_sampled_B_T1 -0.100751  >       0.00   False
    mixed_share_rises_with_temperature  1.000000 ==       1.00    True
              same_batch_cosine_I_B_T1  0.999713 >=       0.99    True
              distinct_share_I_B_m1_T1  0.001657  <       0.01    True
              distinct_share_I_B_m2_T1  0.000750  <       0.01    True
                   rho8_gain_I_m2_T1.3  0.006113  >       0.00    True
                   rho8_gain_I_m1_T1.3  0.011829 <=       0.00   False

Gates:
                            name  observed op  threshold  passed
        parity_relative_residual  0.015499 <=      0.020    True
            logprob_gap_mean_max  0.001955 <=      0.010    True
weighted_gradient_relative_error  0.000000 <=      0.001    True
     move_rewards_sum_to_returns  1.000000 ==      1.000    True
      replayed_states_match_live  1.000000 ==      1.000    True

Levers that pass the screen:
Empty DataFrame
Columns: [temperature, arm, G, selection, rho8, lower_95, x_today]
Index: []

Per-move credit, the bar (section 7; skipped temperatures: []):
 temperature method  rho8_gain_lower_I  rho8_gain_lower_B  distinct_share_I_B  passes
         1.0     m1            -0.0587            -0.0580              0.0017   False
         1.0     m2            -0.0825            -0.0851              0.0007   False
         1.3     m1            -0.0273            -0.0254              0.0008   False
         1.3     m2            -0.0148            -0.0158              0.0007   False

Decides: no key in configs/explore/shared.json (a diagnostic screen).

## Interpretation
- **Neither method passes the bar, at either temperature.** Both halves of the bar fail every
  time.
- **Per-move credit does not raise the signal.** The table gives ρ₈ on all groups of 4. Next to
  each method is its *gain*: its ρ₈ minus per-game credit's ρ₈, on the same groups. The 95%
  interval of a gain is *paired*: both values come from the same samples, so the noise they share
  cancels. It is a *jackknife over games*: the gain is recomputed with one game left out at a
  time.

  | T | Arm | Per-game | M1 | Gain of M1 | M2 | Gain of M2 |
  |---|---|---|---|---|---|---|
  | 1.0 | I | 0.125 | 0.122 | −0.002 (−0.059 to +0.054) | 0.099 | −0.026 (−0.083 to +0.031) |
  | 1.0 | B | 0.118 | 0.112 | −0.006 (−0.058 to +0.047) | 0.090 | −0.028 (−0.085 to +0.029) |
  | 1.3 | I | 0.071 | 0.083 | +0.012 (−0.027 to +0.051) | 0.077 | +0.006 (−0.015 to +0.027) |
  | 1.3 | B | 0.068 | 0.080 | +0.012 (−0.025 to +0.050) | 0.073 | +0.005 (−0.016 to +0.026) |

  - Every interval contains 0, so no gain is shown.
  - **Any gain is at most about 0.05** in ρ₈, at the upper ends. The intervals are narrow
    because they are paired. So this is fairly firm evidence against a large gain, from one
    draw of 48 games. It is not evidence against a small one.
  - A gain of 0.05 would not matter much. Today's ρ₈ is about 0.1, and the screen's bar for a
    lever is 0.5.
  - On groups with a win and a loss only, the gains are no different. At T = 1.0 they are
    −0.015 (M1) and −0.067 (M2); at T = 1.3, +0.023 and +0.016. Every interval contains 0. These
    come from 17 to 37 groups, so they are weak evidence either way.
- **Per-move credit does not separate arms I and B.**
  - The distinct share is 0.0017 (M1) and 0.0007 (M2) at T = 1.0, and 0.0008 and 0.0007 at
    T = 1.3. Per-game credit gives 0.0006 at both temperatures.
  - M1 raises it about threefold at T = 1.0, but it stays far below 0.01.
  - Both of E10's predictions for this half passed. The margin is wide: the largest value is a
    sixth of the bar.
- **Why so little changes** (found after the run, `post_run_check.py`, check 3).
  - Per-move credit barely turns the update. The check compares, for each arm, the update of
    the whole batch under a method with the update under per-game credit, on the same samples.
  - At T = 1.0 their cosine is 0.98 for both methods: only about 3–4% of the update is a new
    direction.
  - At T = 1.3 it is 0.94 for M1 (12% new) and 0.99 for M2 (3% new).
  - The small new part adds no common direction across games, since ρ₈ does not rise.
- **A likely reason, from E10's second run** (an explanation that fits the numbers, not a
  measured cause):
  - the reward-to-go has no discount, so every move still carries the game's outcome: +1 for a
    win;
  - the parts that differ between moves are small next to it. The move cost is 0.01 per move.
    Arm I's bonus is at most λ = 0.2 over a whole game, and at most λ/H0 = 0.05 for a question
    asked with 2 candidates left (H0 = 4 bits, the uncertainty at the start).
- **E10's two predictions on the gain at T = 1.3 are not decided by the data.**
  - M2's gain was predicted above 0. It is +0.006, but its interval runs from −0.015 to +0.027.
  - M1's gain was predicted at or below 0. It is +0.012, and its interval runs from −0.027 to
    +0.051.
  - The prediction table counts the first as passed and the second as failed, on the sign of
    the point value only. Neither is evidence for the reason given with it.
- **The first run's values at T = 1.0 do not replicate** (`post_run_check.py`, check 4). The
  two runs played the same 48 games, with different draws of samples. Per-game ρ₈ for arm I:

  | T, groups | First run | This run | Difference (95% interval) |
  |---|---|---|---|
  | 1.0, all | 0.005 (SE 0.038) | 0.125 (SE 0.100) | +0.12 (−0.09 to +0.33) |
  | 1.0, with a win and a loss | 0.055 (SE 0.233) | 0.513 (SE 0.212) | +0.46 (−0.16 to +1.08) |
  | 1.3, all | 0.096 (SE 0.043) | 0.071 (SE 0.035) | −0.03 (−0.13 to +0.08) |
  | 1.3, with a win and a loss | 0.230 (SE 0.085) | 0.171 (SE 0.074) | −0.06 (−0.28 to +0.16) |

  - T = 1.3 replicates. T = 1.0 moves by a lot. Every difference is within the two runs' noise,
    so neither run is shown to be wrong. But each single value at T = 1.0 is weak evidence.
  - At T = 1.0 only about 17 of 96 groups hold a win and a loss, from about 13 games. So the
    estimate depends on which few games happen to lose. Even the jackknife SE moved, from 0.038
    to 0.100, on the same games.
  - Within this run, T = 1.3 is not above T = 1.0. The difference is −0.05 (−0.26 to +0.15) on
    all groups. The interval is wide: this run neither shows nor rules out a gain from T = 1.3.
  - So the first run's reading, that T = 1.3 measurably raises the signal, depended on a value
    at T = 1.0 that was probably low by chance.
  - What does replicate is that T = 1.3 doubles the share of groups with a win and a loss:
    from 0.18 to 0.39 here, and from 0.19 to 0.38 in the first run.
  - Pooled at T = 1.0 over E4 (64 other games) and the two runs:
    - **on all groups:** 0.03 (−0.03 to +0.10) with inverse-variance weights, or 0.09 as a
      plain mean. The weights lean on the first run's small SE, which may itself be too small.
      So the pooled value is weak evidence;
    - **on groups with a win and a loss:** 0.38 (0.13 to 0.62). That is three draws, but the
      interval is still wide, so it is weak evidence for the value. *Filtering* means training
      only on these groups. Whether it beats all groups was not tested here on the same
      samples.
- **The first run's lever screen gives the same answer on these samples: no lever passes.** The
  closest rows fail on cost or on the lower end of their interval:
  - groups of 8 with a win and a loss, scored by the expected outcome, at T = 1.0: ρ₈ 0.61
    (lower end 0.23), at a modelled 3.2× the time per update. The *expected outcome* scores the
    final guess by its chance of being right, 1 over the candidates left, instead of by its
    result;
  - filtering at T = 1.0: 0.51 (lower end 0.10), at a modelled 2.1×.

  The expected outcome again fails to raise arm B's signal in groups with a win and a loss
  (−0.10), as in the first run.
- **Play matches the first run.**
  - The win rate is 0.95 at T = 1.0 and 0.87 at 1.3.
  - Moves that are neither a new question nor a guess (malformed or repeated moves) are 3% at
    T = 1.0 and 13% at 1.3.
  - With 2 candidates left, 73% of new questions cannot tell the two apart (74% at 1.3).

## Alternative explanation
- **The baselines may be too noisy in groups of 4.**
  - M1 averages over at most 4 games, and M2's pools hold few moves.
  - A noisy baseline adds noise to every move's advantage, and that could hide a real gain.
  - M2's lower ρ₈ at T = 1.0 (gain −0.026) fits this, but its interval contains 0. This was not
    measured.
- **Another per-move design might differ more from per-game credit.**
  - Both screened methods keep the whole outcome in every move's reward-to-go. Two variants
    would take more of it out:
    - a discount on the reward-to-go;
    - method 3, which subtracts the exact value of each state under the greedy controller.
  - Neither was screened. So this run rules out M1 and M2 as built, not per-move credit in
    general.
- **ρ₈ is measured at the start only,** at learning rate 0. It may change as the policy trains.
- **λ is frozen at 0.2.** E10's first run found that a larger λ raises the per-game distinct
  share. Per-move credit at a larger λ was not screened.

## Next step, and the notebook that owns it
- **The reading rule's row "Nothing passes at either temperature" applies.** Per-move credit by
  M1 or M2 does not fix the signal. The next step is method 3 or another design change, as a
  team decision.
- **What does not follow.** These were planned only if a method passed (decided with the user
  on 2026-12-15):
  - the trainer change (per-token advantages in `GameGRPOTrainer`);
  - the extra arm I-game;
  - the re-runs of E4, E1, E5, E6 and E8.

  H1 and H2 stay as written, with per-game credit for every arm.
- **What this run adds to iteration 3's open team decision:**
  - **Per-move credit by M1 or M2 drops out as a signal lever.** Its gain is at most about
    0.05 in ρ₈. Method 3 is untested. It assumes that the greedy controller's state values are
    close to the policy's own.
  - **The temperature lever is weaker than the first run recorded.** T = 1.3's gain over
    T = 1.0 did not replicate. Its doubling of the groups with a win and a loss did.
  - **Screens of 48 games per temperature cannot rank levers** whose ρ₈ differs by less than
    about 0.2 at T = 1.0, where the signal sits in a few games. A further lever screen would
    need more games, or pooled draws.
  - **Separating arms I and B still needs a design change:** a larger λ, the average-information
    bonus, or another start.
- **The owner is the team decision.** No notebook re-runs because of this run, and no setting
  changes.
- **For the record:**
  - **Edits made in the notebook:** only `GIT_REF`, pinned to `ac4acad`. No cell was added or
    changed. The configuration is the committed one (`TIME_BUDGET_MIN` 240).
  - **`git_dirty` is false.**
  - **No prediction, gate or rule was changed after the data were seen.**
  - **The record and `summary.json` agree.** Nothing was set by hand after the gates ran.
  - **The "Why this run" section was added to this record after the run.** The notebook at
    `ac4acad` predates that section of the template (`436a1be`). The executed notebook's
    decision cell therefore has no such section.

## Confidence and caveats
- **The measurements are sound.**
  - All five gates pass:
    - the *parity check*: the real trainer's gradient against the one this notebook builds, at
      T = 1.3, on the T4 in fp16 (half precision). The relative difference is 0.015;
    - the *log-prob gap*: the sampler's log-probabilities against the recomputed ones, 0.002 on
      average;
    - the weighted-gradient check;
    - the per-move rewards add up to the stored returns, on all 768 samples;
    - replaying each game reproduces its logged states, on all 768 samples.
  - Independent code reproduces all 24 rows of the per-move screen (`post_run_check.py`,
    check 2). It starts from the run's *Gram matrices*: the dot products between all pairs of
    the samples' gradients, which the run saves.
  - Each Gram matrix has its own row map, and the map matches that temperature's samples
    (check 1).
- **One check is limited.**
  - The weighted-gradient check uses equal weights on every move. So it cannot see fp16
    rounding on small, uneven per-move weights.
  - No per-move gradient was compared with a full-precision reference.
  - If such rounding mattered, it would most likely blur the small per-move terms. That works
    against a gain, so it could hide a small one.
- **The samples are modest:** 48 games per temperature, one draw.
  - The gains are paired on the same samples, so their intervals are narrow, about ±0.02 to
    ±0.06. That makes the null result on the gains fairly firm: a large gain is ruled out, and
    a small one is not.
  - Any single ρ₈ at T = 1.0 is weak evidence (above).
- **Seven of nine predictions passed.** Of the two failures:
  - the expected outcome failed, as in the first run;
  - M1's gain was predicted at or below 0 and came out at +0.012, which is undecided (above).
- **None of this run's data was seen before the run.** The notebook's smoke fixture comes from
  the first run's logs.
- **Both temperatures ran within the budget.** Each took about 70 minutes, with 95 of 240
  minutes left. No temperature was skipped.
- **These are training games, played by the start policy.** The temperature caveat of Eq. E11.7
  applies to any use of T = 1.3: a run at 1.3 improves the policy as it plays at 1.3.
- **The large raw files stay in the run's Drive zip.** They are `samples.jsonl`,
  `sample_turns.jsonl`, `per_move.jsonl`, the two Gram matrices (29 MB each) and `parity/`.
  - The zip is `egrpo-shared/E11/20261215T203138Z-ac4acad-pilot.zip`, sha256 `616da220…`, as
    the last cell printed.
  - The local copy used for these checks has the same sha256.
- **The executed notebook** (`notebook.ipynb`) is not in the run zip. It was downloaded from
  Colab after the run, and differs from the committed notebook only in `GIT_REF`.
