# E11 decision record (20261216T031700Z-a4b8da0-pilot, mode pilot)

## Why this run
This is E11's third run: one more draw of samples for E10's reward-form screen. It tests no new
lever of its own.

E10's third run (`E10-20261216T024151Z-12802a7-pilot`) screened reward forms on the gradients
of E11's first two runs, and found two draws of 48 games too noisy. At T = 1.0 the two runs
measured ρ₈ = 0.002 and 0.118 for arm B, on the same games. The team chose (2026-12-16) to add a
third draw before deciding the GPU probe. This run changes four settings from the second run,
and nothing else (`a4b8da0`):
- T = 1.0 only;
- 96 training games: the same first 48, and 48 more;
- per-game gradients only (`credit_methods` is empty), so the Gram matrix holds the h block
  alone;
- `play_seed` 1216 (the second run used 1215).

E10's fourth-run predictions were committed with these settings, before this run.

## Observed
Predictions:
                                  name  observed op  threshold  passed
      baseline_rho8_inside_e4_interval  1.000000 ==       1.00    True
                   rho8_mixed_arm_I_T1  0.473113 >=       0.30    True
rho8_mixed_expected_minus_sampled_B_T1 -0.057894  >       0.00   False
              same_batch_cosine_I_B_T1  0.999899 >=       0.99    True

Gates:
                            name  observed op  threshold  passed
        parity_relative_residual  0.012430 <=      0.020    True
            logprob_gap_mean_max  0.002036 <=      0.010    True
weighted_gradient_relative_error  0.000000 <=      0.001    True
     move_rewards_sum_to_returns  1.000000 ==      1.000    True
      replayed_states_match_live  1.000000 ==      1.000    True

Levers that pass the screen:
Empty DataFrame
Columns: [temperature, arm, G, selection, rho8, lower_95, x_today]
Index: []

Per-move credit, the bar (section 7; skipped temperatures: []):
Empty DataFrame
Columns: []
Index: []

Decides: no key in configs/explore/shared.json (a diagnostic screen).

## Interpretation
Terms used below:
- **ρ₈:** how far two independent updates of 8 groups point the same way, from 0 to 1.
- **A group with a win and a loss:** a group of 4 samples of one game in which at least one
  sample won and one lost.

Findings:
- **The gradients can be trusted.** All five gates pass. The per-game gradients reproduce the
  trainer's within 1.2% (the gate is 2%). The log-probabilities match play within 0.002 on
  average. The weighted-gradient check is exact. The per-move rewards add up to the returns, and
  replaying each game reproduces its states.
- **The signal at T = 1.0 is higher on this draw.** Arm B's ρ₈ is 0.153 (SE 0.059) over the 96
  games, and arm I's is 0.161 (SE 0.059). Both lie in E4's interval [−0.06, 0.32], so that
  prediction passed.
  - On the 48 games shared with the first two runs, arm B's ρ₈ is 0.084 (SE 0.085). On the 48
    new games it is 0.208 (SE 0.072). This split was computed after the run from the saved Gram
    matrix; it is not in the notebook.
  - So three draws of the same 48 games give 0.002, 0.118 and 0.084. Each value has a standard
    error of about 0.08, so this spread is about what sampling noise gives.
- **Groups with a win and a loss carry a strong signal.** 46 of the 192 groups (24%) have both.
  There, arm I's ρ₈ is 0.47 (SE 0.11), and the prediction (≥ 0.3) passed. The first two runs
  gave 0.055 and 0.51.
- **Scoring the guess by its expected outcome does not help.** In groups with a win and a loss,
  arm B's ρ₈ is 0.058 lower with it. This prediction has now failed in all three runs (−0.025,
  −0.101 and −0.058).
- **Arms I and B make the same update at today's weights.** Their same-batch cosine is 0.9999,
  a distinct share of 0.0002. The prediction (cosine ≥ 0.99) passed.
- **Play matches the earlier draws:** 93.1% of games won, a mean M of 9.38, and 73% of new
  questions asked with 2 candidates left could rule nothing out.
- **Time:** 34 minutes for 768 samples, against the 40 to 45 estimated.

## Alternative explanation
- **The new games may carry more signal than the old ones.** This draw's higher ρ₈ comes partly
  from its 48 new games (0.208, against 0.084 on the shared ones). The two values are within
  about 1.1 combined standard errors of each other, so this may also be noise. E10's fourth run
  treats every game as its own unit, so the new games add both pairs and noise there.
- **The first run's near-zero value may reflect its seeding or its code** (`8ec6b5c`, play
  seeded only through the parity trainer's seed). On the shared games, this draw's value (0.084)
  lies between the two earlier ones, which fits sampling noise better.

## Next step, and the notebook that owns it
- **This run joins E10's reward-form screen as draw 3.** The entry added to E10's `e11_draws`:
  run `E11-20261216T031700Z-a4b8da0-pilot`, zip `20261216T031700Z-a4b8da0-pilot.zip`, sha256
  `2b03665adeeddfbb894e16c65a863d04ff61f350916bdfec909ed1bd707f043b`, 96 games, temperatures
  [1.0], Gram format `"blocks"`, and this folder's `screen.jsonl` as its saved screen.
- **E10's fourth run** (CPU, about 10 minutes) then screens the three draws, with the pooled
  held-out check and the predictions committed in `a4b8da0`, before this run.
- No lever passes this notebook's own screen, and it decides no key.

## Confidence and caveats
- **One draw of 96 games at one temperature.** Each ρ₈ here has a standard error of about 0.06,
  and about 0.08 for each half of the games.
- **The run is verified.** The executed notebook differs from `a4b8da0` only in `GIT_REF`, which
  was pinned to that commit, and `git_dirty` is false. After the run, ρ₈ of arms I and B was
  recomputed from the saved Gram matrix and matches the saved values to within 10⁻⁶. The first
  48 games are the earlier draws' 48, in the same order. Only 52 of their 384 samples have the
  same move count as the second run's, so this is a new draw.
- **The cost model (Eq. E11.6) and the temperature caveat (Eq. E11.7) do not apply:** one
  temperature, and no lever adopted.
- **The large raw files stay in the Drive zip** `egrpo-shared/E11/20261216T031700Z-a4b8da0-pilot.zip`,
  sha256 `2b03665a…`: the Gram matrix, the samples, the turn log and `per_move.jsonl`. The
  executed notebook (`notebook.ipynb`) was downloaded from Colab after the run.
