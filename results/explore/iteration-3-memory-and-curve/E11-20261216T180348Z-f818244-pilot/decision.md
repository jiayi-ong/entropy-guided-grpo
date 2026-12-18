# E11 decision record (20261216T180348Z-f818244-pilot, mode pilot)

## Why this run
This is E11's fourth run: a diagnostic, and a re-run of E11 after a named change (`f818244`).
It measures M4, state-value credit, in real gradients at learning rate 0.

The decision of 2026-12-15 set aside per-move credit by M1 and M2, which still gave each move
its game's outcome. The findings report of 2026-12-16
(`docs/findings-2026-12-16-step-level-credit.md`) proposed M4: each move gets its reward plus
the change in the policy's own value of the state, V(k), with k the candidates left. E10's fifth
and sixth runs measured it at the advantage level, on E11's three earlier draws
(`E10-20261216T091658Z-40e48bb-pilot`):
- with 2 left, a deciding question gets +0.165 and a wasted one −0.010, with almost no spread;
- arm I scored against arm B's values (`sv_task`) differs from arm B (distinct share 0.083);
  scored against its own values (`sv_own`) it does not (0.002).

This run asks whether that holds in real gradients. It changes four settings from the third
run, and nothing else:
- `credit_methods` is `sv_own` and `sv_task`. Arm B's M4 credit is the same in both, so the
  Gram matrix has four blocks: h, `I_sv_own`, `B_sv` and `I_sv_task`;
- each game's values come from E10's sixth run's `state_value_sums.csv` (checked by sha256),
  with that game's own E10 samples left out, and E10's groups of rare states (13 to 15 left);
- 48 training games (the first 48, which every E10 draw played), at T = 1.0 only;
- `play_seed` 1217, so the samples are new, and not the ones the values came from.

The bar is read in two halves: **the signal** (the paired ρ₈ gain over per-game credit has a
95% interval above 0, for arm I and for arm B) and **the separation** (a distinct share of arms
I and B of at least 0.01). Four predictions and the reading rule were committed in `f818244`,
before the run.

## Observed
Predictions:
                                  name  observed op  threshold  passed
      baseline_rho8_inside_e4_interval  1.000000 ==       1.00    True
                   rho8_mixed_arm_I_T1  0.377530 >=       0.30    True
rho8_mixed_expected_minus_sampled_B_T1 -0.205932  >       0.00   False
              same_batch_cosine_I_B_T1  0.999661 >=       0.99    True
                 rho8_gain_B_sv_own_T1  0.063645  >       0.00    True
                rho8_gain_I_sv_task_T1  0.067463  >       0.00    True
         distinct_share_I_B_sv_task_T1  0.003948 >=       0.01   False
          distinct_share_I_B_sv_own_T1  0.000262  <       0.01    True

Gates:
                            name  observed op  threshold  passed
        parity_relative_residual  0.013352 <=      0.020    True
            logprob_gap_mean_max  0.001973 <=      0.010    True
weighted_gradient_relative_error  0.000000 <=      0.001    True
     move_rewards_sum_to_returns  1.000000 ==      1.000    True
      replayed_states_match_live  1.000000 ==      1.000    True
             sv_values_supported  1.000000 ==      1.000    True
            sv_credit_identities  1.000000 ==      1.000    True

Levers that pass the screen:
Empty DataFrame
Columns: [temperature, arm, G, selection, rho8, lower_95, x_today]
Index: []

Per-move credit, the bar (section 7; skipped temperatures: []):
 temperature  method  rho8_gain_lower_I  rho8_gain_lower_B  distinct_share_I_B  signal_passes  separation_passes  passes
         1.0  sv_own            -0.0305             -0.039              0.0003          False              False   False
         1.0 sv_task            -0.0350             -0.039              0.0039          False              False   False
M4's values: e10 (E10-20261216T091658Z-40e48bb-pilot, rare states pooled at 30 moves, leave one game out: True).

Decides: no key in configs/explore/shared.json (a diagnostic screen).

## Interpretation
Terms used below:
- **ρ₈:** how far two independent updates of 8 groups point the same way, from 0 to 1.
- **B_noise:** the number of groups an update would need for ρ = 0.5. ρ₈ = 1 / (1 + B_noise / 8).
- **Distinct share:** the part of arm I's update that arm B's update does not contain,
  1 − cos², from 0 (the same direction) to 1.
- **Advantage level / real gradients:** E10 measures credit as numbers per move (each token
  counted as its own direction). This notebook measures the actual gradients of the model.

Findings:
- **The gradients can be trusted.** All seven gates pass. The per-game gradients reproduce the
  trainer's within 1.3% (the gate is 2%), and the log-probabilities match play within 0.002 on
  average. Every value M4 used rests on at least 30 moves, and the credits satisfy both of M4's
  identities. `post_run_check.py` recomputes ρ₈ and the distinct shares from the raw Gram matrix
  with the committed library code, and they match to within 10⁻⁹.
- **Neither half of the bar passes, for either version.** So, by the reading rule committed
  before the run, M4 is set aside. The two halves fail for different reasons.
- **The signal half: M4 about doubles ρ₈, but one draw of 48 games cannot tell this from 0.**
  - On all groups, ρ₈ rises from 0.063 to 0.127 for arm B, and from 0.065 to 0.132 to 0.136 for
    arm I. B_noise halves, from about 117 groups to about 53.
  - The paired gain is +0.064 for arm B (SE 0.052), +0.067 for arm I under `sv_task` and +0.071
    under `sv_own`. Every 95% interval runs from about −0.04 to about +0.17. The two
    predictions on the point gain (> 0) passed; the bar needs the lower end above 0.
  - On the 15 groups with a win and a loss, ρ₈ rises from 0.38 to 0.64 (gain +0.26, SE 0.15,
    lower end −0.035).
  - For comparison, M1 and M2 in E11's second run (another draw of the same 48 games) had gains
    whose upper ends were at most about 0.05. M4's point gain is above those upper ends, but
    the two runs did not play the same samples.
- **The separation half: in real gradients, M4 does not separate the arms.** The distinct
  share under `sv_task` is 0.0039, against the 0.01 bar and the 0.083 E10 measured at the
  advantage level. That prediction (≥ 0.01, expecting about 0.03) failed. Under `sv_own` it is
  0.0003, as predicted.
- **Why the separation shrinks** (found after the run, `post_run_check.py`):
  - it is not the new samples: at the advantage level, on this run's own samples, `sv_task`
    gives 0.082, as E10 found;
  - it is the gradients. Arm I's update under `sv_task` is arm B's update plus a bonus part.
    At the advantage level the bonus part is 0.32 of arm B's in size; in real gradients it is
    0.067. The bonus part also points slightly more along arm B's update (cosine 0.28 against
    0.18). Both together give 0.0039;
  - the shrink happens inside each sample, not in the sum over samples: each sample's bonus
    part is 0.068 of its arm-B part in size, and both add up over the samples about equally (the
    squared size of each sum is 3.3 and 3.5 times the sum of the samples' squared sizes);
  - one explanation is ruled out: the early questions that carry most of the bonus are not
    sampled almost surely. Their sampled ids have a surprisal of about 2.0 nats, the same as
    questions with 2 left (2.16), so their gradients are not small for that reason. Which
    property of the gradients shrinks the bonus part is not known from the saved data, which
    holds one gradient per sample and block, not one per move.
- **M4's credit holds on new samples.** With 2 left, a deciding question gets +0.165 (SD
  0.003, 214 moves) and a move that leaves 2 gets −0.010 (SD 0.000, 842 moves), exactly as in
  E10. Per-game credit gives them +0.033 (SD 0.12) and −0.065 (SD 0.24). The values E10
  estimated carry over to samples they were not estimated from.
- **The other predictions:** the per-game baseline (ρ₈ 0.065) lies in E4's interval; arm I's
  ρ₈ on groups with a win and a loss is 0.38 (≥ 0.3); arms I and B make the same per-game
  update (cosine 0.9997). Scoring the guess by its expected outcome lowers ρ₈ on groups with a
  win and a loss by 0.21; this prediction has now failed in all four runs.
- **Play matches the earlier draws:** 93.5% of games won, a mean M of 9.27, 16% of groups of 4
  with a win and a loss, and 77% of questions asked with 2 left could rule nothing out.
- **Time:** 65 minutes for 384 samples with four gradient passes each (estimate 55 to 65), and
  173 of 240 minutes were left.

## Alternative explanation
- **The signal gain may be noise.** Its standard error is 0.052, close to the gain itself. The
  per-game ρ₈ at T = 1.0 has ranged from 0.002 to 0.153 across draws. The gain is paired on the
  same samples, which removes most of that spread, but not all.
- **The gain may come from more groups taking part, not from better credit.** Under per-game
  credit, an all-won group (most groups) carries almost no advantage. Under M4, every game
  that reaches 2 left carries credit on its deciding question. Both readings predict a higher
  ρ₈; this run cannot tell them apart. The mechanism matters little for the decision: either
  way, the update would be more consistent.
- **The values are fixed, and from other samples.** They come from E10's draws of the same
  games at the same start. In training they would have to follow the policy as it changes,
  which this run does not test.
- **The advantage-level screen overstates separation by a varying factor.** Here the factor is
  about 3 for per-game credit (0.0019 against 0.0007), 7 for `sv_own` (0.0019 against
  0.0003), and 21 for `sv_task` (0.082 against 0.0039). So
  E10's advantage-level distinct shares for per-move credit (its second, fifth and sixth runs)
  are upper bounds, not estimates. E10's reward-form screens (third and fourth runs) are not
  affected: they used the real per-game gradients that E11 saved.

## Next step, and the notebook that owns it
- **By the committed reading rule, M4 is set aside**, with these measured reasons: it does not
  separate arms I and B in real gradients (0.0039), and its signal gain (+0.064, SE 0.052) is
  not shown at 48 games. H1 and H2 keep per-game credit. No setting changes.
- **Separation:** M4 with `sv_task` leaves the list of candidates for separating the arms. The
  remaining candidates (a larger λ, the average-information bonus, a penalty on wasted
  questions, a start where information and outcome come apart) are reward-form questions, owned
  by E10's reward-form screen in real gradients.
- **Signal: a team decision.** Revisiting the signal half would need more precision, not a
  new rule. With the same spread, the gain's standard error falls to about 0.030 with three
  times the games, which would just show a gain of 0.065 if it holds. One way: one more E11 run
  with 96 new games (a new `play_seed`) and only the h and `B_sv` blocks (about 56 GB of scratch,
  about 70 minutes), pooled with this run. That is the team's call; this record does not
  commit to it.
- **This run does not join E10's reward-form screen as a draw.** Its samples are new, but its
  Gram matrix holds M4 blocks that E10's reward-form code does not read, and E10's next screen
  has not been set.

## Confidence and caveats
- **One draw of 48 games at one temperature.** Each ρ₈ here has a standard error of 0.07 to
  0.09, and each paired gain about 0.05.
- **The run is verified.** The executed notebook differs from `f818244` only in `GIT_REF`,
  which was pinned to that commit, and `git_dirty` is false. The raw files in the zip are
  checked by sha256 in `post_run_check.py`.
- **Found after the run.** Steps 3 to 6 of `post_run_check.py` (the advantage-level shares on
  this run's samples, the split of the bonus part, the credit with 2 left, and the surprisal
  check) were not committed before the run. They explain the result; they did not set the bar.
- **At learning rate 0 and the start policy only.** M4's values were fixed from E10's draws.
- **The cost model (Eq. E11.6) and the temperature caveat (Eq. E11.7) do not apply:** one
  temperature, and no lever adopted.
- **The large raw files stay in the Drive zip** `egrpo-shared/E11/20261216T180348Z-f818244-pilot.zip`,
  sha256 `3f06de7a09f4ce92726621177b9d9de128331a091efc36480b1eda28d858c796`: the Gram matrix,
  the samples, the turn log and `per_move.jsonl`. The executed notebook (`notebook.ipynb`) was
  downloaded from Colab after the run.

## Note added after E15 (2026-12-18)
- **In real training, M4 with `sv_task` did separate arms I and B.** E15, the main run, trained
  arms B, I and U with M4 for 60 updates at c = 0.05, learning rate 2e-5 and λ = 1 (record
  `E15-f8c706a-d29714d5-main`). Arm I ended asking 0.88 fewer questions per game than arm B, with
  more informative early questions, and played the test games in 0.89 fewer moves (95% interval
  0.63 to 1.16).
- **How this changes the reading above.** The distinct share of 0.0039 measured here is the
  bonus's share of one update's direction at the start, at learning rate 0. It said the arms'
  single updates barely differ. A possible reading of E15, not measured: at each state the
  bonus favours the more informative question, so its small share keeps one direction from
  update to update and adds up over a run, while the rest of the update is mostly noise. The
  alternative is not ruled out: under `sv_task` the bonus is not centred (its mean credit per
  move is +0.10 to +0.12 in arms I and U), so arms I and U got a larger push toward their own
  sampled questions, and they moved three to four times further from the start than arm B (KL).
  Either way, a small distinct share per update does not mean the arms stay the same in
  training. With per-game credit, E14's ten pairs found no gain of arm I over arm B on the test
  games (−0.06 moves, −0.32 to +0.21; on `feat/hyperparameter-tuning`).
- **The decision this record took** (M4 set aside for H1 and H2) was revisited by the team on
  2026-12-17 (`docs/decision-2026-12-17-step-level-credit.md`), before E15 ran.
- **The text above is unchanged.**
