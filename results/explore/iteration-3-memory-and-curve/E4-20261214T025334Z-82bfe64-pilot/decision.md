# E4 decision record (20261214T025334Z-82bfe64-pilot, mode pilot)

## Observed
Predictions:
                                   name  observed op  threshold  passed
same_outcome_advantage_mass_share_group  0.781574  >        0.5    True
 same_outcome_advantage_mass_share_none  0.154726  <        0.3    True
          gradient_agreement_per_update  0.130127  <        0.5    True

Gates:
                              name  observed op  threshold  passed
                 invariants_passed  1.000000 ==       1.00    True
                 nonfinite_updates  0.000000 ==       0.00    True
sampling_training_logprob_gap_mean  0.002031 <=       0.01    True

Proposed values: {"grpo.group_size": 4, "grpo.scale_rewards": "none", "grpo.loss_type": "dr_grpo", "grpo.beta": 0.04, "grpo.learning_rate": 2e-05, "shared_store.artifacts": {"e4_siblings": {"file_name": "e4_siblings-20261214T025334Z-82bfe64-pilot.zip", "drive_file_id": "<paste the Drive file ID>", "sha256": "14bde463dbccee0f5955546042826ab527c92e5ac8a4cc034853a04a45e98d9d"}}}

## Interpretation
- The update is still correct, now at micro-batch 2. All nine invariant checks passed. TRL's
  advantages and losses match the hand calculations, only the LoRA adapter changed, the frozen
  reference did not move, and equal returns gave a gradient of exactly 0.
- The gradient check (new in iteration 3) measured 64 groups of 4 training games at the start, for
  arm I. All 64 gradients were finite.
  - ρ₈ = 0.130, with a 95% interval of -0.06 to 0.32 (jackknife over groups). Two independent
    updates of 8 groups agree to about 13%: about 87% of an update's squared size is sampling noise.
    The direct check agrees: 8 disjoint pseudo-updates have a mean cosine of 0.157.
  - B_noise = 53.5 groups. An update would need about 54 groups (about 214 games) for signal and
    noise to be equal. With the same estimates, ρ would be 0.23 at 16 groups per update, 0.37 at 32
    and 0.55 at 64.
  - The signal comes from the groups that hold a loss. 12 of the 64 groups (19%) had both wins and
    losses, and none were all lost. These 12 carry 99.4% of the summed squared gradient. The 52
    all-won groups, where only the move cost and the bonus differ, carry 0.6%, and their gradients
    barely agree with each other (ρ₁ = 0.008 ± 0.013, against 0.112 ± 0.166 for mixed groups). An
    update of 8 groups holds about 1.5 mixed groups.
  - The reading rule, confirmed before the run, reads ρ₈ between 0.1 and 0.5 as "both": the step
    size and the signal per update both limit progress. The interval's upper end (0.32) is below
    0.5, so the learning-rate path alone is ruled out. Its lower end is below 0.1, so the signal
    path alone is not.
- More groups per update is an expensive way to raise the signal. In the model behind B_noise
  (McCandlish et al., 2018), when an update is far below B_noise, the number of games needed for a
  given amount of progress barely depends on the update's size. Doubling the groups doubles the time
  per update and roughly halves the updates needed. An update of 54 groups would take about 9
  minutes on a T4. This is the model's prediction, not a measurement.
- Arms I and B would make almost the same update. This was computed after the run from the sibling
  samples, and was not a planned check. With G = 4 and no scaling, arm I's advantages have a cosine
  of 0.9992 with arm B's on the same games. The bonus is 0.26% of arm I's squared advantage, about
  5% of its length. Even a success-only reward (T) has a cosine of 0.991 with arm I. For a given
  batch the update is linear in the advantages, so the difference between the two arms' updates
  comes only from that small part. The gradient check shows the same thing from another side: groups
  where only the move cost and the bonus differ carry 0.6% of the gradient.
- For the main runs, this matters more than the flat curve. A larger learning rate or more signal
  could make every arm learn, but neither would make arms I and B learn differently. The share of
  the update that the bonus controls is set by its weight (λ = 0.2, frozen by E5) and by the choice
  of no scaling (E4).
- The section-3 results repeat iteration 2 exactly, because the samples are the same (see the
  caveats). Under group scaling, same-outcome groups carry 0.78 of arm I's advantage mass
  (prediction: above 0.5), and 0.15 without scaling (prediction: below 0.3), so the scaling stays
  "none". Arm B is informative in 99.2% of groups, 7.94 per update at G = 4, so G stays 4. The
  log-prob gap between sampling and training has a mean of 0.0020 (gate 0.01) and a maximum of
  0.077.
- Under the decided settings the KL stayed low. Its mean over the last third of the updates was
  0.0030 (alarm 0.02), and the largest single value was 0.0171, at update 11. The learning-rate rule
  keeps 2e-5.
- With the real trainer at micro-batch 2, an update took 82.5 s (71 to 92 s), 23% of it rollout.
  That confirms E1's 88 s within 10%. 150 updates take about 3.4 hours.

## Alternative explanation
- A different draw of training games could give a different ρ₈. The estimate rests on the 12 mixed
  groups: dropping any one of them moves ρ₈ between 0.086 and 0.173.
- The check measures the start only, and arm I only. The signal can change as the policy moves.
- The reading rule assumes plain gradient descent, and the trainer uses AdamW. Its momentum (β₁ =
  0.9) is a running average over roughly the last 10 to 20 updates. If the mean gradient stays
  steady, the direction it applies would agree about 0.74, not 0.13 (a model estimate, not
  measured). Adam also divides each weight's step by the gradient's typical size, which noise
  dominates here, so the step along the signal stays small. Both points suggest the step size
  matters more than ρ₈ alone says.
- The mean gradients of same-outcome and mixed groups have a cosine of -0.62, but its jackknife
  standard error is 0.54, so it cannot be told apart from 0. The same-outcome mean is also only 1%
  as long as the mixed mean, and changes the expected update by about 5%. So the reading table's row
  "the update partly cancels itself" does not apply.
- The training win rate rose within the run, from 0.927 over updates 1-6 to 0.981 over updates 12-16
  (Welch t = 2.3, first half against second half). It comes from 32 training games per update over
  16 updates, and the comparison was not planned before the run. Moves per game barely changed (9.24
  to 9.10). Iteration 2 showed that such changes within a run can be a setback and a recovery. E6
  measures learning on held-out games.
- The I-B comparison uses the warm start's samples. Once the arms train, their samples differ, but
  each arm's update starts from nearly the same direction.

## Decision, and the config keys to change
No key in configs/explore/shared.json changes value.
- grpo.group_size 4, grpo.scale_rewards "none" and grpo.loss_type "dr_grpo": unchanged. Their
  evidence is still iteration 2's run: this run recomputed it on 64 of the same 200 games, with
  identical samples. Their provenance stays with E4-20261209T074737Z-163ad0f-pilot.
- grpo.beta 0.04 and grpo.learning_rate 2e-05: unchanged by the KL rule. Their provenance moves to
  this run (iteration 3), which re-measured the KL with the real trainer at micro-batch 2.
- shared_store.artifacts.e4_siblings: keep iteration 2's artifact (200 games). This run's samples
  are identical to its first 64 games, so this run's zip is not registered and its Drive file ID is
  not needed.
- pending: unchanged ("grpo.updates_per_run": "E6").

The reading rule's outcome is "both". This record does not choose a lever: the I-B result above
bears on both levers and on the main comparison itself, so the next step is a team decision,
recorded in the iteration log (results/explore/README.md). The options:
- The learning-rate path: a new pre-registered rule in E4 (the current rule can only halve the
  rate), with its KL check, then E6 for the curve.
- The signal path: more losses per game (a higher sampling temperature, or a harder start), or more
  groups per update (expensive, as above).
- A design review: at this start the bonus is 0.26% of arm I's advantage, so even a working learning
  curve would not separate arm I from arm B. Reviewing λ, the scaling or the start would come before
  GPU time on the main runs.

## Confidence and caveats
- Confidence is high in the invariant checks, and in ruling out the learning-rate path alone: ρ₈'s
  upper bound is 0.32, against 0.5.
- Where ρ₈ lies between 0.1 and 0.5 is uncertain: the interval is wide, and 12 groups carry the
  signal.
- Confidence is high that arms I and B have nearly the same advantages at this start: all 400 groups
  of iteration 2's samples, which include this run's 128, give the same value. The advantage share
  stands in for the difference between the two arms' gradients, which this run did not measure.
- The 512 sibling samples are identical to iteration 2's for the same 64 dev games (the same moves,
  outcome and return in every sample). Sampling is reproducible across sessions and commits, but
  section 3 adds no new evidence.
- Memory: peak allocated memory was 7.92 GiB. Reserved memory reached 14.09 of 14.56 GiB, a running
  maximum since the session started; sampling reserves it, as in iteration 2. There was no
  out-of-memory error. E1 measured the worst case.
- The gradient check took 672 s for 64 groups (688 s in the first attempt). The run took about 50
  minutes on the notebook's budget clock, plus package installs.
- The first attempt (E4-20261214T020006Z-f9b0c70-pilot) stopped at a false alarm in the gradient
  check. This run used the fix.
- Follow-ups:
  - E5's I - B difference in dev moves (-0.45) came from one seed per arm, with each arm sampling
    its own games. Its record lists seed noise as the first alternative explanation. Updates this
    similar make that explanation more likely. E8 (seed variance) can test it.
  - If the signal path is chosen, the gradient check can be repeated at a higher sampling
    temperature (about 12 minutes) to test whether more losses raise ρ₈.

## Note added after the record (2026-12-13)
The record says that neither lever "would make arms I and B learn differently". That is too
strong. docs/findings-2026-12-13-arm-separation.md bounds it: in the best case, the part of arm
I's update that arm B's cannot reproduce could be up to about 11% as long as the update's
consistent part. It is still small, and the findings explain why: at the hint start, winning
means having resolved all uncertainty, so the bonus mostly repeats success and speed. The
executed notebook keeps the record as it was written.

## Added in the records review (2026-12-15)

These notes were added after the run by the review of the exploratory-run records
(`docs/findings-2026-12-15-explore-records-review.md`). The text above is unchanged.

**Why this run.** This is the flat-curve diagnosis (`docs/findings-2026-12-13-flat-curve.md`).
E6 had found a flat learning curve twice, and E4 and E5 had not learned either. E4's new gradient
check measures how far independent updates agree at the start (ρ₈). A reading rule, fixed before
the run, uses ρ₈ to choose between the learning-rate path and the signal path. The run also
re-audits the update at micro-batch 2. A first attempt (`E4-20261214T020006Z-f9b0c70-pilot`)
stopped at a false alarm in the weight check.

**Notes from the review.** None beyond the record and its added note.
