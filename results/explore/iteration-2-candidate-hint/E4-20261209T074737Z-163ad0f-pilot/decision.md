# E4 decision record (20261209T074737Z-163ad0f-pilot, mode pilot)

## Observed
Predictions:
                                   name  observed op  threshold  passed
same_outcome_advantage_mass_share_group  0.793819  >        0.5    True
 same_outcome_advantage_mass_share_none  0.175726  <        0.3    True

Gates:
                              name  observed op  threshold  passed
                 invariants_passed  1.000000 ==       1.00    True
                 nonfinite_updates  0.000000 ==       0.00    True
sampling_training_logprob_gap_mean  0.002005 <=       0.01    True

Proposed values: {"grpo.group_size": 4, "grpo.scale_rewards": "none", "grpo.loss_type": "dr_grpo", "grpo.beta": 0.04, "grpo.learning_rate": 2e-05, "shared_store.artifacts": {"e4_siblings": {"file_name": "e4_siblings-20261209T074737Z-163ad0f-pilot.zip", "drive_file_id": "<paste the Drive file ID>", "sha256": "bc865a84dd9af34b684d9e4e42a9c35ce27cde4e949100a3c4aca11ac0d3a39f"}}}

## Interpretation
- The update is correct with the candidate hint. All nine invariant checks passed. TRL's advantages and losses match the hand
calculations (loss differences of 3.1e-7 or less for grpo, bnpo and dr_grpo). TRL trains exactly the policy's own action tokens.
Only the LoRA adapter changed, the frozen reference did not move, and equal returns gave a gradient of exactly 0.
- With the hint, the start is in the opposite regime from the earlier pilots. It wins 92.9% of sampled games (1,486 of 1,600),
against 6.1% without the hint, and 138 of the 200 dev games won all 8 samples. It now guesses from the list: 1,397 games guessed
with one candidate left, and 1,396 of them won. Of the 114 losses, 104 are wrong guesses, mostly made with two candidates left (184
such games, 47% won, close to a coin flip), and 10 hit the move limit.
- The start's weakness is now wasted questions, not guessing. It asks 7.3 questions per game that the game executes; the greedy
controller plays about 5 moves. 41% of those questions have zero expected information gain, 3.0 per game. With two candidates left,
75% of its 3,641 questions have zero gain: both remaining candidates give the same answer.
- So 80% of groups of 4 are all-won and 0.3% are all-lost. Under group scaling, these same-outcome groups carry 79% of arm I's
advantage mass, and inside them group scaling cancels λ and c. Without scaling the share is 18%. Both predictions held and the rule
picks `none`, as in the earlier pilots, but for the mirror reason: the groups are all-won, not all-lost. The reason written next
to the predictions (most groups all-lost) does not apply to this run.
- Arm B is now informative in almost every group (99.75% at G = 4), because the move cost separates wins of different lengths. B
has 7.98 informative groups per update at G = 4 and 4.0 at G = 8, so the rule keeps G = 4. A success-only reward (T) would be
informative in only 20% of groups.
- At this start, the bonus does not point the update anywhere that speed does not already point it. Arm I's alignment with mean
question EIG is 0.078, against 0.080 for B and 0.075 for S (group-scaled, G = 4). Within a group, arm I's bonus correlates 0.76
with fewer moves (0.65 inside all-won groups), 0.44 with mean question EIG and 0.56 with winning. With δ = 0.95, a game that gets
its information in fewer moves earns a larger bonus, so in this regime the bonus mostly repeats the move cost.
- The log-prob gap between sampling and training is fp16 noise, not a bug. The mean is 0.0020, under the 0.01 gate, the 99th
percentile is 0.016, and the mean stays at 0.0015 to 0.0023 from move 1 to move 20. The cached driver does not drift over long
games. The maximum, 0.077, is above the few hundredths the notebook expects, but 99% of tokens are below 0.016.
- Under the decided settings (dr_grpo, no scaling), the mean KL stayed under the alarm. The mean per third of the updates was
0.012, then 0.010, then 0.007 (last third 0.0071, alarm 0.02). Eight single updates went above 0.02: updates 12, 13, 14, 16, 18,
38, 46 and 64, with a maximum of 0.074 at update 38. The rule uses the mean of the last third, so the learning rate stays at 2e-5.
- Unlike the previous run, the 80 updates changed play. On training games, the win rate rose from 95.9% over the first 40 updates
to 97.8% over the last 40, and games got shorter, from 9.3 to 8.4 moves. A Welch t-test over the 80 per-update values gives t = 2.3
for wins and t = -3.3 for moves. The bonus per game stayed at about 0.17. Gradient norms stayed below 0.02, far below the clip at
1.0, so clipping never acted.

## Alternative explanation
- The change in win rate and moves could come partly from which training games each update drew, because every update uses 8 new
games. The t-tests treat the 80 updates as independent samples, and they were not planned before the run.
- Shorter games and more wins could come from the success term and the move cost alone. In this regime the bonus is mostly a speed
signal, so this run cannot show that the bonus did anything arm B would not also have done.
- Unlike in the first pilot, rare sampled tokens do not explain the KL spikes. Four of the eight spike updates had no action token
with log-prob below -8, and 20 other updates had such a token and normal KL. The cause of the spikes is unknown.
- The KL is about twice the previous run's (last-third mean 0.0071 against 0.0032). The start adapter, the prompts (the hint line)
and the dr_grpo loss scale (divided by max_completion_length 1,360 instead of 560) all changed between the runs, so the two runs
cannot be compared update by update.
- The sibling samples are new. They use the same 200 dev games and seeds as the previous run, but a different start adapter and
prompt, so the runs share no samples.

## Decision, and the config keys to change
In configs/explore/shared.json:
- `grpo.scale_rewards`: "none" (unchanged; confirmed again, now with all-won groups)
- `grpo.loss_type`: "dr_grpo" (unchanged)
- `grpo.group_size`: 4 (unchanged)
- `grpo.beta`: 0.04 (unchanged)
- `grpo.learning_rate`: 2e-05 (unchanged)
- `shared_store.artifacts`: add `e4_siblings` with file_name e4_siblings-20261209T074737Z-163ad0f-pilot.zip, its Drive file ID, and
sha256 bc865a84dd9af34b684d9e4e42a9c35ce27cde4e949100a3c4aca11ac0d3a39f
- `pending`: no change (`grpo.updates_per_run` stays pending on E6)

## Confidence and caveats
- Confidence is high in the invariant checks and in the scaling decision. The same-outcome share (0.79) is far from its 0.5
threshold and was nearly the same in all three pilots, in both regimes.
- The group-size decision is clear: B has 7.98 informative groups per update at G = 4, against 4.0 at G = 8.
- This run used the candidate hint (environment.show_remaining is true in config.json) and the E3 adapter from run
20261209T060547Z-3440aa4. The notebook header and the reasons given for the predictions still describe the hint-free start, where
most groups were all-lost. The thresholds held, but those reasons do not apply here.
- The main risk for the main runs is that arms I and B push in nearly the same direction from this start. That makes E5's
probe_eig_change_I_minus_B > 0 a strict test. If E5 finds no difference between I and B, revisit how the bonus is defined for this
regime first, starting with the discount δ, which ties the bonus to game length.
- Memory: the logged peaks are running maxima since the session started. Reserved memory was already 14.3 of 15.6 GiB after update
1, so it was reached before training. During the updates, allocated memory rose from 8.6 to 11.4 GiB, jumping at update 35, the
batch with the longest game (78 completion tokens). The previous run peaked at 7.9 GiB allocated. A policy that plays much longer
games could still run out of memory on a T4; E1 has not checked memory at the new 1,360-token limit.
- Cost on a T4: 86.8 s per update (72 to 108 s), 20.3 s of it rollout. That matches E1's 88 s but is 45% above the notebook's
seconds_per_update of 60, so the notebook's run-time estimates are now too low. Loading and the 200 sibling games took about 35
minutes, and the whole run took about 2.6 hours.
- The run's notebook had local edits (sibling_games 200, updates 80, TIME_BUDGET_MIN 480). config.json records them;
environment.json shows git_dirty false, so it does not.
- The per-update win rate and moves come from 32 training games at temperature 1, not from held-out games. E6 measures the learning
curve.
- Follow-ups: set E4's seconds_per_update to about 90 and update its run-time table. Rewrite the header and the prediction reasons
for the hint regime before any re-run. In E5, track zero-information questions per game for every arm, because they are the
clearest measure of the waste both B and I target.

Results the generated tables don't show:
- The policy learned this time. Over the 80 updates, the training win rate rose from 95.9% to 97.8% and games got about one move
  shorter. The 80 updates in the previous run changed nothing.
- The rule chose "none" for the opposite reason. The prediction passed because 80% of groups are all-won now, not all-lost. The
  notebook's stated reason no longer holds.
- Arms I and B may be hard to tell apart. At this start, the information bonus mostly rewards shorter games, just like the move
  cost. This matters most for the main comparison, and E5 is the next test of it.
- Memory is tight. Peak reserved memory reached 14.4 of the T4's 15.6 GiB.

## Added in the records review (2026-12-15)

These notes were added after the run by the review of the exploratory-run records
(`docs/findings-2026-12-15-explore-records-review.md`). The text above is unchanged.

**Why this run.** This is a re-run required by the candidate-hint decision. With the hint, the
start wins most games instead of almost none. So the update audit and the rules for scaling and
group size had to be checked again in the new regime.

**Notes from the review.**
- **"The policy learned this time" was later read differently.** The paragraph "Results the
  generated tables don't show" says the 80 updates changed play. The flat-curve report
  (`docs/findings-2026-12-13-flat-curve.md`, section "E4: an early setback and a recovery, not an
  improvement") reads the same numbers as an early setback and a recovery, not an improvement.
  E5's and E6's runs at the same settings agree with that report. The record's own "Alternative
  explanation" already warned that the t-tests were not planned and treat updates as
  independent.
- **The executed notebook does not show exactly the code that ran.**
  - Its configuration cell shows the committed defaults (128 sibling games, 40 updates, 90
    minutes), and in the saved copy it has no execution count. The run used 200, 80 and 480, as
    `config.json` records. Read `config.json` for the run's settings.
  - Its cells ran out of order.
  - Two analysis sections (3b, "How the start plays", and 5b, "Did the updates change play")
    were added after the run and run on the saved run folder. They are not in the notebook at
    `163ad0f`; they were committed to E4 later, in `6bc671a` (2026-12-09). The paragraph
    "Results the generated tables don't show" comes from them.
- **Where the large raw files are.** `sample_turns.jsonl` (10.6 MB), `samples/siblings.jsonl` and
  `logprob_gaps.jsonl` are only in the run's zip on the shared Drive. E10's post-run check reads
  `sample_turns.jsonl` from `egrpo-shared/E4/20261209T074737Z-163ad0f-pilot.zip`.
