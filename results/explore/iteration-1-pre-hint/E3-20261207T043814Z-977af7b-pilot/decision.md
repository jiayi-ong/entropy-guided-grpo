# E3 decision record (20261207T043814Z-977af7b-pilot, mode pilot)

## Observed
Predictions:
                            name  observed op  threshold  passed
             sft_greedy_headroom  0.739583  <        0.1   False
state_tracking_share_of_failures  1.000000  >        0.5    True

Gates:
                        name  observed op  threshold  passed
    chosen_valid_action_rate  1.000000 >=       0.95    True
             chosen_headroom  0.739583 >=       0.20    True
reference_check_max_abs_diff  0.028140 <=       0.01   False
             masks_inspected  1.000000 ==       1.00    True

Proposed values: {"sft.start": "greedy", "model.name": "Qwen/Qwen2.5-1.5B-Instruct", "shared_store.artifacts": {"sft_adapter": {"drive_file_id": "<paste the Drive file ID>", "sha256": "be12a4eaa93ccf802d19e9d030359337a5b981042e4040ee59b555044baf5584"}, "probe_states": {"drive_file_id": "<paste the Drive file ID>", "sha256": "7e904cce6d24fab17498e6449a8d21d5b609d4dad5f3d81f0fa6527be4ee4871"}, "heldout_demos": {"drive_file_id": "<paste the Drive file ID>", "sha256": "59d778964ad1b944ca5fe54aceb31a708ee236b5cf085c98e56f2c2ad5ad7811"}}}

## Interpretation
Both SFT starts learned the action format and the length of their demonstrator's games. Neither learned its choices.

- Format: both write 100% valid actions and end every action with EOS. This part of SFT worked.
- Game length: SFT-greedy asks exactly 4 questions and then guesses, in all 64 games. The greedy controller does the same in 57 of
64. SFT-random keeps asking until move 19 or 20 in every game and repeats questions 208 times. The feedback line "Moves remaining:
N" makes the turn count visible, so a model can learn when to stop by counting moves, without tracking candidates.
- Choices: under greedy decoding, SFT-greedy plays the same sequence, Q0 Q1 Q5 Q6 then G12, in 63 of 64 games (G1 in the other). It
asks Q1 second whether Q0 was answered yes or no, so it ignores the answers and the table. G12 is the most common target row in
the training demonstrations (49 of 500 games; about 31 expected if rows were equally likely). So the model has learned the guess
that is most likely overall, not the one that fits the answers. It gives its chosen guess only about 10% probability. SFT-random
does the same: in 41 games only one candidate was left, and it still guessed one that was already ruled out.
- Outcome: SFT-greedy wins 6 of 64 games. These are the 5 games whose target sits in row 12, plus the one game where it guessed G1
and the target was in row 1. The wins come from where the target sits in the table, not from deduction. On mean M it is no better
than the untrained base model. The paired difference is -0.28 moves (95% bootstrap interval -1.87 to +1.22).
- Held-out NLL agrees. For SFT-greedy it stopped falling at about 0.78 nats per action token by step 30 and stayed there until step
87. A close copy of a deterministic controller would get close to 0.
- The probes show the same for questions. SFT-greedy's first question is close to the best (regret 0.07 bits at depth 0). Its later
questions get steadily worse: regret is 0.24, 0.38 and 0.52 bits at depths 1 to 3. Picking a good later question requires knowing
which candidates remain.

What this means for the headroom rule. Headroom passed (0.74 >= 0.20), but not for the reason the rule intended. The rule was
written to catch a start that is too good, one already close to greedy's moves. It did not foresee a start that almost always
loses. M counts a loss as 21 moves, so any start that loses 91% of its games has large headroom. SFT-greedy's wins already take 5
moves, the floor for 16 candidates. So all of its headroom is in the win rate, not in shorter games. M = 21 - 16 x (win rate), so a
10% lower M (19.50 to 17.55) needs the win rate to rise from about 9% to about 22%. In the main runs, a lower M will mean "RL
learned to use the answers", not "RL learned to ask more informative questions".

What this means for training (inference, not measured here):
- Task-reward arm: every lost game gets the same reward, so a group of 4 has a learning signal only when one of its games wins. If
the guess ignores the answers, sampled games should win about 1 time in 16. Then about 23% of groups have any signal (33% at the
greedy-decoding win rate of 9.4%). That is the sparse signal the findings report measured for the base model (3 of 10 groups). The
SFT start does not fix this for the task arm.
- Information-gain arm: the base model guesses on its first move in 53 of 64 games. SFT-greedy asks 4 questions per game (question
mass 0.81 on probe states). So the information reward has questions to score from the first update.
- The information reward scores questions, but this start's main weakness is its guess. Higher question EIG in E5 may therefore not
lower M. The direct measure of whether the policy uses the answers is guess_fit_share compared with guess_fit_chance. Now:
SFT-greedy 0.22 vs 0.20, SFT-random 0.14 vs 0.09.

Predictions:
- sft_greedy_headroom < 0.10 failed (0.74). Its premise was wrong. Imitation copied greedy's game length (5 moves) but not its
choices.
- state_tracking_share_of_failures > 0.5 passed (1.00), but the test was weak. With 100% valid actions and every game ending in a
guess, every loss is either a ruled-out guess or an early guess by definition. The more informative numbers: 105 of 116 SFT losses
(91%) were ruled-out guesses, and guess fit is at chance. The prediction also understated the problem. The model does not lose
track of the candidates; it never tracks them.

## Alternative explanation
1. The SFT recipe was too weak, rather than the model being unable. 87 optimizer steps (3 epochs over 450 games), LoRA rank 8 and a
constant learning rate of 1e-4 may be enough for the easy patterns (format and game length) but not for mapping answers to the
remaining candidates. Held-out NLL was flat from step 30 to step 87. That fits both "cannot learn it" and "stuck on the easy
solution", and this run cannot tell them apart. Note: if a stronger SFT did learn to track candidates, it would play close to
greedy and lose its headroom. That is the failure the rule was written to prevent.
2. A transcript problem that hides the answers from the model. If the answers were missing from the context, or written differently
in training and in evaluation, the model would also play a fixed sequence. Evidence against: the mask table shows the answer
("Environment: no. Moves remaining: 19.") in the context before the next action in a training demonstration. Demonstrations and
evaluation games are built by the same function (play_games in src/rl_pipeline/rollout.py), and the format carried over to
evaluation (100% valid, same game length). Not yet done: reading one SFT evaluation transcript.
3. Greedy decoding makes the collapse look worse than it is. The chosen guess has only about 10% probability, so the fixed G12 is
the top of a nearly flat distribution. Under temperature-1 sampling (as in GRPO), guesses will spread over many rows. They should
still win at about chance if the guess ignores the answers. The probe metrics use the full distribution, so they describe the start
better than greedy games do.
4. The win counts are within noise. SFT-greedy 6 wins and base 4 wins differ only by where the targets happen to sit in 64 games.
The success difference is +3.1 points (95% interval -5.1 to +12.1).
5. Reference check: the failure is most likely fp16 rounding, not a merge bug. The SFT adapter is merged into fp16 weights
(merge_and_unload in src/rl_pipeline/models.py). E1 measured that running the base model in fp16 instead of fp32 shifts
action-token log-probs by 0.0072 nats on average but by up to 0.053 nats over 8 sequences (0.055 over all 32). E3's gate puts the
same 0.01 limit on a maximum that E1's gate put on a mean. The observed maximum, 0.028, is smaller than the fp16 noise E1 accepted.
Not checked: the mean gap in E3, because only the maximum was saved.

## Decision, and the config keys to change
Follow the pre-registered rule: start from SFT-greedy.
- It passes both rule conditions (valid action rate 1.00 >= 0.95; headroom 0.74 >= 0.20), and the rule prefers it.
- It is the better of the two starts on every measure that separates them. Its M is 1.39 moves lower than SFT-random's (95%
interval 0.47 to 2.52). It chooses better questions on the probe states (EIG 0.55 vs 0.46 bits; regret 0.29 vs 0.42 bits). It
repeats no questions (SFT-random: 208). Its games last 5 moves, not 20.
- The 32-candidate change is not triggered, because both starts pass. It would also make the real weakness, using the answers,
harder.

Two gates failed. Resolve them before copying the keys:
- masks_inspected (0 in summary.json): inspected after the run. Mask 1 is only on each action and its `<|im_end|>`. The chat
header, the feedback turn and the newline after `<|im_end|>` all have mask 0 (see the observations in section 2). The automatic
check on 10 demonstrations also passed. The flag was not set before the gate cell ran, so summary.json still records this gate as
FAIL. The masks are correct.
- reference_check_max_abs_diff (0.028 > 0.01): accepted, recorded as a deviation from the pre-registered gate. (a) Every E3 game
and probe number was measured on the merged model, which is exactly the model RL starts from, so the choice does not depend on the
gap. (b) The KL reference is that same merged model with the RL adapter turned off, so the reference equals the start. (c) The gap
is smaller than the fp16 noise E1 measured (alternative 5). The gap only means the RL start is a slightly rounded copy of the
trained adapter.

Keys in configs/explore/shared.json:
- sft.start: null -> "greedy"
- shared_store.artifacts: empty -> the snippet in this run's artifacts.json, with each placeholder replaced by the Drive file ID of
the zip in egrpo-shared/artifacts/. The sha256 values from this run:
  sft_adapter   be12a4eaa93ccf802d19e9d030359337a5b981042e4040ee59b555044baf5584
  probe_states  7e904cce6d24fab17498e6449a8d21d5b609d4dad5f3d81f0fa6527be4ee4871
  heldout_demos 59d778964ad1b944ca5fe54aceb31a708ee236b5cf085c98e56f2c2ad5ad7811
- pending: remove "sft.start"; change "shared_store.artifacts" from "E3, E4" to "E4".
- model.name: unchanged (Qwen/Qwen2.5-1.5B-Instruct).

## Confidence and caveats
- High confidence that the start ignores the answers. Several independent measures show it: one fixed action sequence in 63 of 64
games, guess fit at chance, 91% of losses are ruled-out guesses, 41 SFT-random losses with only one candidate left, held-out NLL
flat from step 30, and probe regret that rises with depth.
- Small counts for wins: 6 of 64 (95% Wilson interval 4% to 19%). The 64 evaluation games share 34 target animals, so the bootstrap
resamples targets, not games.
- Every game number here uses greedy decoding. GRPO samples at temperature 1, so this run did not measure the start's sampled win
rate or the share of groups with a learning signal. Measure both in E4, for each reward arm, before spending GPU hours on E5. If
the task arm has almost no signal, decide what to do (for example, a larger group) before E5, not during the main runs.
- first_rows_gap is now misleading. SFT-greedy's value is -0.34, which reads as "no bias toward the top rows", but it always
guesses one fixed row (G12). In E5 and E6, also check how concentrated the guessed rows are.
- The headroom test cannot tell "room to win more" apart from "room to ask better questions". The rule is not changed after the
fact. This record only notes that the headroom here is headroom in the win rate.
- Run settings: this run used 3 SFT epochs (87 steps per SFT) and a 120-minute budget, not the notebook defaults (2 epochs, 75
minutes). Held-out NLL was flat after step 30, so more epochs of the same recipe would very likely not change the result.
- Follow-ups, in order: (1) read one SFT-greedy evaluation transcript next to its demonstration, to rule out alternative 2; (2) do
the mask inspection above; (3) in E4, measure the sampled win rate and the share of groups of 4 with unequal rewards, for each arm.

## Added in the records review (2026-12-15)

These notes were added after the run by the review of the exploratory-run records
(`docs/findings-2026-12-15-explore-records-review.md`). The text above is unchanged.

**Why this run.** This is E3's first pass, in iteration 1, run after E1 showed that the 1.5B
model fits a T4. E3 chooses the warm start that RL begins from (fine-tuning on greedy or on
random demonstrations). It checks that the start writes valid actions and still leaves room for
RL to improve (the headroom rule).

**Notes from the review.**
- **The commit was renamed.** `977af7b` is now `71bd8d6` (same code). See
  `results/explore/sha-rewrite-2026-12-07.txt`.
- **`summary.json` and the Observed table disagree on one gate.** `summary.json` records
  `masks_inspected` as 0 (FAIL). The table above shows 1 (PASS), because the decision cell was run
  again after the flag was set by hand. The Decision section explains this: the masks were
  inspected after the run and are correct. Read the gate as "inspected after the run".
- **Local edits** in the executed notebook: `TIME_BUDGET_MIN` 120, `sft_epochs` 3 and
  `MASKS_INSPECTED` 1. The record states all three.
- **What happened to this run's artifacts.** The hint-free SFT adapter, probe states and held-out
  demonstrations it registered were removed from the registry in iteration 2 (commit `1089a7c`),
  when the candidate hint was adopted. Their sha256 values are listed above.
