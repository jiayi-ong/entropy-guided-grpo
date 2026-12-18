# E3 decision record (20261209T060547Z-3440aa4-pilot, mode pilot)

## Observed
Predictions:
                            name  observed op  threshold  passed
             sft_greedy_headroom  0.421665  <        0.1   False
state_tracking_share_of_failures  1.000000  >        0.5    True

Gates:
                        name  observed op  threshold  passed
    chosen_valid_action_rate  1.000000 >=       0.95    True
             chosen_headroom  0.421665 >=       0.20    True
reference_check_max_abs_diff  0.020042 <=       0.01   False
             masks_inspected  1.000000 ==       1.00    True

Proposed values: {"sft.start": "greedy", "model.name": "Qwen/Qwen2.5-1.5B-Instruct", "shared_store.artifacts": {"sft_adapter": {"file_name": "sft_adapter-20261209T060547Z-3440aa4-pilot.zip", "drive_file_id": "<paste the Drive file ID>", "sha256": "3a3125b3b2eb29b0f3af987a48d51979b88f0fde8aa95ce5516c88efc20fa438"}, "probe_states": {"file_name": "probe_states-20261209T060547Z-3440aa4-pilot.zip", "drive_file_id": "<paste the Drive file ID>", "sha256": "1459d9b446cda68bd6a6b13b102f0bbde0eff6358f08d471aaaf72b792247c0a"}, "heldout_demos": {"file_name": "heldout_demos-20261209T060547Z-3440aa4-pilot.zip", "drive_file_id": "<paste the Drive file ID>", "sha256": "55e9cea370c14c08cfb19de211ce2c9c4cd9f6db090586764f301b84edbfbf42"}}}

## Interpretation
This run used the candidate hint (environment.show_remaining = true): every feedback turn ends with "Still possible: G..". It
evaluated 128 dev games (39 target animals) with greedy decoding.

- The hint fixed the guess. SFT-greedy wins 124 of 128 games (96.9%; 95% Wilson interval 92% to 99%), against 6 of 64 (9.4%) in the
hint-free run E3-20261207T043814Z-977af7b-pilot. In the 115 games where one candidate was left, it guessed that candidate and won
every time, with about 98% probability on its guess. It never asks another question once one candidate is left. None of its guesses
was a candidate already ruled out (hint-free run: 50 of 58 losses).
- It no longer plays a fixed sequence: 124 different action sequences in 128 games, with games of 4 to 20 moves. Its opening is
still a habit: it always starts with Q0 and always asks Q1 after a "no".
- Question choice is now the weakness. Its mean question EIG is 0.62 bits, against 0.99 for the greedy controller (0.92, 0.71, 0.56
and 0.64 bits on moves 1 to 4). It repeats questions 44 times in 13 games, and 5 games run to the 20-move limit. Its won games
take 8.3 moves, against 5.05 for greedy.
- The probes agree. Question regret at depths 0 to 3 is 0.07, 0.25, 0.38 and 0.53 bits, almost the same as without the hint (0.07,
0.24, 0.38, 0.52). The hint changed how it guesses, not how it chooses questions.
- Its 4 losses were early guesses made while the list still showed 2 or 3 candidates (at moves 6, 11, 12 and 13).
- SFT-random wins 120 of 128, but its mean M is 13.22. It asks in a fixed rising order (Q1 Q10 Q12 Q13 Q14 ...), repeats questions
105 times, and all 8 of its losses came at the move limit. The base model still guesses G1 on move 1 in 100 of 128 games and wins
10 (7.8%). The hint cannot help a model that guesses at once.

What this means for the headroom rule. Headroom is 0.42 (95% bootstrap interval over targets 0.33 to 0.49). This time it is the
kind the rule was written for. Of SFT-greedy's mean M of 8.73, only 0.66 comes from its 4 losses; 8.07 comes from the moves of
games it won. Its M is 3.68 moves above the greedy controller's (95% interval 2.50 to 4.96). A 10% lower M (8.73 to 7.85) could
come from better questions alone.

What this means for the main runs (inference, not measured here):
- The start is now in the "most games won" regime. Sampling at temperature 1 will lower the win rate. With one candidate left, the
guess should stay accurate, because it carries about 98% probability; questions will vary more. E4 must measure the sampled win
rate.
- In this regime many groups of 4 will be all wins. Arm T (success only) then gets little signal. Arms B and I get their signal
from differences in moves and in the information each question gains. This is the regime H1 is about.
- The E4 values now in shared.json (scale_rewards "none", loss_type "dr_grpo") were chosen for the all-lost hint-free start. Re-run
E4, as planned, before E5.
- Games are longer than in the hint-free run (8.4 moves against about 5), and every feedback turn carries the list. So a GRPO
update will cost more than the ~57 s that E4 measured, closer to E1's 88 s. E1 has not measured memory at the new 2,440-token
context limit, and 5 of 128 games here ran to 20 moves.
- The claim narrows to "the model learns to choose questions when it is told which candidates remain". Evaluation must keep the
hint on.

Predictions:
- sft_greedy_headroom < 0.10 failed (0.42). Copying the guess from the list was easy, but greedy's question choice was not learned:
EIG 0.62 against 0.99, plus repeated questions.
- state_tracking_share_of_failures > 0.5 passed (1.00), but it means little here. There are only 4 losses, all early guesses made
while the list showed several candidates. With the hint, an early guess is an error of timing, not of tracking. Ruled-out guesses,
the clear tracking failure, fell to 0. The prediction passes only because the metric counts early guesses as tracking failures.

## Alternative explanation
1. The hint does the deduction and the model only copies. That is the intended effect, not a confounder. But wins no longer show
whether the model can use the answers on its own. The hint-free result ("the 1.5B model ignores the answers") stays a separate
finding, and every evaluation must use the hint.
2. The question gap may come from a weak SFT recipe rather than a limit of the model. Held-out NLL for SFT-greedy stopped improving
at about 0.57 nats per action token after step 30 (87 steps, LoRA rank 8, learning rate 1e-4), far from the near 0 of a faithful
copy of a deterministic controller. This run cannot tell the two causes apart. It does not change the decision: the gap is the
headroom RL needs.
3. Greedy decoding differs from GRPO sampling. Sampled questions will vary more and may repeat more often, so the sampled win rate
and M will differ from these numbers. E4 measures them.
4. With two candidates left, SFT-greedy always guesses the second one listed, and it won 9 of 12 such games. The target happened to
be second in 9 of 12 (p about 0.07 against a fair coin). In SFT-random's games with two candidates left, the target was second in
only 4 of 9. This looks like chance, not a leak; only 12 games are involved.
5. Reference check: the failure is most likely fp16 rounding, not a merge bug. The SFT adapter is merged into fp16 weights
(merge_and_unload in src/rl_pipeline/models.py). E1 measured that running the base model in fp16 instead of fp32 shifts
action-token log-probs by 0.0072 nats on average and by up to 0.053 nats over 8 sequences. E3's gate puts the 0.01 limit on a
maximum, while E1's gate put it on a mean. The observed maximum, 0.020, is below the fp16 noise E1 accepted. Two things were not
checked: E1's sequences had no hint, and E3 saves only the maximum, not the mean.

## Decision, and the config keys to change
Follow the pre-registered rule: start from SFT-greedy.
- It passes both conditions (valid action rate 1.00 >= 0.95; headroom 0.42 >= 0.20), and the rule prefers it.
- It beats SFT-random on M by 4.49 moves (95% interval 2.83 to 6.11), and on question choice in the probes (EIG 0.59 against 0.47
bits; regret 0.30 against 0.42 bits). Their win rates do not differ detectably (+3.1 points, 95% interval -3.0 to +9.5).
- The 32-candidate change is not triggered.

Two gates failed. Resolve them before copying the keys:
  - masks_inspected (0 in summary.json): inspected after the run. Mask 1 is only on each action and its <|im_end|>. The feedback
  turn, including the new "Still possible" line, has mask 0. The automatic check passed on 10 demonstrations; it would also catch any
  hint token with mask 1. The flag was not set before the gates cell ran, so summary.json records this gate as FAIL. The masks are
  correct.
- reference_check_max_abs_diff (0.020 > 0.01): accepted, recorded as a deviation from the pre-registered gate. (a) Every game and
probe number in E3 was measured on the merged model, which is exactly what RL starts from. (b) The KL reference is that same merged
model with the RL adapter turned off. (c) The gap is below the fp16 noise E1 measured (alternative 5).

Keys in configs/explore/shared.json:
- shared_store.artifacts: empty -> the three entries in this run's artifacts.json (file_name, drive_file_id, sha256), each with the
Drive file ID of its zip in egrpo-shared/artifacts/:
  sft_adapter    sft_adapter-20261209T060547Z-3440aa4-pilot.zip    3a3125b3b2eb29b0f3af987a48d51979b88f0fde8aa95ce5516c88efc20fa438
  probe_states   probe_states-20261209T060547Z-3440aa4-pilot.zip   1459d9b446cda68bd6a6b13b102f0bbde0eff6358f08d471aaaf72b792247c0a
  heldout_demos  heldout_demos-20261209T060547Z-3440aa4-pilot.zip  55e9cea370c14c08cfb19de211ce2c9c4cd9f6db090586764f301b84edbfbf42
- pending: remove "shared_store.artifacts".
- sft.start: unchanged ("greedy"). This run confirms it under the hint.
- model.name: unchanged (Qwen/Qwen2.5-1.5B-Instruct).

## Confidence and caveats
- High confidence that the hint fixed the guess: 0 ruled-out guesses, every game won when one candidate was left, guess fit 1.00
against 0.07 by chance. High confidence that question choice is the remaining gap: EIG per question, repeated questions, probe
regret, and game length all show it.
- Evaluation used 128 games, not 200. e3.eval_games was 200 (from eval.dev_games), but the notebook takes the evaluation games from
the first probe_games dev games, and probe_games is 128. Numbers that are not significant here, such as the win rate difference
between the two SFT starts, would need more games.
- All game numbers use greedy decoding. GRPO samples at temperature 1, so this run did not measure the sampled win rate, how often
groups have unequal returns, or the update cost. E4 must measure them before E5.
- Held-out NLL was flat after step 30 for both starts (greedy about 0.57, random about 0.70 nats per action token). More epochs of
the same recipe would very likely not change the start.
- Follow-ups, in order: (1) re-run E4 with the hint, watching memory at the new token limits; (2) in E4, measure the sampled win
rate and the share of informative groups for each arm.

## Added in the records review (2026-12-15)

These notes were added after the run by the review of the exploratory-run records
(`docs/findings-2026-12-15-explore-records-review.md`). The text above is unchanged.

**Why this run.** This is a re-run required by the candidate-hint decision
(`docs/decision-2026-12-08-candidate-hint.md`). The hint changes what the model sees after every
move, so the warm start had to be trained again with it and re-checked for headroom. Commit
`1089a7c` emptied the artifact registry, so nothing could use the hint-free start.

**Notes from the review.**
- **`summary.json` and the Observed table disagree on one gate,** as in iteration 1:
  `summary.json` records `masks_inspected` as 0 (FAIL), and the table shows 1 (PASS) because the
  decision cell was run again after the flag was set. The Decision section explains it.
- **Local edits** in the executed notebook: `TIME_BUDGET_MIN` 120, `sft_epochs` 3 and
  `MASKS_INSPECTED` 1, as in iteration 1.
