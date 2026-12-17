# E12 decision record (20261216T065529Z-16b1896-pilot, mode pilot, setting c0.01_lr2e-5)

## Why this run
The first of E12's four runs: the control, arm B at today's setting (move cost c = 0.01,
learning rate 2e-5). It is a diagnostic. E12 asks whether arm B's play improves in 60 real
updates at a larger learning rate or a re-priced move cost. E10's fourth run left that open at
learning rate 0, and the team decided on 2026-12-16 to test it in real training. The control
shows what 60 updates do when nothing is changed; the other three settings are read against it.
It is also the first run to train arm B for more than 13 updates from the hint start (E5,
iteration 2, trained it for 13). The notebook, its predictions and its reading rule were
committed in `16b1896` before the run.

## Observed
Setting: c0.01_lr2e-5, arm B with c = 0.01 and learning rate 2e-05; 60 updates.

Predictions:
         name  observed op  threshold  passed
       learns  0.000000 ==       0.00    True
kl_last_third  0.004898 <=       0.02    True

Gates:
                          name  observed op  threshold  passed
        start_dev_M_difference   0.00000 <=      0.250    True
    start_probe_eig_difference   0.00003 <=      0.005    True
               all_updates_ran   1.00000 ==      1.000    True
training_rewards_match_setting   1.00000 ==      1.000    True
 learning_rate_matches_setting   1.00000 ==      1.000    True

Play at each point (greedy and sampled play on the same 200 dev games):
 step  dev_M  dev_wins  dev_valid_rate  dev_wasted_two_left  sampled_M  sampled_wins  sampled_valid_rate  sampled_questions_two_left  sampled_wasted_two_left  probe_eig
    0  8.840       191             1.0                1.665      9.395           182              0.9890                        2.13                    1.525     0.5866
   20  8.740       194             1.0                1.885      8.845           198              0.9960                        2.38                    1.700     0.5861
   40  8.565       198             1.0                1.845      9.420           188              0.9983                        2.29                    1.645     0.5872
   60  8.660       197             1.0                1.805      9.140           189              0.9989                        2.43                    1.810     0.5882

Changes from update 0 (paired over dev games, 95% bootstrap intervals):
        dev_M_change  dev_M_low  dev_M_high  wasted_change  wasted_low  wasted_high
update                                                                             
20            -0.100     -0.505       0.295          0.175       -0.22        0.565
40            -0.275     -0.725       0.175          0.120       -0.27        0.495
60            -0.180     -0.545       0.175          0.285       -0.16        0.715

Training, in windows of a third of the updates:
            kl  entropy  reward  grad_norm
window                                    
1-20    0.0073   0.5755  0.8582     0.0023
21-40   0.0082   0.5663  0.8902     0.0012
41-60   0.0049   0.5633  0.8786     0.0015

Reading (Eq. E12.3): learns = False; fewer wasted questions = False; drifting = False.

Decides: no key in configs/explore/shared.json (a diagnostic probe).

## Interpretation
- **By the reading rule, the control does not learn, as predicted.** Greedy dev M fell by
  0.18 moves after 60 updates (95% interval −0.55 to +0.18), and by 0.28 after 40 (−0.73 to
  +0.18). Both intervals include 0, and neither change reaches the bar of 0.5 moves. Both
  predictions pass: learns = 0, and the KL over the last 20 updates was 0.0049, below 0.02.
- **The policy did move.** The KL to the start (how far the policy has moved, per token, as
  the trainer logs it) was 0.005 to 0.008 on average in each window of 20 updates. It was
  spiky: 0.030 at update 16 and 0.041 at update 40. Greedy play changed in more than half the
  dev games: 91 of 200 were played move for move as at update 0 (78 at update 40). E6,
  iteration 2, saw 74 to 84 at the same learning rate. Probe EIG (the expected information of
  the model's question choices on E3's fixed probe states) stayed at 0.587 to 0.588.
- **What it moved toward: fewer early guesses, not fewer wasted questions.** These are
  post-run checks (`post_run_check.py`), not pre-registered:
  - All 9 greedy losses at update 0 were early guesses. The model guessed with 2 candidates
    left (8 games) or 3 (1 game), and guessed wrong.
  - Greedy guesses made with 2 or more candidates left fell from 24 at update 0 to 15, 10 and
    10 at updates 20, 40 and 60. Losses fell from 9 to 6, 2 and 3.
  - At update 60, 7 games went from lost to won, and 1 from won to lost. An exact sign test
    (how likely so lopsided a split would be if flips went either way equally often) gives
    p = 0.07. At update 40 the split was 8 against 1 (p = 0.04). These are three looks, not
    corrected. In 6 of the 7 games that turned into wins, the model now asked until 1
    candidate was left.
  - Almost all of the change in dev M comes from these games: −0.16 of the −0.18. On the 190
    games won at both points, the change is −0.02 moves (−0.38 to +0.31). So the length of
    won games did not change.
  - Wasted questions did not fall. A wasted question here is a new question asked with 2
    candidates left that both candidates answer the same way. Per game they changed by +0.14
    (−0.12 to +0.38) in greedy play and +0.29 (−0.16 to +0.72) in sampled play. The games that
    turned into wins asked more questions with 2 left, often wasted ones, before the one that
    separated the last two.
- **This fits the exchange-rate diagnosis of E10's third and fourth runs** (an
  interpretation). Under arm B at c = 0.01, asking until the last two candidates are separated
  is worth about 0.55 more in expected reward than a coin-flip guess (the card's exploit
  check: ½ + c(9 − m/2) after m moves). A wasted question costs 0.01. So the reward pays more
  than 50 times as much for resolving before guessing as it charges for a wasted question. The
  update followed that price: it removed coin-flip guesses and left wasted questions alone. E10
  found the same aim at learning rate 0: at c = 0.01, only a small part of the update points at
  wasted questions (a waste tilt of 0.14).
- **Why this route cannot reach the bar.** Losses are rare in greedy dev play (9 of 200).
  Turning every one into a win of average length would lower dev M by about
  9 × (21 − 8.3) / 200 = 0.57 moves. The games that turned into wins took 9 to 20 moves, longer
  than average, so the real limit is lower. The larger room to improve is wasted questions:
  about 3.2 new questions per game rule nothing out, anywhere in the game. At c = 0.01 the
  reward barely prices them.

## Alternative explanation
- **Chance.** This is one seed, and the fall in losses rests on about 8 flipped games. E6,
  iteration 2 (arm I, same learning rate), saw wins rise from 191 to 195 at update 18, then
  fall back to 191 by update 71. Here the wins stayed up at updates 40 and 60 (198 and 197),
  and the early guesses fell at every point. That makes chance less likely, but the evidence
  is still weak.
- **Noise in sampled play.** One sample per game at temperature 1 swings widely. Sampled
  losses were 18, 2, 12 and 11 at the four points. Only 3 to 16 games were played as at
  update 0, although every point used the same seed. Sampled play's early guesses fell too
  (30 to 14), which agrees with greedy play, but it cannot confirm it.
- **Drift in the measurement itself is ruled out.** Greedy dev M at update 0 reproduced E6's
  8.84 exactly, and probe EIG to within 0.00003. So the greedy changes come from training.

## Next step, and the notebook that owns it
- **Next:** the second setting, c0.01_lr1e-4, at the same commit (`16b1896`), in a fresh
  Colab session. Then c0.05_lr2e-5, and c0.05_lr1e-4 last. After all four, the card's table
  names the next step and its owner.
- **What to look for** (an expectation, not a change to the pre-registered rule): at 1e-4 with
  c = 0.01, the same route, faster: fewer early guesses, and perhaps more wasted questions. At
  c = 0.05 a wasted question costs 5 times more. There, the rule's "fewer wasted questions"
  tests the hypothesis behind the probe.
- **Edits to the notebook:** only `GIT_REF`, set to `16b18968a4c9dae1ee57be4fa122357d160e58c1`.
  `environment.json` shows `git_dirty: false`. No prediction, gate or rule was changed after
  the data. This cell's open sections were filled in after the run (2026-12-16), and its
  printed output was replaced with the filled record. The Observed section is as the run
  printed it.
- **Decides:** no key in `configs/explore/shared.json` (a diagnostic run).

## Confidence and caveats
- **One seed, 200 dev games, 60 updates (40% of a main run).** The pre-registered result,
  no learning by the rule, is clear for this run. The mechanism, fewer early guesses, is
  suggestive only: it rests on about 8 flipped games, and the check was chosen after the data.
- **Greedy and sampled play differ.** Greedy play is the pre-registered measure of M. Sampled
  play is what training sees, and at one sample per game it is much noisier.
- **Time and memory.** The run took about 1 hour 50 minutes: updates took 83 s on average (64
  to 92 s), and each measurement 5.5 minutes. That is shorter than the card's estimate of 2
  hours 10 minutes. Peak GPU memory was 7.92 GiB allocated and 13.25 GiB reserved, at
  micro-batch 2, with no memory error over 60 updates.
