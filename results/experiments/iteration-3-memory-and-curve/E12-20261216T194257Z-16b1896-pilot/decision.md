# E12 decision record (20261216T194257Z-16b1896-pilot, mode pilot, setting c0.05_lr2e-5)

## Why this run
The third of E12's four runs: arm B at 5 times today's move cost (c = 0.05) and today's
learning rate (2e-5). It is a diagnostic. It tests the re-pricing lever on its own: E10's third
and fourth runs found that a larger c aims each update more at wasted questions, but makes it
less consistent, and whether such updates still add up was inconclusive at learning rate 0. The
control (`E12-20261216T065529Z-16b1896-pilot`) and c0.01_lr1e-4
(`E12-20261216T090854Z-16b1896-pilot`) did not learn. The notebook, its predictions and its
reading rule were committed in `16b1896` before the control ran. The control's record
(`898081f`) noted that at c = 0.05 the rule's "fewer wasted questions" tests the hypothesis
behind the probe.

## Observed
Setting: c0.05_lr2e-5, arm B with c = 0.05 and learning rate 2e-05; 60 updates.

Predictions:
         name  observed op  threshold  passed
       learns  1.000000 ==       0.00   False
kl_last_third  0.007074 <=       0.02    True

Gates:
                          name  observed op  threshold  passed
        start_dev_M_difference   0.00000 <=      0.250    True
    start_probe_eig_difference   0.00003 <=      0.005    True
               all_updates_ran   1.00000 ==      1.000    True
training_rewards_match_setting   1.00000 ==      1.000    True
 learning_rate_matches_setting   1.00000 ==      1.000    True

Play at each point (greedy and sampled play on the same 200 dev games):
 step  dev_M  dev_wins  dev_valid_rate  dev_wasted_two_left  sampled_M  sampled_wins  sampled_valid_rate  sampled_questions_two_left  sampled_wasted_two_left  probe_eig
    0   8.84       191             1.0                1.665      9.395           182              0.9890                       2.130                    1.525     0.5866
   20   8.52       194             1.0                1.810      9.375           193              0.9881                       2.645                    2.030     0.5897
   40   8.10       196             1.0                1.595      8.955           197              1.0000                       2.600                    1.915     0.5942
   60   8.10       197             1.0                1.730      9.145           196              0.9989                       2.795                    2.110     0.5944

Changes from update 0 (paired over dev games, 95% bootstrap intervals):
        dev_M_change  dev_M_low  dev_M_high  wasted_change  wasted_low  wasted_high
update                                                                             
20             -0.32     -0.700        0.08          0.505       0.005        1.005
40             -0.74     -1.175       -0.33          0.390       0.000        0.790
60             -0.74     -1.185       -0.30          0.585       0.140        1.040

Training, in windows of a third of the updates:
            kl  entropy  reward  grad_norm
window                                    
1-20    0.0025   0.5719  0.5176     0.0024
21-40   0.0041   0.5601  0.5480     0.0020
41-60   0.0071   0.5552  0.5242     0.0019

Reading (Eq. E12.3): learns = True; fewer wasted questions = False; drifting = False.

Decides: no key in configs/explore/shared.json (a diagnostic probe).

## Interpretation
- **By the reading rule, this setting learns. The prediction (learns = 0) fails.** Greedy dev
  M changed by −0.32 moves after 20 updates (95% interval −0.70 to +0.08), −0.74 after 40
  (−1.18 to −0.33) and −0.74 after 60 (−1.19 to −0.30). At update 60 the fall reaches the bar
  of 0.5, its interval is below 0, and the fall at update 40 is at least 0.25: all three
  conditions of Eq. E12.3 hold.
- **The card's reason was half right.** It said that at 2e-5 the policy barely moves, and that
  a larger reward changes the step's direction, not its size. The size did not grow: the KL was
  0.0025, 0.0041 and 0.0071 in the three windows of 20 updates, below the control's in the first
  two (0.0073, 0.0082, 0.0049), and the KL prediction (at most 0.02) passes. The change of
  direction was enough to move dev M. Unlike the control's, this run's KL rose steadily, which
  is what steps that keep pointing the same way would do (an interpretation). Greedy play
  changed in 140 of 200 dev games by update 60 (the control: 109).
- **Fewer wasted questions: no.** The pre-registered measure, new questions asked with 2
  candidates left that rule nothing out in sampled play, rose by 0.59 per game (+0.14 to +1.04).
- **Where the fall in dev M came from** (post-run checks in `post_run_check.py`, not
  pre-registered):
  - **Fewer losses, as in the control:** 9 to 3 (7 games lost then won, 1 won then lost;
    p = 0.07). That is −0.22 of the −0.74.
  - **Shorter won games, unlike the control:** −0.53 of the −0.74. On the 190 games won at
    both points, the change is −0.55 moves (−0.98 to −0.17); the control's was −0.02. Much of it
    comes from long games. At update 0, 15 greedy wins took 15 moves or more, looping through
    questions that rule nothing out with 2 or 3 candidates left. Several now ask a separating
    question sooner; one game went from 20 moves to 4 (Q20 with 3 left, instead of 16
    questions with 2 left and a coin-flip guess). Q20 as the third question rose from 103 games to 129. The other
    wins got a little shorter too: 7.39 to 7.06 moves (the control: 7.21).
  - **New questions that rule nothing out, anywhere in the game,** fell by 0.40 per game
    (−0.85 to +0.02) at update 60 and 0.43 (−0.84 to −0.05) at update 40. With 2 left they did
    not fall (+0.07, −0.22 to +0.37).
  - **A few games carry much of it.** Four games account for 53 of the 148 moves saved over
    200 games. Without them the change is −0.49 (−0.88 to −0.10).
  - **Against the control, on the same dev games:** −0.56 (−0.91 to −0.24) at update 60, and
    −0.47 (−0.82 to −0.10) at update 40. One training seed per setting, so these intervals
    cover only the choice of dev games.
- **Sampled play did not improve.** Sampled M changed by −0.25 (−0.96 to +0.41), the same as the
  control's at update 60 (difference +0.01, −0.60 to +0.58). Sampled losses fell (18 to 4), as
  in every run, but sampled wins got longer (+0.59 moves on games won at both points, +0.03 to
  +1.15). About three in four questions asked with 2 left rule nothing out, before and after
  (72% to 76% in sampled play; 74% to 74% in greedy play). The training games, the same games
  in the same order in every run, did not get shorter either: 8.89, 8.54 and 8.97 moves per
  game by thirds, against the control's 8.97, 8.70 and 8.68.
- **Reading** (an interpretation). At c = 0.05 the update changed the policy's most likely move
  in some states, such as asking Q20 sooner, and that cut the longest greedy loops. It did not
  narrow the spread of the policy's choices with 2 left: in sampled play, most questions there
  still rule nothing out, and with fewer early guesses, sampled games ask more of them. Greedy
  play is the pre-registered measure, and the main runs evaluate greedily (`eval.decoding`), so
  the result stands. But the gain is in the policy's top choice, not in the play that training
  sees.

## Alternative explanation
- **Chance.** This is one seed. The fall held at two points, with both intervals below 0, and
  it is larger than the chance dips seen before at 2e-5: E6's −0.50 at update 18, and the
  control's −0.28 at update 40. But a third of it rests on four games, and without them it
  sits just short of the bar. E8's seeds are the check.
- **A weaker KL anchor** (the card's caveat for c = 0.05: β stays at 0.04 while the reward's
  spread grows). The KL stayed below the control's for the first 40 updates, so the policy did
  not move further from the start than the control's did. The anchor may still matter over a
  full run.
- **Drift in the measurement itself is ruled out.** Greedy dev M at update 0 reproduced 8.84
  exactly, and probe EIG to within 0.00003, as in the other runs.
- **The slower updates are not the setting.** Updates took 97 s on average, against 81 to 83 s
  in the first two runs. The rollouts and the trainer's step were both slower by about the same
  factor, with the same number of tokens, and the measurements took 6.2 to 6.4 minutes instead
  of 5.5 to 5.8. That points to a slower machine (this run used a fresh runtime). It does not change
  what the policy learns.

## Next step, and the notebook that owns it
- **The card's table is already decided.** With three settings run, the row is "only
  settings at c = 0.05 learn, c0.05_lr2e-5 among them", whatever the fourth run shows: the
  control and c0.01_lr1e-4 did not learn. Its next step: re-pricing is the lever. A team
  decision on re-pricing, then E2 re-runs at the new c (its exploit checks), then E4, E5, E6
  and E8.
- **The fourth setting, c0.05_lr1e-4, still runs as pre-registered,** at the same commit
  (`16b1896`), in a fresh Colab runtime. It tests the card's remaining predictions (learns,
  fewer wasted questions, KL at least 0.02), gives a second look at c = 0.05, and shows whether
  1e-4 is as unstable at c = 0.05 as at c = 0.01. The re-runs' choice of learning rate needs
  that.
- **For the team decision** (carried forward, not a rule change): the gain is in greedy play
  only; wasted questions with 2 left did not fall in either mode; one seed. E8's seeds should
  confirm the fall before c = 0.05 is adopted. What c = 0.05 means for arm I (its bonus weight,
  and the separation of arms I and B) is outside E12.
- **Edits to the notebook:** only `GIT_REF`, set to `16b18968a4c9dae1ee57be4fa122357d160e58c1`,
  and `RUN_SETTING`, set to `c0.05_lr2e-5`. `environment.json` shows `git_dirty: false`. No
  prediction, gate or rule was changed after the data. This cell's open sections were filled
  in after the run (2026-12-16), and its printed output was replaced with the filled record.
  The Observed section is as the run printed it.
- **Decides:** no key in `configs/explore/shared.json` (a diagnostic run).

## Confidence and caveats
- **One seed, 200 dev games, 60 updates (40% of a main run).** The pre-registered result,
  learning by the rule, is clear for this run. The mechanism, shorter greedy wins from cutting
  long loops, comes from checks chosen after the data, and a third of the fall rests on four
  games.
- **Greedy and sampled play disagree here.** Greedy play is the pre-registered measure of M and
  improved. Sampled play, at one sample per game, is much noisier, and it did not improve; nor
  did the training games.
- **Time and memory.** The run took about 2 hours 5 minutes: updates took 97 s on average (80
  to 107 s), and each measurement 6.2 to 6.4 minutes. Peak GPU memory was 7.92 GiB allocated
  and 13.24 GiB reserved, at micro-batch 2, with no memory error over 60 updates.

## Note added after the record (2026-12-17)
E13's stage 1 (queue `17ab8db-818f76f0-pilot`, `E13-17ab8db-818f76f0-pilot/` in this
iteration's folder) repeated this run on E13's code, as its run B_game at seed 0, and ran this
setting at two more seeds. It changes how this record's evidence should be read. The text above
is unchanged.
- **The repeat reached the same dev M by a different path.** It trained on the same games, in
  the same order, and its first update played all 32 games token for token as this run did.
  From the second update on, the two runs parted; from the fifth, no training game was the same.
  Greedy dev M was 8.765, 8.24 and 8.09 after updates 20, 40 and 60, against 8.52, 8.10 and 8.10
  here. Their early question EIG differs at every point, by +0.015 to +0.021 bits, with
  intervals over dev games entirely above 0.
- **The setting at more seeds.** At seeds 1 and 2, greedy dev M changed by −0.31 and −0.615 at
  update 60: the first does not learn by Eq. E12.3, the second does. With this run and the
  repeat, 3 of 4 runs at this setting learn. Their mean change is −0.60 (95% t interval over
  runs −0.93 to −0.28; two of the runs share their start, so the interval is somewhat too
  narrow).
- **The intervals above cover the choice of dev games, not the run.** Across seeds, one run's
  greedy dev M at update 60 varies with an sd of about 0.36 moves (E13's partway check). The
  difference between two single runs then varies with an sd of about 0.51. So the comparison
  with the control (−0.56 at update 60) is about one such sd, and the control has one run. Of
  the alternative explanations above, "Chance. This is one seed." weighs the most.
- The numbers are in E13's record and its `post_run_check.py` (checks 2 and 3).

## Note added after E14 (2026-12-18)

E14 trained arm B at this run's setting (c = 0.05, learning rate 2e-5, β 0.04, temperature 1.0,
per-game credit, 60 updates) ten more times, in its test of H1 (record
`results/explore/iteration-3-memory-and-curve/E14-c43aa2b-f21c0a69-pilot/`). Its runs used E14's
own code and seeds (11 to 14 on T4s, 61 to 66 on an L4), so they are not repeats of this run.
- **On the dev games, 2 of the 10 runs learn by Eq. E12.3's bar of 0.5** (1 of the 4 on T4s).
  Greedy dev M changed by −0.20 on average at update 60 (95% t interval over runs −0.47 to
  +0.06). With this run and E13's three, 5 of 14 arm B runs at this setting pass the bar.
- **On the 500 test games, M fell by 0.50** (−0.69 to −0.31), and by the same on the T4s alone,
  from the start's 8.98.
- **The search** (17 runs of arm B over c from 0.02 to 0.20, the learning rate, β and the
  temperature) found no setting that its model judged better than this one: a 39% chance, where
  80% was needed (`docs/findings-2026-12-18-e14-search.md`).
- So this setting lowers M on held-out games on average, but one run's fall of 0.74 on the dev
  games is larger than most runs give. The text above is unchanged.
