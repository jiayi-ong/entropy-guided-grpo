# E12 decision record (20261216T215608Z-16b1896-pilot, mode pilot, setting c0.05_lr1e-4)

## Why this run
The fourth and last of E12's four runs: arm B at 5 times today's move cost (c = 0.05) and
5 times today's learning rate (1e-4), both levers together. It is a diagnostic. The card
expected this setting to learn: large enough steps, aimed more at wasted questions (E10: waste
tilt 0.29 at c = 0.05). The control (`E12-20261216T065529Z-16b1896-pilot`) and c0.01_lr1e-4
(`E12-20261216T090854Z-16b1896-pilot`) did not learn; c0.05_lr2e-5
(`E12-20261216T194257Z-16b1896-pilot`) did. Its record (`8bb1a5e`) noted that the card's table
was already decided, and that this run still tests the remaining predictions, gives a second
look at c = 0.05, and shows whether 1e-4 is as unstable at c = 0.05 as at c = 0.01. The
notebook, its predictions and its reading rule were committed in `16b1896` before the control
ran.

## Observed
Setting: c0.05_lr1e-4, arm B with c = 0.05 and learning rate 0.0001; 60 updates.

Predictions:
         name  observed op  threshold  passed
       learns  0.000000 ==       1.00   False
 fewer_wasted  0.000000 ==       1.00   False
kl_last_third  0.020548 >=       0.02    True

Gates:
                          name  observed op  threshold  passed
        start_dev_M_difference   0.00000 <=      0.250    True
    start_probe_eig_difference   0.00003 <=      0.005    True
               all_updates_ran   1.00000 ==      1.000    True
training_rewards_match_setting   1.00000 ==      1.000    True
 learning_rate_matches_setting   1.00000 ==      1.000    True

Play at each point (greedy and sampled play on the same 200 dev games):
 step  dev_M  dev_wins  dev_valid_rate  dev_wasted_two_left  sampled_M  sampled_wins  sampled_valid_rate  sampled_questions_two_left  sampled_wasted_two_left  probe_eig
    0  8.840       191             1.0                1.665      9.395           182              0.9890                       2.130                    1.525     0.5866
   20  9.930       182             1.0                1.940      8.670           198              0.9994                       2.285                    1.665     0.5864
   40  8.795       197             1.0                1.975      8.320           197              0.9994                       2.330                    1.670     0.5901
   60  8.350       199             1.0                1.910      8.385           198              0.9851                       2.200                    1.510     0.5981

Changes from update 0 (paired over dev games, 95% bootstrap intervals):
        dev_M_change  dev_M_low  dev_M_high  wasted_change  wasted_low  wasted_high
update                                                                             
20             1.090      0.410       1.745          0.140      -0.315        0.605
40            -0.045     -0.505       0.420          0.145      -0.310        0.570
60            -0.490     -0.940      -0.050         -0.015      -0.505        0.425

Training, in windows of a third of the updates:
            kl  entropy  reward  grad_norm
window                                    
1-20    0.0147   0.5755  0.5484     0.0015
21-40   0.0235   0.5657  0.5603     0.0016
41-60   0.0205   0.5618  0.5152     0.0019

Reading (Eq. E12.3): learns = False; fewer wasted questions = False; drifting = False.

Decides: no key in configs/explore/shared.json (a diagnostic probe).

## Interpretation
- **By the reading rule, this setting does not learn. The prediction (learns = 1) fails.**
  Greedy play (the model's most likely move at each step) gave dev M changes of +1.09 moves
  after 20 updates (95% interval +0.41 to +1.75), −0.05 after 40 (−0.51 to +0.42) and −0.49
  after 60 (−0.94 to −0.05). At update 60 the interval is below 0, but the fall is 0.01 short
  of the bar of 0.5, and at update 40 it is far from 0.25. Two of the three conditions of
  Eq. E12.3 fail.
- **Fewer wasted questions: no. That prediction fails too.** In sampled play, new questions
  asked with 2 candidates left that rule nothing out changed by −0.015 per game (−0.51 to
  +0.43).
- **The KL prediction passes, narrowly:** 0.0205 over the last 20 updates (at least 0.02 was
  predicted). By window: 0.015, 0.023 and 0.021, against 0.0025, 0.0041 and 0.0071 for
  c0.05_lr2e-5, and 0.022, 0.010 and 0.012 for c0.01_lr1e-4. The largest single update was
  0.040, at update 32.
- **Greedy play swung on the way, as at c = 0.01 and 1e-4** (post-run checks in
  `post_run_check.py`, not pre-registered). At update 20, 36 greedy games looped with 2 or 3
  candidates left until the last move and then guessed, against 12 at update 0. Half of those
  guesses lost: 18 losses, with 13 games won then lost and 4 lost then won (p = 0.049). By
  update 40 such games were down to 10, and by update 60 to 3. c0.01_lr1e-4 swung the same way
  at updates 20 and 40, there by looping, often without guessing at all. No point at 2e-5 was
  worse than the start.
- **Where the fall at update 60 came from** (post-run checks):
  - **Fewer losses, as in every setting:** 9 to 1 (9 games lost then won, 1 won then lost;
    p = 0.02). That is −0.23 of the −0.49. Every early guess is gone: at update 0, 12 games
    guessed with 2 or more left before the last move, and none did at update 60. So are most
    coin-flip guesses at the end of a loop (12 to 3).
  - **Won games, a little shorter on average, within noise:** −0.28 moves on the 190 games won
    at both points (−0.73 to +0.13). Short wins got shorter (wins under 15 moves: 7.39 to 7.02
    moves on average), but more games looped: 26 wins took 15 moves or more, against 15 at
    update 0 (c0.05_lr2e-5: 16). Most loops now end with a separating question instead of a
    coin flip, which wins the game but keeps its length. Wasted questions with 2 left did not
    fall in greedy play either (+0.25, −0.11 to +0.60).
  - **Against the other settings, on the same dev games, at update 60:** −0.31 against the
    control (−0.72 to +0.10), −0.55 against c0.01_lr1e-4 (−1.03 to −0.12), and +0.25 against
    c0.05_lr2e-5 (−0.13 to +0.60). At update 40 it was +0.70 against c0.05_lr2e-5 (+0.28 to
    +1.11). One training seed per setting, so these intervals cover only the choice of dev
    games.
- **Sampled play improved, unlike in the other three settings.** Sampled M changed by −1.01
  (−1.77 to −0.28); the other settings' changes were −0.26, +0.09 and −0.25, each with an
  interval that contains 0. At update 60 it is below every other setting's: −0.76 against the
  control (−1.35 to −0.18), −1.10 against c0.01_lr1e-4 (−1.69 to −0.54), −0.76 against
  c0.05_lr2e-5 (−1.37 to −0.20). Most of it is fewer losses (18 to 2: −0.77 of the −1.01).
  Sampled wins did not get longer (−0.27 on games won at both points, −0.86 to +0.32), and
  sampled wins of 15 moves or more stayed at 12. At c = 0.01 and 1e-4, sampled losses fell as
  much, but sampled wins got longer by 0.81 moves. The training games did not get shorter: 8.78,
  8.49 and 9.02 moves per game by thirds.
- **Reading** (an interpretation). At 1e-4 the policy learns the lesson every setting learns,
  "do not guess before the candidates are resolved". Arm B pays at least 0.5 for it (the
  card's exploit check), against 0.05 for each wasted question. The larger steps learn it
  faster, with a swing through the endgame loop on the way. What c = 0.05 adds at this learning
  rate shows in sampled play, where wins did not get longer as they did at c = 0.01. In greedy
  play it did not cut the loops, as it did at 2e-5. Neither setting at c = 0.05 cut wasted
  questions with 2 left, the mechanism the probe was built on.

## Alternative explanation
- **Chance.** This is one seed. At 1e-4 one point can sit more than a move from the next
  (here +1.09 at update 20, −0.05 at update 40), so the miss at update 60, by 0.01, says little
  either way. Had the fall at update 60 been 0.01 larger, the rule's second condition alone
  would have kept this run from counting, as it was written to. The sampled-play gain is also
  one seed, with one sampled game per dev game.
- **A weaker KL anchor** (the card's caveat for c = 0.05: β stays at 0.04 while the reward's
  spread grows). The KL here was about twice c0.01_lr1e-4's over the last 40 updates, which
  fits a weaker anchor. But at 2e-5, c = 0.05 had less KL than the control over the first 40
  updates, and one seed per setting cannot separate the anchor from chance.
- **Drift in the measurement itself is ruled out.** Greedy dev M at update 0 reproduced 8.84
  exactly, and probe EIG to within 0.00003, as in the other runs.
- **The `git_dirty: true` flag is most likely not a code change,** for the reason in
  c0.01_lr1e-4's record: each data rebuild rewrites one line of the tracked
  `profile_audit.json` (its data hash), so a clone that has rebuilt once reads dirty. This run
  started 9 minutes after c0.05_lr2e-5's last measurement. Its updates took the same time on
  average as that run's (96.7 s, against 81 to 83 s in the first two runs), which fits the same
  runtime. Its peak allocated GPU memory was the same as every other run's (7.92 GiB), so
  nothing from the earlier run stayed in memory. The game manifests' hash matched
  (`332ad25d…`), the notebook differs from `16b1896` only in `GIT_REF` and `RUN_SETTING`, and
  the start reproduced the other runs' dev M and probe EIG.

## Next step, and the notebook that owns it
- **All four settings have run. The card's table gives the row "only settings at c = 0.05
  learn, c0.05_lr2e-5 among them":** c0.05_lr2e-5 learns; the control, c0.01_lr1e-4 and this
  setting do not. Its next step: re-pricing is the lever. A team decision on re-pricing, then E2
  re-runs at the new c (its exploit checks), then E4, E5, E6 and E8.
- **For the team decision** (carried forward, not a rule change):
  - at update 60, c = 0.05 is below c = 0.01 at both learning rates in greedy dev M, by about
    the same amount: −0.56 at 2e-5 (−0.91 to −0.24) and −0.55 at 1e-4 (−1.03 to −0.12). One
    seed per setting;
  - 1e-4 swung into the endgame loop at one point in both of its runs, with more KL (0.010 to
    0.023 per window, against 0.0025 to 0.0082 at 2e-5); 2e-5 did not. E12 gives no support
    for 1e-4 in the re-runs (E4 owns the learning rate);
  - no setting cut wasted questions with 2 left in sampled play, so re-pricing did not work
    through the mechanism the probe was built on. Its gains came from fewer losses (every
    setting does that), plus shorter long games in greedy play (c0.05_lr2e-5) or wins that did
    not get longer in sampled play (this run);
  - E8's seeds should confirm the fall before c = 0.05 is adopted. What c = 0.05 means for arm
    I (its bonus weight, and the separation of arms I and B) is outside E12.
- **Edits to the notebook:** only `GIT_REF`, set to `16b18968a4c9dae1ee57be4fa122357d160e58c1`,
  and `RUN_SETTING`, set to `c0.05_lr1e-4`. `environment.json` shows `git_dirty: true`, for the
  reason under Alternative explanation. No prediction, gate or rule was changed after the data.
  This cell's open sections were filled in after the run (2026-12-16), and its printed output
  was replaced with the filled record. The Observed section is as the run printed it.
- **Decides:** no key in `configs/explore/shared.json` (a diagnostic run).

## Confidence and caveats
- **One seed, 200 dev games, 60 updates (40% of a main run).** The pre-registered result, no
  learning by the rule, is clear: the change at update 40 is far from the bar. The mechanism
  (fewer losses, loops that end with a separating question) comes from checks chosen after the
  data.
- **Greedy and sampled play disagree again, the other way round from c0.05_lr2e-5.** Here
  sampled play improved and greedy play did not reach the bar; there greedy play improved and
  sampled play did not. Greedy play is the pre-registered measure, and the main runs evaluate
  greedily (`eval.decoding`). Sampled play, at one sampled game per dev game, is noisier.
- **Time and memory.** The run took about 2 hours 3 minutes: updates took 97 s on average (80
  to 107 s), and each measurement 6.1 to 6.7 minutes. Peak GPU memory was 7.92 GiB allocated
  and 12.43 GiB reserved, at micro-batch 2, with no memory error over 60 updates at 1e-4.
