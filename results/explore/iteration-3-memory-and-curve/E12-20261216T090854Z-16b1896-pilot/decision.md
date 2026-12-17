# E12 decision record (20261216T090854Z-16b1896-pilot, mode pilot, setting c0.01_lr1e-4)

## Why this run
The second of E12's four runs: arm B at today's move cost (c = 0.01) and 5 times today's
learning rate (1e-4). It is a diagnostic. It tests the learning-rate lever on its own: the
control (`E12-20261216T065529Z-16b1896-pilot`) trained the same arm at 2e-5 and did not learn by
the rule. No run had trained from the hint start at 1e-4 before. The notebook, its predictions
and its reading rule were committed in `16b1896` before the control ran. The control's record
(`898081f`, written before this run's data was available) expected the same route as the
control, faster: fewer early guesses, and perhaps more wasted questions.

## Observed
Setting: c0.01_lr1e-4, arm B with c = 0.01 and learning rate 0.0001; 60 updates.

Predictions:
         name  observed op  threshold  passed
       learns  0.000000 ==       0.00    True
kl_last_third  0.011992 >=       0.02   False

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
   20  8.900       188             1.0                2.040      9.175           193              0.9961                       2.680                    2.010     0.5896
   40  9.785       178             1.0                2.000      8.795           197              0.9989                       2.590                    1.925     0.5944
   60  8.900       198             1.0                1.990      9.480           197              0.9979                       2.775                    2.075     0.5864

Changes from update 0 (paired over dev games, 95% bootstrap intervals):
        dev_M_change  dev_M_low  dev_M_high  wasted_change  wasted_low  wasted_high
update                                                                             
20             0.060     -0.425       0.520          0.485        0.04        0.910
40             0.945      0.345       1.565          0.400       -0.08        0.855
60             0.060     -0.395       0.510          0.550        0.08        1.045

Training, in windows of a third of the updates:
            kl  entropy  reward  grad_norm
window                                    
1-20    0.0223   0.5695  0.8575     0.0027
21-40   0.0096   0.5548  0.8984     0.0008
41-60   0.0120   0.5579  0.8903     0.0010

Reading (Eq. E12.3): learns = False; fewer wasted questions = False; drifting = False.

Decides: no key in configs/explore/shared.json (a diagnostic probe).

## Interpretation
- **By the reading rule, this setting does not learn, as predicted.** Greedy dev M changed by
  +0.06 moves after 60 updates (95% interval −0.40 to +0.51), and by +0.95 after 40 (+0.34 to
  +1.57). So at update 40, play was clearly worse than at the start. The prediction
  learns = 0 passes.
- **The KL prediction fails.** The card predicted a KL of at least 0.02 over the last 20
  updates ("steps 5 times larger move the policy further from the start"). It was 0.012. The
  windows of 20 updates gave 0.022, 0.010 and 0.012, and the first is raised by a single update:
  0.20 at update 9, with 0.005 at the next. Without that update the first window is 0.013. So
  the KL was about twice the control's (0.005 to 0.008), not more. The policy did move further
  than the control's: 52 of 200 greedy dev games were played move for move as at update 0
  after 60 updates, against 91 in the control. The direction of the card's reason held; its
  threshold was too high. The prediction stays failed.
- **What the policy did** (post-run checks in `post_run_check.py`, not pre-registered):
  - **The control's route, further: fewer early guesses.** In sampled play, losses fell from 18
    to 7, 3 and 3 at updates 20, 40 and 60 (the control: 18, 2, 12 and 11). At update 60, 17
    games went from lost to won and 2 from won to lost (exact sign test p = 0.001). In greedy
    play, losses fell from 9 to 2 at update 60 (8 against 1, p = 0.04), and guesses made with 2
    or more candidates left from 24 to 8.
  - **But won games got longer, and wasted questions rose.** In sampled play at update 60, the
    games won at both points took 0.81 more moves (+0.23 to +1.38). New questions asked with 2
    candidates left that rule nothing out rose by 0.55 per game (+0.08 to +1.05): the
    pre-registered measure moved the wrong way. In greedy play the same changes were smaller
    and their intervals include 0: +0.19 moves on games won both times (−0.28 to +0.61), and
    +0.33 wasted questions with 2 left (−0.05 to +0.71).
  - **So the two cancel.** In greedy play at update 60, the games whose outcome flipped
    lowered dev M by 0.12, and the other games raised it by 0.18. In sampled play the parts were
    −0.64 and +0.73.
  - **On the way, the policy overshot.** At updates 20 and 40, greedy play lost 11 and 10
    games at the move limit. With 2 candidates left, it kept asking questions that both
    candidates answer the same way, cycling through the same few (for example Q14 to Q19, then
    the same ones again), until 20 moves had passed with no guess. Greedy play at update 0
    never did this, and the control did it once (at update 20). At update 40, early wrong
    guesses also came back (12 games). By update 60 both kinds were gone (2 losses). The
    training games show the same dip: 92% were won in updates 11 to 20, against 98% to 99% in
    every other stretch of 10 updates.
- **This fits the exchange-rate diagnosis** (an interpretation). Under arm B at c = 0.01, not
  guessing with 2 candidates left is worth about 0.55 a game, and a wasted question costs 0.01.
  At 5 times the learning rate, the update pushes harder on "do not guess yet", which the reward
  pays for. It does not push on "ask the question that separates the last two", which the
  reward barely prices. The policy did not learn which question separates the two. It asked
  more of the questions it already asked, and when pushed too far it stopped guessing
  altogether. A larger learning rate made the control's route faster and less stable. It did
  not change the route.

## Alternative explanation
- **Chance.** This is one seed. The fall in sampled losses is large (17 against 2 flips), but
  the overshoot shows how far one point can sit from the trend at this learning rate: greedy
  dev M moved by 0.9 moves between updates 40 and 60, more than the bar of 0.5. A single point
  at 1e-4 says little about where the run is heading. This matters for reading c0.05_lr1e-4.
  There, a pass could be a favorable swing; the rule's second condition (a fall of at least
  0.25 at update 40) guards against that only partly, and any adoption still goes through E8's
  seeds (the card's table).
- **The KL spike at update 9.** The training games got worse right after it (updates 11 to 20).
  The trainer measures KL on each update's own samples, so one batch with a few unusual tokens
  can raise it; that update's gradient norm was also about 10 times the usual. Whether it
  started the dip, or was part of the same instability, cannot be told apart here.
- **Drift in the measurement itself is ruled out.** Greedy dev M at update 0 reproduced 8.84
  exactly, and probe EIG to within 0.00003, as in the control.
- **The `git_dirty: true` flag is most likely not a code change.** `environment.json` does
  not name the changed file, so this is the most likely cause, not a proven one. The data
  rebuild (`build_data`) rewrites one line of a tracked file,
  `data/processed/uci_zoo/profile_audit.json`: its `dataset_sha256`. The committed file holds
  the hash of `zoo.data` with Windows line endings (`c8fa0228…`), and every rebuild writes the
  hash of the file as checked out, with Unix line endings (`cddc71c2…`). Rebuilding a clean copy
  of `16b1896` locally reproduces exactly this one-line change, and nothing else. A run records
  `git_dirty` before its own rebuild, so a fresh clone reads false (the control, and the third
  run). This run started about 25 minutes after the control finished; if it ran in the control's
  runtime, the clone was already rebuilt once. The setup cell's messages ("Drive already
  mounted", "Locked packages already installed") cannot tell: the control printed them too,
  after the restart that follows installing the packages. The game manifests' hash matched
  (`332ad25d…`), the notebook differs from `16b1896` only in `GIT_REF` and `RUN_SETTING`, and
  the start reproduced the control's dev M and probe EIG exactly.

## Next step, and the notebook that owns it
- **Next:** the third setting, c0.05_lr2e-5, at the same commit (`16b1896`). Use a fresh
  Colab runtime (Runtime, then Disconnect and delete runtime), so the setup clones the
  repository again and `git_dirty` reads false. Then c0.05_lr1e-4 last. After all four, the
  card's table names the next step and its owner.
- **What to look for** (an expectation, not a change to the pre-registered rule): at c = 0.05,
  a wasted question costs 0.05 instead of 0.01, and running out of moves costs 1.05 instead of
  0.21. So the c = 0.05 runs test whether wasted questions fall, not only early guesses, and
  the move-limit loop should cost the policy more.
- **A gap in the drifting check** (noted, not changed): the rule's drifting flag uses the
  share of valid actions, and this failure kept every action valid. The records of the
  remaining runs report losses at the move limit alongside it, from the post-run check.
- **Edits to the notebook:** only `GIT_REF`, set to `16b18968a4c9dae1ee57be4fa122357d160e58c1`,
  and `RUN_SETTING`, set to `c0.01_lr1e-4`. `environment.json` shows `git_dirty: true`, for the
  reason under Alternative explanation. No prediction, gate or rule was changed after the data.
  This cell's open sections were filled in after the run (2026-12-16), and its printed output
  was replaced with the filled record. The Observed section is as the run printed it.
- **Decides:** no key in `configs/explore/shared.json` (a diagnostic run).

## Confidence and caveats
- **One seed, 200 dev games, 60 updates (40% of a main run).** The pre-registered result,
  no learning by the rule, is clear for this run. The move-limit losses are a direct
  observation (21 games over two points). The exchange-rate reading is an interpretation, and
  the checks behind it were chosen after the data.
- **Greedy and sampled play differ.** Greedy play is the pre-registered measure of M. Sampled
  play is what training sees, and at one sample per game it is much noisier; here the two
  agree on the direction of every change.
- **Time and memory.** The run took about 1 hour 45 minutes: updates took 81 s on average (62
  to 89 s), and each measurement 5.5 to 5.8 minutes. Peak GPU memory was 7.92 GiB allocated
  and 12.44 GiB reserved, at micro-batch 2, with no memory error over 60 updates.
