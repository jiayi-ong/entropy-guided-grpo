# E5 decision record (20261207T223753Z-9811dad-pilot, mode pilot)

## Observed
Predictions:
                                         name  observed op  threshold  passed
                   probe_eig_change_I_minus_B  0.002142  >       0.00    True
abs_probe_eig_change_S_minus_B_over_I_minus_B  1.555307  <       0.50   False
               invalid_repeat_rate_change_max  0.000000 <=       0.02    True

Gates:
                  name  observed op  threshold  passed
informative_fraction_B  0.240741  >        0.0    True
informative_fraction_I  1.000000  >        0.0    True
         exploit_flags  1.000000 ==        0.0   False
    matrix_fits_budget  1.000000 ==        1.0    True

Proposed values: {"reward.move_cost": 0.01, "reward.information_weight": 0.2, "reward.information_discount": 0.95, "eval.dev_games": 64, "eval.decoding": "greedy", "exploits": ["I"]}

## Interpretation
Run settings differed from the notebook defaults: arm_minutes = 40 (27 updates per arm) and
TIME_BUDGET_MIN = 240. Everything else came from shared.json at 9811dad.

Only arm I changed how it chooses questions. On the 128 probe states, the expected information of
the question the policy asks (conditional probe EIG; regret mirrors it) rose by 0.0085 bits under I
(SE over states 0.0017), against 0.0007 under B and 0.0020 under S. I is also the only arm whose
greedy questions changed on the dev games: the start, B and S ask Q0 Q1 Q5 Q6 in all 64 games, while
I opens with Q7 in 40 of them. S has the same informative fraction as I (1.0) and a similar reward
spread, yet barely moved, so a denser reward alone does not explain I's change.

Prediction 2 failed, but S did not track I. S ended below B on probe EIG (S - B = -0.0033,
SE 0.0015), and I stayed above S (I - S = +0.0055, SE 0.0021). Per state, probe EIG = question mass
x conditional EIG. B raised its question mass the most (+0.020: it guesses less often at the probe
states), which lifts its probe EIG without better questions. On conditional EIG alone,
|S - B| / (I - B) = 0.0013 / 0.0078 = 0.17. This split is post hoc; the prediction as written
failed. The ratio is also unstable here: its denominator (I - B = 0.0021) is only 1.3 SE from zero.

The exploit flag on I is a false positive of the rule. The rule needs only "reward rose" and "dev M
got worse", with no margin on either. I's reward rose by 0.0015 from the first to the last quarter
(per-update reward SD 0.057), and its dev M rose by 0.25 because one of 64 dev games went from a win
to a loss (paired 95% interval 0 to 0.75). Against an exploit: the training invalid + repeat rate
fell (-0.001); dev play had no invalid or repeated actions in any arm; every game still has exactly
5 moves; and I's information term rose about as much as S's (+0.0074 vs +0.0055 per game), where
the bonus is not tied to the game.

No arm changed dev outcomes. Every policy plays exactly 5 moves (4 questions, then a guess), so dev
M = 21 - 16 x win rate and says nothing yet about move efficiency. Wins out of 64: start 6, B 5,
I 5, S 7; all paired intervals include 0. Every arm's guesses still ignore the answers (guess fit
0.19 to 0.22, chance 0.20). B's main change is where it guesses: 77% of its guesses are now in rows
G0 to G4 (start 2%), with no gain in wins.

For the main runs: I gets a signal in every group (informative fraction 1.0, against 0.24 for B,
about 2 of 8 groups per update) and uses it to change question choice, as designed. But at this
start the bottleneck is the guess, not the questions: after 4 questions about 3.2 candidates fit the
answers, so a random pick among them would win about 44% of games instead of 9%. Neither bonus
rewards that; only the success term does, and it is the same in every arm.

## Alternative explanation
1. Seed noise. There is one seed per arm, and the arms' sampled games start to differ at update 7,
    so two runs of the same arm would also drift apart. The SEs above are over probe states only and
    leave out this training noise. A seed-to-seed spread of 0.005 to 0.01 bits would erase every
    probe contrast here; E9 measures it.
2. A near-tie flip. I's new greedy opening exaggerates a small shift. At the first move (mean over
    the 26 depth-0 probe states) the start's p(Q0) = 0.245 and p(Q7) = 0.223 were almost tied; I
    moved them to 0.249 and 0.252. The new script is not more informative on the dev games: 2.50 bits
    gained after 4 questions, against 2.55 for the start (better first and second questions, weaker
    third and fourth).
3. Sparse-signal drift. B's guess-row shift and question-mass rise may be noise: each B update
    learns from about 2 groups, all decided by wins at a chance-level start.
4. An early exploit. I's flagged rise could be the start of an exploit too small to see in 27
    updates (18% of a 150-update run). Nothing points to it, but the run is short.
5. Drift rather than better questions. I's probe action entropy rose (+0.065 nats; B and S flat) and
    its KL is the largest (0.011 at update 27, against 0.008 for B and 0.0045 for S). This may be the
    bonus spreading mass over several similarly useful questions, or the start of drift.

## Decision, and the config keys to change
- reward.move_cost = 0.01, reward.information_weight = 0.2, reward.information_discount = 0.95,
  eval.decoding = "greedy": keep. They are already in shared.json.
- eval.dev_games: 64 -> 200 (all dev games). With 5 to 7 wins per arm, 64 games give paired M
  intervals of about +/-1.25 moves; 200 games narrow them about 1.8-fold. Measured cost: about 25 s
  of generation per 64-game evaluation, so under 2 minutes per run.
- Exploits: none. The gate failure is understood (the rule has no noise margin; see Interpretation),
  so I is not treated as an exploit and the values above are copied despite the FAIL.
- cost.seconds_per_update stays 88 (E1 decides it). Measured here: 56.9 s at 5-move games. The
  matrix fits either way: 30.7 T4 hours at 56.9 s, about 46 hours at 88 s, against 60 available.
- grpo.updates_per_run stays pending (E6).

## Confidence and caveats
Mechanism (I changes question choice; S does not): moderate. Three views show I moving and S not
(conditional probe EIG, probe action entropy, greedy questions), but it is one seed and 27 updates,
and the effect is small (0.0085 bits on 0.59). Safety: no sign of an exploit in 27 updates, but
the rule meant to catch one has no noise margin. Effect on moves: none seen, and this pilot could
not have seen one.
Surprise: B learned a guess-row preference, not better play.
Follow-ups:
1. Before the main runs, give the exploit rule a noise margin: for example, flag only when the
    paired dev-M interval lies above 0 and the reward rise exceeds its update-to-update noise.
2. In the main runs, report question mass and conditional EIG separately, and test I - S on
    conditional EIG instead of a ratio whose denominator can be near zero.
3. Watch guess fit against chance (does any arm start using the answers?), I's action entropy and
    KL, and the invalid + repeat rate.
4. The log-prob gap (max over 2 dev games per probe point) stayed between 0.009 and 0.025 with no
Surprise: B learned a guess-row preference, not better play.
Follow-ups:
1. Before the main runs, give the exploit rule a noise margin: for example, flag only when the
    paired dev-M interval lies above 0 and the reward rise exceeds its update-to-update noise.
2. In the main runs, report question mass and conditional EIG separately, and test I - S on
    conditional EIG instead of a ratio whose denominator can be near zero.
3. Watch guess fit against chance (does any arm start using the answers?), I's action entropy and
    KL, and the invalid + repeat rate.
4. The log-prob gap (max over 2 dev games per probe point) stayed between 0.009 and 0.025 with no
    trend, below E4's step-0 max of 0.046. The dashed "E4 gate" line at 1e-3 in the training figure
    does not match E4's gate (mean gap <= 0.01).

