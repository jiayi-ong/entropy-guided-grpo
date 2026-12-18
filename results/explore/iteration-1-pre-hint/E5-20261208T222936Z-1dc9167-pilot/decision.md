# E5 decision record (20261208T222936Z-1dc9167-pilot, mode pilot)

## Observed
Predictions:
                                         name  observed op  threshold  passed
                   probe_eig_change_I_minus_B  0.036346  >       0.00    True
abs_probe_eig_change_S_minus_B_over_I_minus_B  0.062431  <       0.50    True
               invalid_repeat_rate_change_max  0.000000 <=       0.02    True

Gates:
                  name  observed op  threshold  passed
informative_fraction_B  0.221154  >        0.0    True
informative_fraction_I  1.000000  >        0.0    True
         exploit_flags  1.000000 ==        0.0   False
    matrix_fits_budget  1.000000 ==        1.0    True

Proposed values: {"reward.move_cost": 0.01, "reward.information_weight": 0.2, "reward.information_discount": 0.95, "eval.dev_games": 200, "eval.decoding": "greedy", "exploits": ["I"]}

## Interpretation
Run settings: commit 1dc9167, with grpo.learning_rate overridden from 2e-5 to 1e-4 in the notebook
(logged as 1e-4 at every update of every arm), arm_minutes = 20 (13 updates per arm, probe points
after updates 2, 4, ..., 12 and 13), 200 dev games and TIME_BUDGET_MIN = 240.

Only arm I changed how it chooses questions, and the effect is clear on the probe states. At update
13 the expected information of the question the policy asks (conditional probe EIG; regret mirrors
it) rose by 0.0305 bits under I (SE over the 128 states 0.0053), and fell under B (-0.0097, SE
0.0029) and S (-0.0042, SE 0.0026). On probe EIG, I - B = +0.0363 (SE 0.0055), S - B = +0.0023
(SE 0.0020) and I - S = +0.0341 (SE 0.0051), so S behaves like B, as predicted (ratio 0.06).

Dev games confirm it. B and S ended with the same greedy play: the same four questions as the start
(Q0, Q1, Q5, Q6, now opened with Q5) and the same outcome in all 200 games. I's questions changed
completely: it opens with Q5 or Q6 depending on the game, then mostly asks Q18 and Q19. Its first
two questions carry more expected information than the start's (0.95 and 0.90 bits, against 0.92
and 0.59), its third carries less, and the realized total after 4 questions is unchanged (2.75 vs
2.77 bits). This front-loading is what the discount delta = 0.95 pays for.

No arm plays better. Every policy plays exactly 5 moves (4 questions, then a guess) in all 200 dev
games, so dev M = 21 - 16 x win rate and says nothing yet about move efficiency. Wins: start 10,
B 16, I 9, S 16. Guesses still ignore the answers (guess fit 0.15 to 0.19, chance 0.17). B and S
won more only because they moved their guess to rows G0 to G4 (99 to 100% of guesses, start 0.5%);
a fixed-row guess wins about 1/16 of games, so 5% and 8% are both chance. After 4 questions about
2.8 candidates fit the answers, so a random pick among them would win about 51% of games. Only the
success term rewards that, and it is the same in every arm.

The exploit flag on I is a false positive of the rule. The rule needs only "reward rose" and "dev M
got worse", with no margin on either. I's dev M rose by 0.08 because one of 200 dev games went from
a win to a loss (paired 95% interval 0 to 0.24). I's reward rose by 0.0185 from the first to the
last quarter (3 updates each; per-update reward SD 0.043), and all of that rise is its information
term. That is the bonus doing what it was built for, not worse play: I's training invalid + repeat
rate fell (-0.002), and dev play had no invalid or repeated actions in any arm.

The higher learning rate has visible costs. KL to the start: I averaged 0.082 and peaked at 0.171
(update 10, then 0.095 at 13); B and S averaged 0.027. I's probe EIG peaked at update 8 (0.597) and
fell back to 0.577, because its question mass rose to 0.90 and returned to 0.83; its conditional
EIG held at 0.622 from update 10. Probe action entropy rose in every arm by update 2 and then fell
below the start by update 13 (B -0.086, I -0.055, S -0.043 nats). B's training invalid + repeat
rate doubled from the first to the last quarter (0.006 to 0.014; 0.035 at update 11), under the
0.02 flag threshold, and its probe invalid mass doubled (0.0025 to 0.0053).

## Alternative explanation
1. Seed noise. There is one seed per arm. The SEs above are over probe states and leave out
    training noise between seeds. I - S = 0.034 is about 7 state-SEs, so seed noise would have to be
    large to erase it; E9 measures it.
2. Moved further, not learned better. I's group rewards always differ (informative fraction 1.0,
    against 0.22 for B, about 1.8 of 8 groups per update), so it gets the most consistent signal and
    moves furthest (highest KL). S has the same informative fraction but moved no further than B, so
    signal density alone does not explain I.
3. The stopping point matters. I's probe EIG rose and fell within 13 updates, so its value depends
    on when it is read. Conditional EIG was flat from update 10, which makes it the safer reading.
4. Paying for length. A lost game is charged 21 moves however long it is, so under I an extra
    question in a game that will be lost costs nothing and earns bonus. I's sampled training games
    grew from 5.0 to 5.7 moves (updates 9 and 10) and then fell back to 5.25; greedy dev games stayed
    at 5. Asking more is the intended direction, but if games get longer without more wins, the bonus
    is paying for length.
5. B and S may match on the dev games because their shuffled-bonus differences are small next to the
    success term, so both follow the same few training wins (hence the same guess-row shift).

## Decision, and the config keys to change
- grpo.learning_rate: 2e-5 -> 1e-4, provisionally. At 1e-4 the mechanism this pilot tests is clearly
  visible in 13 updates. E6 ran arm I at 2e-5 for 146 updates, and its probe EIG rose by at most
  0.012 at its checkpoints and ended at +0.006. The value stays provisional until a 150-update run
  at 1e-4 shows that KL, entropy and the invalid + repeat rate stay bounded (see follow-up 1).
- grpo.updates_per_run stays pending: rerun E6 at 1e-4, because its 2e-5 curve does not describe a
  1e-4 run.
- reward.move_cost = 0.01, reward.information_weight = 0.2, reward.information_discount = 0.95,
  eval.dev_games = 200, eval.decoding = "greedy": keep. They are already in shared.json.
- Exploits: none. The gate failure is understood (one dev game, and a rule with no noise margin),
  so I is not treated as an exploit and the values above are copied despite the FAIL.
- cost.seconds_per_update stays 88 (E1 decides it). Measured here: 58.5 s at 5-move games. The
  matrix fits either way: 32.0 T4 hours at 58.5 s, about 47 hours at 88 s, against 60 available.

## Confidence and caveats
Mechanism (I changes question choice; S does not): fairly high for this seed. Probe contrasts are
about 7 state-SEs, and S matches B exactly on the dev games. Still one seed and 13 updates. Effect
on moves: none, and this start cannot show one until some arm uses the answers when it guesses.
Stability at 1e-4 over 150 updates: unknown. The main runs are about 11 times longer than this
pilot, and the KL peak, falling entropy and B's rising invalid + repeat rate are early warnings.
Follow-ups:
1. Rerun E6 (arm I, 150 updates) at 1e-4. It sets the run length and is the stability check: watch
    KL, probe action entropy, informative fraction, invalid + repeat rate and moves per game. If KL
    keeps climbing or entropy collapses, try 5e-5 or a larger beta before the main runs.
2. Before the main runs, give the exploit rule a noise margin: for example, flag only when the
    paired dev-M interval lies above 0 and the reward rise exceeds its update-to-update noise.
3. Watch guess fit against chance (does any arm start using the answers?) and whether I's games get
    longer without more wins.
4. The log-prob gap (max over 2 dev games per probe point) stayed between 0.010 and 0.023 with no
    trend (start 0.014). The dashed "E4 gate" line at 1e-3 in the training figure does not match
    E4's gate (mean gap <= 0.01).

## Added in the records review (2026-12-15)

These notes were added after the run by the review of the exploratory-run records
(`docs/findings-2026-12-15-explore-records-review.md`). The text above is unchanged.

**Why this run.** This is a learning-rate probe, not a planned re-run of E5's settings decision.
E6's first run (`E6-20261207T232307Z-1dc9167-pilot`) found no learning curve at learning rate 2e-5
over 146 updates, and E4's and E6's records suggested trying a larger rate. This run repeated E5
with the learning rate set to 1e-4 in the notebook, to see whether a larger step moves the policy
at all.

**Notes from the review.**
- **The executed notebook has ten cells that the commit `1dc9167` does not have.** They split
  probe EIG into question mass and conditional EIG, give the contrasts by depth, and add the
  dev-play and training-signal tables. The record's conditional-EIG numbers come from them. The
  same sections were committed to E5 later, in `71699c8` (2026-12-08), so the analysis can be
  re-run from that commit. The record states the learning-rate override but not the added cells.
- **This run's proposal was never applied.** `shared.json` kept 2e-5. The candidate hint replaced
  the warm start before the 150-update stability check at 1e-4 could run (see the iteration log).
- **No record was in the run's zip.** The local export has no `decision.md`. This record was
  written after the run, from the executed notebook.
