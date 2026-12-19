# Findings: E4, E5 and E6 did not learn at the hint start (2026-12-13)

## Why this report exists

E6's iteration-2 run (`E6-20261213T170153Z-6bc671a-pilot`) closed 1.5% of the gap in probe
EIG by update 71. Its learning curve was flat, as in iteration 1. The decision tree in
`notebooks/experiments/README.md` says to diagnose before changing a setting. So this report
asks two questions before anything changes:
- Did E4 and E5, which trained from the same start with the same settings, learn?
- What do the three runs together say about why the curve is flat?

It ends with a check that can tell the two leading explanations apart. That check is now
drafted as a subsection of E4 §5.

## What was compared

All three runs trained from the same start and with the same update settings:
- the hint start (E3 adapter `sft_adapter-20261209T060547Z-3440aa4-pilot`);
- learning rate 2e-5, β = 0.04, `dr_grpo`, no reward scaling;
- G = 4, 8 groups (32 games) per update, micro-batch 4;
- one seed per run.

| Run | Arm | Updates | Measured on held-out games |
|---|---|---|---|
| E4 `E4-20261209T074737Z-163ad0f-pilot` | I | 80 | nothing (training games only) |
| E5 `E5-20261209T110333Z-6bc671a-pilot` | B, I, S | 13 per arm | 200 dev games (greedy, paired with the start), and probe EIG |
| E6 `E6-20261213T170153Z-6bc671a-pilot` | I | 139 (then out of memory) | 200 dev games and probe EIG at updates 9, 18, 36 and 71 |

The per-update numbers below (moves, wins) come from the 32 games each update samples at
temperature 1. Every update draws games that no other update uses. So these numbers mix
two things: how the policy changed, and which games were drawn.

## Did E4 and E5 learn?

No more than E6 did.

### E4: an early setback and a recovery, not an improvement

Moves per training game and KL to the start, in windows of 20 updates:

| Updates | E4 moves | E4 KL | E6 moves | E6 KL |
|---|---|---|---|---|
| 1–20 | 9.80 | 0.015 | 8.32 | 0.006 |
| 21–40 | 8.80 | 0.008 | 8.79 | 0.007 |
| 41–60 | 8.45 | 0.009 | 8.49 | 0.013 |
| 61–80 | 8.43 | 0.008 | 8.55 | 0.017 |
| 81–100 | | | 8.78 | 0.009 |
| 101–120 | | | 8.44 | 0.007 |
| 121–139 | | | 8.85 | 0.008 |

**E6's windows show the level of play near the start.**
- E6's policy moved little and its dev play did not improve.
- Its windows stayed between 8.3 and 8.8 moves. That range is window-to-window noise from
  drawing different games.
- E4's own 1,600 sibling games, sampled from the start on dev games, averaged 8.80 moves
  (SE 0.10), which is consistent.

**E4 left that range only at the beginning.**
- Its first 20 updates averaged 9.8 moves, above every E6 window. Several of those batches
  lost 3 to 5 of their 32 games.
- Its KL in those updates was 2.6 times E6's, and five of its eight KL spikes above 0.02
  fall in updates 12–18.
- From update 41 on, E4 played 8.4 moves, inside E6's range.

**So E4's record overstates what happened.**
- The record says the policy learned: moves fell from 9.3 to 8.4 between the first and the
  last 40 updates (t = −3.3), and wins rose from 95.9% to 97.8% (t = 2.3).
- But the first 40 updates contain the early setback. The comparison measures recovery from
  it, not improvement over the start.
- Those tests were also not planned before the run.

The E4 record itself is left as written, because it is the run's record. This report
replaces its reading.

### E5: a small early gain, which E6 shows does not grow

After 13 updates, on 200 paired dev games:
- arm I played 0.45 fewer moves than the start (95% interval −0.84 to −0.08);
- the shuffled control S also played 0.45 fewer moves;
- arm B played the same number (0.00).

Probe EIG rose by 0.002 bits under I, 0.009 under B and 0.005 under S. That is about 1% of
the start's 0.587 bits.

E6 reached the same point by update 18: 0.50 fewer dev moves than at step 0. But it fell
back afterwards: 0.28 fewer at update 36, and 0.16 fewer at update 71. Probe EIG went from
0.587 at step 0 to 0.597 at update 18, then back to 0.591 at update 71.

So E5's gain is what E6 showed early, and E6 shows it does not last. S gained as much as I,
so the gain is not tied to the information the bonus rewards.

## What the three runs show

These are observations; their interpretation follows in the next section.

1. **The policy changes but does not improve.**
   - KL to the start rises to about 0.01 within 10–20 updates and then stays at that level.
   - Greedy dev play changes in many games without better outcomes: 102 (I), 112 (S) and
     142 (B) of 200 games in E5, and 116–126 of 200 at each E6 point.
   - E4's per-token entropy fell from about 0.59 to 0.55 over its 80 updates.
2. **Most groups carry little signal.**
   - 80% of groups of 4 are all won (E4's 1,600 sibling games).
   - In an all-won group, the advantages come only from differences in moves and in the
     bonus. Their mean size is about 0.02, against about 0.43 in groups with a loss (E5).
3. **The gradient follows the batch's spread of rewards.**
   - Over updates, the gradient norm correlates with the batch's reward spread: 0.70 in E4
     and 0.82 in E6.
   - The spread is largest in batches with losses. In E4, batches that lost more games also
     logged a higher KL (correlation 0.44; 0.14 in E6).
4. **Most losses are close to coin flips.**
   - 104 of E4's 114 sibling losses are wrong guesses, mostly made with two candidates
     left. The start wins 47% of the games where it reaches that point.
   - A game's advantage is shared by all of its action tokens, about 28 per game. A better
     question asked with two candidates left therefore gets the same credit as every other
     move of that game.
5. **The bonus mostly repeats the move cost.** The information term is 9% of the total
   |advantage| in arm I. Within a group, it correlates 0.77 with fewer moves (E5).
6. **A larger learning rate did move the policy, once, before the hint.**
   - In iteration 1, E5 at learning rate 1e-4 changed arm I's question choice within 13
     updates: probe EIG of I minus B was +0.036 bits (SE 0.0055), and S did not move.
   - At 2e-5 in iteration 2, no arm moved probe EIG by more than 0.009 bits.
   - But that run was before the hint: the start won 6% of games, and every game had 5
     moves. No arm played better, and arm I's KL averaged 0.082, about 8 times the
     iteration-2 level.

## Candidate causes

**(a) The signal is weak and noisy at an extreme win rate.** This is the best-supported
explanation.
- Observations 2–5 all point to it: few groups contain a loss, the update follows those
  few, and their lesson is spread over every move of the game.
- If this is the cause, updates from independent batches point in nearly unrelated
  directions. A larger learning rate would then mostly add random drift.

**(b) The learning rate is too small.** This is possible, but not shown.
- Observation 6 supports it.
- Against it, that evidence comes from another regime, and the larger step did not make any
  arm play better.
- If this is the cause, independent updates agree in direction, and the step size is what
  limits progress.

**(c) The KL penalty (β = 0.04) holds the policy back.** This is unlikely to be the main
brake. A rough estimate, not a measurement:
- Per token, the penalty pushes back like an advantage of about β times the log-probability
  ratio. At the observed KL of about 0.01 per token, that ratio is about 0.14 (KL ≈ ratio²/2).
- So the push-back equals an advantage of about 0.006.
- That is a third of a typical all-won group's advantage (0.02), and about 1% of a group
  with a loss (0.43).
- So the penalty could hold back the push from all-won groups, but not the push from groups
  with a loss. It would matter only if the steady part of the signal were that small,
  which is (a) again.

**(d) The warm start.** This is likely part of the picture, but untested.
- Both flat curves started at an extreme win rate: 6% before the hint (most groups all lost)
  and 93% with it (most groups all won).
- Those are the regimes where comparing a game with its siblings says least about outcomes.
- The hint was a design change, not an experiment on this question, so the runs cannot
  test it.

**The KL plateau does not separate (a) from (b).** With β > 0, a steady push also levels
off, at the KL where the penalty balances it. So the plateau shows only that the change is
bounded, not whether its direction is steady or random.

**What "flat" can and cannot detect here.**
- It means no change larger than about 0.4 moves on 200 paired dev games (the half-width of
  E5's intervals), or about 0.01 bits of probe EIG.
- The probe states are early-game states (depth 0–4). The start wastes most of its questions
  late: 75% of the questions it asks with two candidates left have zero expected
  information gain. An improvement confined to the late game would not show in probe EIG.
- Each run has one seed.

## The check that separates (a) from (b)

A new subsection of E4 §5, "Gradient signal at the start", runs before E4's updates. It does
not need a learning curve.

**What it does.**
- A second trainer on the same model, with E4's update options, runs at learning rate 0, so
  the policy never moves. It plays one group of G fresh training games per step, 64 groups
  by default.
- A callback copies each group's gradient, as the optimizer would see it.
- From the matrix of dot products between group gradients, it estimates:
  - ‖μ‖², the squared size of the mean gradient (the signal);
  - tr Σ, the total variance of a group's gradient (the noise);
  - ρ_B = ‖μ‖² / (‖μ‖² + tr Σ / B), the expected agreement between two independent
    updates of B = 8 groups, close to the cosine between their gradients;
  - B_noise = tr Σ / ‖μ‖², the number of groups per update at which signal and noise are
    equal (the gradient noise scale of McCandlish et al., 2018, "An Empirical Model of
    Large-Batch Training");
  - the same statistics separately for groups with one outcome and groups with both,
    including how much of the summed squared gradient comes from each.
- As a direct check, it also splits the 64 groups into 8 disjoint pseudo-updates and
  reports the mean cosine between their gradients.

**How to read the result.** The thresholds below were confirmed on 2026-12-13, before the
run:

| Result | Reading | Next step |
|---|---|---|
| ρ_8 ≥ 0.5 | Updates mostly agree; the step size limits progress | Write a learning-rate rule into E4, with its KL check; then E5, E6, E8 |
| ρ_8 ≤ 0.1 | At least 90% of each update is noise | A larger learning rate would mostly add drift. Raise the signal per update first: more groups per update (E1: memory and cost), G = 8 (E4, then E1 and E2), or a design change (credit per move, a different start). These are the team's decisions |
| between | Both limit progress | Both levers; the size of B_noise says how many groups per update would balance them |

**What it cannot tell.**
- It measures the start only. The signal can change as the policy moves.
- The reading uses the model for plain gradient descent. AdamW rescales each parameter, so
  the thresholds are a guide, not exact.
- It measures arm I only, the arm E6 trains.

It adds about 12 minutes to E4 on a T4: 688 s for 64 groups, measured in iteration 3's first
E4 run.

## What this means for iteration 3

- **Result** (added after the run): E4 `20261214T025334Z-82bfe64-pilot` measured ρ₈ = 0.13
  (95% interval −0.06 to 0.32). That is "between" in the table above, so both levers apply,
  and the learning-rate path alone is ruled out. Its decision record also finds that, at
  this start, arms I and B have almost the same advantages (cosine 0.9992); the design
  options for that are checked in `docs/findings-2026-12-13-arm-separation.md`. The next step
  is open: see the iteration log, `results/experiments/README.md`.

- **No setting changes because of this report.**
- **E4 re-runs with the new subsection.** The re-run also audits the update on a GPU at
  micro-batch 2, with the fix to its cell 33. Its result chooses the path in the table above.
- **E6 still runs once, after that choice.**
- **Done before the re-run (2026-12-13):**
  - the thresholds above were confirmed;
  - E4's header and the reasons given for its predictions now describe the hint start;
  - E4's `seconds_per_update` is 90 (87 s measured in iteration 2);
  - the run uses the short length: 64 sibling games, 16 updates and 64 gradient groups,
    about 1 h.

## How the numbers were computed

- **Per-update values** come from `trainer/metrics-0.jsonl` in the E4 and E6 run folders
  under `results/experiments/iteration-2-candidate-hint/`.
  - Rollout records give `rollout/moves` and `rollout/success`. Update records give `kl`,
    `grad_norm`, `reward_std` and `entropy`. The two are matched in order.
  - E4's first rollout record is the 4-game audit batch of its cell 33, and is skipped.
  - Windows are plain means over 20 updates. Correlations are Pearson correlations over
    updates.
- **E5's numbers** come from its decision record and `updates.jsonl`.
- **E6's dev and probe points** come from its decision record.
- **The sibling games' mean moves** come from `siblings.jsonl` in E4's `e4_siblings`
  artifact: 1,600 games, 8 per dev game.
