# Decision (2026-12-16, decided 2026-12-17): re-price the move cost to c = 0.05?

**Status.** Decided on 2026-12-17, as part of the main-run decision
(`docs/decision-2026-12-17-main-run.md`): the main run uses c = 0.05. The fields are filled in under
"The decision", and this status was updated on 2026-12-18. The rest of the text is the draft as the
team read it, so it speaks of the decision as still open.

**The draft's own status line.** A draft for the team decision. E12's four runs are done, and its card's table
names re-pricing as the lever. This document brings the four runs together: what they found
one by one, what they show when compared with each other, what re-pricing would change, and the
options. Nothing in `configs/experiments/shared.json` changes until the team decides. The section
"The decision" at the end is left for the team to fill in.

## In short

**The question.** No training run from the hint start had improved play. Two levers had never
been tried there: a larger move cost c, which pays more for each wasted question, and a larger
learning rate. E12 trained arm B for 60 updates at each of c in {0.01, 0.05} × learning rate in
{2e-5, 1e-4}, one run per setting, from the same start, on the same games.

**The pre-registered result.** Only c = 0.05 at 2e-5 learns by the reading rule: greedy dev M
fell by 0.74 moves (95% interval −1.19 to −0.30). So the card's table names re-pricing as the
lever. 5 of the card's 9 predictions held; the two it got most wrong are that c = 0.05 at 2e-5
would not learn, and that c = 0.05 at 1e-4 would.

**What the four runs show together** (compared after the data, not pre-registered):
- **c = 0.05 beats c = 0.01.** At update 60, averaged over the two learning rates, M is lower
  by 0.56 moves in greedy play (−0.84 to −0.27) and by 0.55 in sampled play (−0.96 to −0.17).
- **But where it shows depends on the learning rate.** At 2e-5 it shows in greedy play, steadily
  over updates 40 and 60, and not in sampled play. At 1e-4 it shows in sampled play, at every
  point, and greedy play swings. No single setting improved in both.
- **1e-4 makes greedy play unstable.** Both runs at 1e-4 swung, at one point, into a loop of
  useless questions with 2 candidates left; at that point greedy dev M was 0.9 to 1.1 moves
  worse than at the start. No point at 2e-5 was worse than the start.
- **The route was not the one E10 predicted.** Every setting learned to stop guessing before
  the last two candidates are separated. No setting cut the questions with 2 left that rule
  nothing out. What c = 0.05 adds is in the length of won games.

**How strong the evidence is.** Each setting ran once, with one training seed. All intervals here
cover the choice of dev games, not the training seed. The effect of c, about 0.55 moves, is near
the size the card said one seed cannot tell from noise (about 0.5). Two independent runs at each
c point the same way at update 60, which helps; that each learning rate shows it in only one
mode does not.

**Recommendation (for the team to accept or change).** Take re-pricing as the direction, keep the
learning rate at 2e-5, and confirm before spending the re-run chain's GPU time: run c = 0.05 at
2e-5, and the control, at a second training seed (about 4 T4-hours). In parallel, decide what
arm I's bonus becomes at c = 0.05, which E2 needs before it re-runs.

## Why: the problem E12 was built for

These come from the central history (`results/experiments/README.md`, iteration 3) and the
next-steps discussion of 2026-12-15.

- **No run from the hint start improved play.** E4, E5 and E6 all trained at 2e-5. E6's second
  iteration trained arm I for 71 measured updates with dev M flat (8.84 at the start).
- **Each update carries little consistent signal.** Two independent updates of 8 groups agree
  about 13% (ρ₈ = 0.13, E4). A weak signal can still add up over many updates, but every
  measurement of it was at learning rate 0, so whether it adds up was never tested.
- **The reward pays for the wrong part of the problem: its exchange rate.**
  - At c = 0.01, a loss against a 9-move win costs 1 + 0.01 × 12 = 1.12 in arm B's reward: 112
    moves' worth of move cost. H1's measure M counts the same loss as 12 extra moves. So the
    reward is about 9 times more averse to losses than M.
  - Most of M's room to improve is wasted moves in won games. With 2 candidates left, about
    three in four new questions rule nothing out, and each costs only 0.01.
  - At c = 0.05, the same loss costs 1.60, or 32 moves of move cost: about 2.7 times M's 12.
- **E10's screens of c** (third and fourth runs, at learning rate 0): from c = 0.01 to 0.05, each
  update aims more at fewer wasted questions (the waste tilt rises from 0.14 to 0.29), but is less
  consistent (ρ₈ falls from 0.147 to 0.115, on every draw). Whether such updates still add up
  over a run was inconclusive, so the team chose (2026-12-16) to test it in real training.
- **The claim this serves** (decided 2026-12-15): H1 and H2 keep their question, whether the
  information bonus helps beyond a speed reward. The base reward that every arm shares may be
  re-priced toward M. Raising c is that re-pricing: arm B stays 1[win] − c·M.

## What E12 tested

**Design** (the card in `notebooks/experiments/E12_arm_b_learning_probe.ipynb`, committed in
`16b1896` before the first run):
- arm B only: R = 1[win] − c·M, with M the moves of a win, or 21 for a loss;
- four settings, one run each: c in {0.01, 0.05} × learning rate in {2e-5, 1e-4}. The control is
  today's setting, c = 0.01 at 2e-5;
- the same start (E3's SFT adapter), the same 480 training games in the same order, the same
  sampling seed and the same 200 dev games in every run. Only c and the learning rate differ;
- 60 updates each, measured after updates 0, 20, 40 and 60:
  - **greedy play** (the model's most likely move at each step, as the main runs evaluate) on
    the 200 dev games: M and wins;
  - **sampled play** on the same games, at the training temperature: M, and the new questions
    asked with 2 candidates left that rule nothing out ("wasted questions");
  - probe EIG, and KL to the start from the trainer's log.

**Reading rule** (Eq. E12.3). A setting *learns* if greedy dev M at update 60 is at least 0.5
moves below update 0, with its paired 95% interval below 0, and at least 0.25 below at update 40.
It *wastes fewer questions* if the sampled wasted questions with 2 left at update 60 are below
update 0, with the interval below 0.

**The card's table** names the next step from which settings learn. The row that applies: "only
settings at c = 0.05 learn, c0.05_lr2e-5 among them: re-pricing is the lever. A team decision on
re-pricing; E2 re-runs at the new c, then E4, E5, E6 and E8."

**The exploit check for c = 0.05** is written in the card instead of an E2 run (decided
2026-12-16): under arm B every win beats every loss for any c below 1 (the gap is 1 + c), and
while at least two moves remain, guessing with 2 candidates left never beats asking one more
question first (the second is worth at least 0.5 more).

## The four runs, one by one (pre-registered)

| Setting | Run (record) | Greedy M change at 20 / 40 / 60 | Learns | Sampled wasted with 2 left at 60 | KL by window of 20 updates |
|---|---|---|---|---|---|
| c0.01_lr2e-5 (control) | `E12-20261216T065529Z-16b1896-pilot` | −0.10 / −0.28 / −0.18 (−0.55 to +0.18) | no | +0.29 (−0.16 to +0.72) | 0.007, 0.008, 0.005 |
| c0.01_lr1e-4 | `E12-20261216T090854Z-16b1896-pilot` | +0.06 / +0.95 / +0.06 (−0.40 to +0.51) | no | +0.55 (+0.08 to +1.05) | 0.022, 0.010, 0.012 |
| c0.05_lr2e-5 | `E12-20261216T194257Z-16b1896-pilot` | −0.32 / −0.74 / −0.74 (−1.19 to −0.30) | **yes** | +0.59 (+0.14 to +1.04) | 0.003, 0.004, 0.007 |
| c0.05_lr1e-4 | `E12-20261216T215608Z-16b1896-pilot` | +1.09 / −0.05 / −0.49 (−0.94 to −0.05) | no | −0.02 (−0.51 to +0.43) | 0.015, 0.023, 0.021 |

The records are under `results/experiments/iteration-3-memory-and-curve/`. Every run passed its five
gates, and every run's update 0 reproduced E6's dev M of 8.84 exactly.

**The predictions** (5 of 9 held):

| Setting | Prediction | Observed | Held? |
|---|---|---|---|
| c0.01_lr2e-5 | does not learn | does not learn | yes |
| c0.01_lr2e-5 | KL over the last 20 updates ≤ 0.02 | 0.005 | yes |
| c0.01_lr1e-4 | does not learn | does not learn | yes |
| c0.01_lr1e-4 | KL ≥ 0.02 | 0.012 | no |
| c0.05_lr2e-5 | does not learn | learns | **no** |
| c0.05_lr2e-5 | KL ≤ 0.02 | 0.007 | yes |
| c0.05_lr1e-4 | learns | does not learn | **no** |
| c0.05_lr1e-4 | wastes fewer questions | no change | **no** |
| c0.05_lr1e-4 | KL ≥ 0.02 | 0.0205 | yes |

The card expected the larger move cost to matter only together with larger steps, because AdamW
scales each step to the gradient's running size. Instead the larger move cost changed play at
today's learning rate, and the larger steps mostly added instability.

## The four runs together (after the data)

Every run plays the same 200 dev games, and at update 0 all four play them move for move the
same way, in greedy and in sampled play (checked). So any two runs can be compared game by game,
as a paired difference in M, and the four runs form a 2 × 2 of the two levers. None of this was
pre-registered.

All numbers in this section come from
`results/experiments/iteration-3-memory-and-curve/E12-joint-analysis/joint_check.py` (its output is
saved next to it), and from the runs' own `post_run_check.py`. Intervals are 95% paired bootstrap
intervals over games (2000 resamples). **Each setting has one training seed, so no interval here
includes the variation from one training run to the next.**

### 1. The effect of the move cost

The difference in M, c = 0.05 minus c = 0.01, at the same learning rate, on the same dev games.
Below 0 means c = 0.05 plays in fewer moves.

**Greedy play:**

| | Update 20 | Update 40 | Update 60 | Mean over the three |
|---|---|---|---|---|
| at 2e-5 | −0.22 (−0.57 to +0.13) | −0.47 (−0.82 to −0.10) | −0.56 (−0.91 to −0.24) | −0.42 (−0.68 to −0.16) |
| at 1e-4 | +1.03 (+0.44 to +1.59) | −0.99 (−1.49 to −0.50) | −0.55 (−1.03 to −0.12) | −0.17 (−0.47 to +0.12) |
| average of the two (main effect) | +0.41 (+0.09 to +0.73) | −0.73 (−1.04 to −0.40) | −0.56 (−0.84 to −0.27) | −0.29 (−0.48 to −0.11) |

**Sampled play:**

| | Update 20 | Update 40 | Update 60 | Mean over the three |
|---|---|---|---|---|
| at 2e-5 | +0.53 (−0.22 to +1.30) | −0.47 (−1.10 to +0.17) | 0.00 (−0.60 to +0.58) | +0.02 (−0.34 to +0.41) |
| at 1e-4 | −0.51 (−1.26 to +0.25) | −0.48 (−1.10 to +0.14) | −1.10 (−1.69 to −0.54) | −0.69 (−1.05 to −0.34) |
| average of the two (main effect) | +0.01 (−0.52 to +0.59) | −0.47 (−0.93 to −0.02) | −0.55 (−0.96 to −0.17) | −0.33 (−0.60 to −0.08) |

What this shows:
- **At update 60, c = 0.05 is ahead in both modes, by about 0.55 moves on average.** In greedy
  play the two learning rates agree closely (−0.56 and −0.55; their difference, the interaction,
  is +0.01).
- **At each learning rate, the effect is steady in one mode only.** At 2e-5 it grows in greedy
  play (−0.22, −0.47, −0.56) and is absent in sampled play. At 1e-4 it is steady in sampled play
  (−0.51, −0.48, −1.10) and swings in greedy play (+1.03, −0.99, −0.55), because both 1e-4 runs
  swung, at different points.
- **In greedy play at update 60, the effect is in won games.** On the 197 games both settings
  won, c = 0.05 took 0.57 fewer moves at 2e-5 (−0.95 to −0.23) and 0.53 fewer at 1e-4 (−0.99 to
  −0.08). Losses are 1 to 3 in every run by then, so they contribute almost nothing.

### 2. The effect of the learning rate

The difference in M, 1e-4 minus 2e-5, at the same c.

| | Greedy, update 20 / 40 / 60 | Greedy, mean | Sampled, update 20 / 40 / 60 | Sampled, mean |
|---|---|---|---|---|
| at c = 0.01 | +0.16 / +1.22 / +0.24 | +0.54 (+0.22 to +0.87) | +0.33 / −0.63 / +0.34 | +0.02 (−0.41 to +0.41) |
| at c = 0.05 | +1.41 / +0.70 / +0.25 | +0.79 (+0.45 to +1.11) | −0.71 / −0.64 / −0.76 | −0.70 (−1.06 to −0.33) |

The intervals of each point are in the script's output. What this shows:
- **In greedy play, 1e-4 is never better than 2e-5,** and is worse by 0.7 to 1.4 moves at one
  or two points in each pair. By update 60 the gap has closed to about 0.25, within noise.
- **In sampled play, 1e-4 helps only at c = 0.05,** by about 0.7 moves at every point. At
  c = 0.01 it does not.
- **The policy moves further at 1e-4:** KL of 0.010 to 0.023 per window, against 0.0025 to 0.0082
  at 2e-5.

### 3. What changed in play

**Greedy play's endgame, at update 0 and at update 60:**

| | Losses | Guesses with 2+ left before move 20 | Loops that end in such a guess on move 20 | Wins of 15+ moves that end resolved | Moves of the other wins |
|---|---|---|---|---|---|
| Update 0 (every run) | 9 | 12 | 12 | 4 | 7.39 |
| c0.01_lr2e-5 at 60 | 3 | 0 | 10 | 17 | 7.21 |
| c0.01_lr1e-4 at 60 | 2 | 1 | 7 | 13 | 7.78 |
| c0.05_lr2e-5 at 60 | 3 | 0 | 9 | 10 | 7.06 |
| c0.05_lr1e-4 at 60 | 1 | 0 | 3 | 24 | 7.02 |

A *loop* here is a run of questions with 2 (or 3) candidates left that rule nothing out. A loop
that reaches move 20 ends in a coin-flip guess; one that ends resolved asked a separating question
first, and then won.

**Wasted questions with 2 left, change from update 0 to update 60:**

| | Greedy | Sampled | Share of questions with 2 left that rule nothing out (sampled) |
|---|---|---|---|
| c0.01_lr2e-5 | +0.14 (−0.12 to +0.38) | +0.29 (−0.16 to +0.72) | 72% to 74% |
| c0.01_lr1e-4 | +0.33 (−0.05 to +0.71) | +0.55 (+0.08 to +1.05) | 72% to 75% |
| c0.05_lr2e-5 | +0.07 (−0.22 to +0.37) | +0.59 (+0.14 to +1.04) | 72% to 75% |
| c0.05_lr1e-4 | +0.25 (−0.11 to +0.60) | −0.02 (−0.51 to +0.43) | 72% to 69% |

What this shows:
- **Every setting learned the same first lesson: do not guess before the last two candidates are
  separated.** Guesses made early with 2 or more left fell from 12 games to 0 or 1, and greedy
  losses from 9 to 1–3. Sampled losses fell too, from 18 to between 2 and 11.
- **No setting cut wasted questions with 2 left,** in either mode. About three in four questions
  asked with 2 left still rule nothing out.
- **Loops did not go away; how they end changed.** Long wins that end resolved rose from 4 to
  between 10 and 24. Only at c = 0.05 and 2e-5 did long games (15 moves or more) not become
  more common: 19 of 200 at update 0 and at update 60, against 21 to 27 in the other settings.
  At c = 0.05 and 1e-4, almost every loop now ends with a separating question (24, against 3
  coin flips), and the wins outside loops are the shortest (7.02 moves).
- **The training games did not get shorter in any run:** 8.5 to 9.0 moves per game in each third
  of training, the same games in the same order in every run.

### 4. How strong the evidence is

**For a real effect of c:**
- It appears at update 60 at both learning rates, in two independent training runs at each c,
  and by about the same amount in greedy play.
- At 2e-5 in greedy play it holds at two points in a row and grows (−0.47, then −0.56).
- Averaged over all three points, the main effect is below 0 in both modes (greedy −0.29,
  sampled −0.33).

**For caution:**
- One training seed per setting. The card wrote, before any run, that differences between
  settings smaller than about 0.5 moves cannot be told from noise; the effect is about 0.55.
- At each learning rate it shows steadily in one mode only, and no single setting improved in
  both greedy and sampled play.
- A third of c0.05_lr2e-5's fall rests on four games; without them the fall is −0.49 (−0.88 to
  −0.10).
- At 2e-5 a chance dip of −0.50 has happened before (E6's second iteration, at update 18; gone by
  update 36).
- The mechanism the probe was built on, fewer wasted questions with 2 left, did not appear.
- Everything in this section was chosen after the data.

## Findings

1. **By the pre-registered rule, only c = 0.05 at 2e-5 learns,** and the card's table names
   re-pricing as the lever. (Observed.)
2. **c = 0.05 plays in about 0.55 fewer moves than c = 0.01 at update 60,** averaged over the two
   learning rates, in greedy and in sampled play alike. (Observed, after the data; one seed per
   setting.)
3. **Where the effect of c shows depends on the learning rate:** in greedy play at 2e-5, in
   sampled play at 1e-4. (Observed.)
4. **1e-4 makes greedy play unstable** and moves the policy further (1.2 to 6 times the KL per
   window of 20 updates); it helps sampled play only at c = 0.05. E12 gives no support for
   1e-4. (Observed.)
5. **Every setting learns to resolve before guessing; none cuts wasted questions with 2 left.**
   (Observed.)
6. **A reading of 5** (an interpretation): with 2 candidates left and moves to spare, not
   guessing yet is worth at least 0.5 in arm B's reward (the card's exploit check), while a
   wasted question costs c. At
   c = 0.01 one avoided coin flip is worth 50 wasted questions, and at c = 0.05 it is still worth
   10. So at both prices the update mostly pays for avoiding coin flips. What c = 0.05 adds
   shows in the length of won games: the policy's top choice cut some long loops at 2e-5, and at
   1e-4 sampled wins did not get longer as they did at c = 0.01.
7. **Overall** (an interpretation): the evidence is enough to choose re-pricing as the
   direction, and not enough to freeze c = 0.05 as a setting without a second seed.

## What re-pricing would change

- **`reward.move_cost`** (owned by E2, frozen by E5). E2 chose c = 0.01 as "the smallest grid
  value at which the speed term varies more than the information term", on a grid that stops at
  0.04. Moving to 0.05 replaces that reason with E12's (trainability), so E2's rule for c
  changes, and its next record must say so. E2 re-runs its exploit checks at the new c for every
  arm. For arm B the card has already worked them out by hand.
- **The arms with a bonus (I, U, S).** At λ = 0.2 the bonus becomes 5 times smaller next to the
  move cost, so arm I would likely be even closer to arm B than today (cosine 0.9992 at
  c = 0.01; not measured at c = 0.05 and λ = 0.2). The choices:
  - keep λ = 0.2;
  - scale it with c, λ = 20c = 1.0, which keeps today's ratio of bonus to move cost. That sits
    just inside the bound that keeps every win above every loss, λ < 1 + c = 1.05. At the start,
    E10's third run measured a distinct share of 0.0136 between arms I and B at c = 0.05 and
    λ = 1;
  - another bonus form: question quality, or a penalty on wasted questions. These separated from
    arm B in every fold at today's base (E10's fourth run).

  This is the separation question, a decision of its own. It has to come before E2 re-runs,
  because E2 checks each arm's exploits at its weights. It can be screened first on a CPU, as a
  new E10 run at c = 0.05, from the saved gradients.
- **Arm T** (success only) does not change.
- **β.** At c = 0.05 the reward spreads wider, so β = 0.04 holds the policy back relatively less.
  E4's KL rule re-runs at the new c anyway.
- **The learning rate** stays at 2e-5. E4 owns it, and E12 gives no support for 1e-4.
- **H1 and H2** keep their wording and their measure, M. What changes is the baseline reward that
  arm B, and every arm built on it, trains on.
- **Re-runs, by the decision tree** (`notebooks/experiments/README.md`): E2, then E4, E5, E6 and E8,
  then the main runs. E10's and E11's screens at c = 0.01 become history.

## Options

| Option | What happens next | For | Against |
|---|---|---|---|
| **A. Adopt c = 0.05 now** | E2 (exploit checks, the arms' weights), then E4, E5, E6 and E8 | Follows the card's table directly. E8's seeds come in the chain anyway | The chain's GPU time (E4 about 1 h, E5 about 1.5 h, E6 a full learning curve, E8 about 1.5 h) rests on one pair of runs. A seed artifact would show only at E6 or E8 |
| **B. Confirm, then adopt** (recommended) | E12 runs c0.05_lr2e-5 and the control at a second training seed (a small change to E12: a seed setting; about 4 T4-hours). Adopt if c0.05_lr2e-5 learns again and stays below the control | Cheap next to the chain. Gives the effect of c a second independent pair, at the learning rate the re-runs would use | 4 T4-hours. Two seeds still do not measure how much seeds vary; that stays E8's job |
| **C. Do not re-price** | The table's "no setting learns" path: a design review (a tighter move limit, another start) | — | Goes against the pre-registered table, and sets aside an effect seen in both modes |

A cheaper form of B runs only c0.05_lr2e-5 at the second seed (about 2 T4-hours). The reading
rule measures each run against its own update 0, which is the same at every seed, so that run
alone tests whether "learns" repeats. It would not give the effect of c a second pair.

**Recommendation: B, with 2e-5,** and in parallel the decision on arm I's bonus at c = 0.05,
screened first on a CPU in E10. If c0.05_lr2e-5 learns again at the second seed, adopt c = 0.05
and start the chain at E2. If it does not, the positive evidence is one seed of two, and the
team weighs the design review.

If B is chosen, its predictions and reading rule go into E12's card before it runs, as for the
first four runs. A proposal for them: c0.05_lr2e-5 learns by Eq. E12.3; the control does not;
and at update 60 c0.05_lr2e-5's greedy M is below the control's, with the paired interval
below 0.

## The decision (filled in on 2026-12-18, from the main-run decision)

- **Re-price?** (A, B or C above, or another choice): yes, by another route than A or B. The main run,
  E15, uses the new price directly (`docs/decision-2026-12-17-main-run.md`). Option B's
  confirmation came in part from E13, which trained arm B at c = 0.05 and 2e-5 at two more seeds;
  the control was not repeated. Option A's chain (E2, E4, E5, E6 and E8) was not re-run.
- **c, if re-priced:** 0.05, for E13, E14's test and E15. `shared.json` keeps 0.01, the pilots' value.
- **Learning rate:** 2e-5.
- **Arm I's bonus at the new c** (λ, or another form): the abstract's bonus at λ = 1 (δ = 0.95),
  credited per move by M4 in E15 and per game in E14.
- **Decided by, and when:** the team, on 2026-12-17.
- **E2's exploit checks at the new price** were made in the later notebooks, not by running E2 again:
  every win beats every loss (E12's card for arm B; E13 and E15 in code, for the arms with a bonus
  at λ = 1 too), and guessing early does not pay (for arm B).

## Costs and caveats

- **60 updates are 40% of a main run.** A setting that learns slowly, or one that would undo its
  gain later, may not show it here.
- **One seed per setting,** and intervals over dev games only (above).
- **The comparison of the runs was not pre-registered.** The card only said that the central
  history would compare them.
- **Greedy and sampled play disagree.** Greedy play is the pre-registered measure, and the main
  runs evaluate greedily (`eval.decoding`). Sampled play, at one sampled game per dev game, is
  noisier.
- **E12 trained arm B only.** How arm I trains at c = 0.05 is untested.
- **The KL anchor.** At c = 0.05 the same β holds the policy back relatively less. E12 does not
  separate this from the re-pricing itself.
- **Two runs most likely started in a reused runtime** (the second and the fourth: `git_dirty`
  true). In both the likely cause is a data rebuild that rewrites one line of a tracked file, and
  in both the start reproduced the other runs' dev M and probe EIG exactly.

## Where it lives

- **Notebook:** `notebooks/experiments/E12_arm_b_learning_probe.ipynb`, at `16b1896` (the card, its
  predictions, its reading rule and its table).
- **Records:** `results/experiments/iteration-3-memory-and-curve/`, one folder per run, each with its
  `decision.md`, executed notebook and `post_run_check.py`:
  - `E12-20261216T065529Z-16b1896-pilot` (control; commit `898081f`);
  - `E12-20261216T090854Z-16b1896-pilot` (c0.01_lr1e-4; `e842945`);
  - `E12-20261216T194257Z-16b1896-pilot` (c0.05_lr2e-5; `8bb1a5e`);
  - `E12-20261216T215608Z-16b1896-pilot` (c0.05_lr1e-4; `d0e1d44`).
- **The joint analysis:**
  `results/experiments/iteration-3-memory-and-curve/E12-joint-analysis/joint_check.py`, with its
  output in `joint_check_output.txt`. It reads the four runs' zips from `egrpo-shared/E12/`,
  checked by sha256.
- **The central history:** `results/experiments/README.md`, iteration 3: the four runs' entries and
  "E12's four settings, compared".
- **Earlier decisions it builds on:** `docs/decision-2026-12-15-per-move-credit.md` (closed), and
  E10's third and fourth runs' records (`E10-20261216T024151Z-12802a7-pilot`,
  `E10-20261216T052915Z-8e08f69-pilot`).

## Note added after the draft (2026-12-17)
E13's stage 1 ran this setting again: arm B at c = 0.05 and 2e-5, at training seeds 1 and 2, and
a repeat of E12's third run at seed 0 (record:
`results/experiments/iteration-3-memory-and-curve/E13-17ab8db-818f76f0-pilot/`). These are the runs
of option B's cheaper form above, c0.05_lr2e-5 alone at more seeds. The control was not re-run.
None of this was pre-registered for this decision; the numbers come from E13's post-run checks
(`post_run_check.py` there, checks 2 and 3). The text above is unchanged.
- **At seed 1 the setting does not learn by Eq. E12.3; at seed 2 it does.** Greedy dev M changed
  by −0.31 at update 60 at seed 1 (−0.75 to +0.13 over dev games) and by −0.615 at seed 2 (−1.01
  to −0.24). The repeat at seed 0 changed it by −0.75 (E12's run: −0.74), by a different path.
- **Over the four runs at this setting,** 3 of 4 learn, and the mean change at update 60 is
  −0.60 (95% t interval over runs −0.93 to −0.28). Two of the runs share their start, first
  update and game order, so the interval is somewhat too narrow.
- **Arm I at the same c and learning rate,** with λ = 1 (E13's cell I_game), changed greedy dev M
  by −0.76, −0.755 and +0.035 at seeds 0, 1 and 2.
- **How much single runs vary.** Across seeds, one run's greedy dev M at update 60 varies with an
  sd of about 0.36 moves (E13's partway check, pooled over the two arms). The difference between
  two single runs then varies with an sd of about 0.51. "The four runs together" compares single
  runs, so the effect of c there (about −0.56) is about one such sd. The control at c = 0.01
  still has one run, so the effect of c has no interval over runs.

## Note added after E15 (2026-12-18)
E15, the main run, trained arm B at c = 0.05 and 2e-5 four more times (seeds 40 to 43), with M4
credit instead of per-game credit (record:
`results/experiments/iteration-3-memory-and-curve/E15-f8c706a-d29714d5-main/`). This decision stays
open; marking it decided is left to the final round of documents. The text above is unchanged.
- **On the dev games, 2 of the 4 runs learn by Eq. E12.3's bar of 0.5:** greedy dev M changed by
  −0.885, −0.42, +0.02 and −0.745 at update 60, a mean of −0.51 (95% t interval over runs −1.15
  to +0.13).
- **On the 500 test games, every run improved on the start's 8.98:** to 8.07, 8.25, 8.33 and
  8.35. Games whose outcome flipped give about half of the fall (36% to 70% by run): each run
  turned 22 to 27 of the start's 30 losses into wins, and lost 0 to 14 games the start had won.
  The rest comes from games whose outcome did not change, mostly shorter won games.
- Credit differs from E12's and E13's runs, so these are not more draws of the same setting. Taken
  with them, c = 0.05 at 2e-5 lowers M on average in every form trained so far, by amounts that
  vary from run to run.

## Note added after E14 (2026-12-18)

E14 adds evidence for option B (c = 0.05 at 2e-5) at more seeds, with per-game credit (record
`results/experiments/iteration-3-memory-and-curve/E14-c43aa2b-f21c0a69-pilot/`; search findings
`docs/findings-2026-12-18-e14-search.md`). This decision stays open; marking it decided is left to
the final round of documents. The text above is unchanged.
- **The search did not find a better price.** 17 runs of arm B over c from 0.02 to 0.20, with the
  learning rate, β and the temperature, found no setting that its model judged better than c = 0.05
  at 2e-5: a 39% chance, where 80% was needed.
- **At c = 0.05 and 2e-5, ten more arm B runs** (E14's own code and seeds; 4 on T4s, 6 on an L4):
  on the 500 test games, M fell by 0.50 from the start's 8.98 (95% t interval over runs −0.69 to
  −0.31). On the dev games the fall is less clear (−0.20, −0.47 to +0.06), and 2 of the 10 runs
  pass Eq. E12.3's bar. With E12's and E13's runs, 5 of 14 arm B runs at this setting pass it.

## Note added in the final audit (2026-12-18)

- The note above gives E14's interval for arm B on the dev games as −0.47 to +0.06. Unrounded it is
  −0.4645 to +0.0605, so it rounds to −0.46. Nothing else changes.
- The two notes above say that this decision stays open. It was marked as decided on 2026-12-18.
