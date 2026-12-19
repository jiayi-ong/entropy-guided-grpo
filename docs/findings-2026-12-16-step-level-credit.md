# Findings: per-move credit, revisited with the policy's own state values (2026-12-16)

## Why this report exists

On 2026-12-15 the per-move credit screen closed
(`docs/decision-2026-12-15-per-move-credit.md`). Neither method it tested, M1 (a baseline per
move number) nor M2 (anchor states, GiGPO), raised the learning signal ρ₈. Neither made arm I's
update differ from arm B's. So every arm kept per-game credit: one advantage for the whole game,
the same on every move.

The question behind per-move credit is still open. In this game the worth of a question
depends on what was asked before. With 2 candidates left, one question decides the game and
most others rule nothing out. Per-game credit cannot tell those moves apart.

This report revisits that direction. It asks three things:
1. Was the screen's verdict too strict?
2. How can a step-level reference be built reliably?
3. Can mixed game outcomes (a win and a loss in the same group) be made more common, in a way
   that helps the information bonus?

It uses only records that already exist: the run records and E4's saved play table. Its numbers
are **estimates from summary tables, not measurements**. The screens that measure them are E10's
fifth run (CPU) and E11's fourth run (T4), described at the end.

## Summary

- **The verdict covers M1 and M2 as built, not per-move credit in general.** The decision record
  says so itself ("Costs and caveats"). Three choices in how they were built made a pass unlikely
  whatever per-move credit can do:
  1. Both gave each move its whole *reward-to-go*: the rewards from that move to the end of the
     game. So every move's credit still carried the game's outcome (+1 for a win, −0.21 for a
     loss).
  2. M2 adds its step term *on top of* the full per-game advantage, as GiGPO does. Its update
     had a cosine of 0.98 with per-game credit (E11's second run).
  3. The bar asked for a signal gain and a separation of arms I and B together, at λ = 0.2.
- **The signal per-move credit should find is large at this start.** In E4's 512 sampled games
  (iteration 3):
  - 71% of games reach 2 candidates left;
  - there, 74.5% of questions rule nothing out;
  - 38 of the 42 losses are guesses made with 2 left, which win only 43% of the time.

  So, under the start's own play, a state with 2 left is worth about 0.85 and a state with 1
  left about 0.99. The question that tells the last two apart is worth about **+0.13**, and a
  wasted question about **−0.01**. That is about thirteen times the move cost.
- **A reference that sees this: M4, the policy's own state values.** A move's credit is its
  reward plus the change in the value of the state:
  A_t = r_t + V(k_{t+1}) − V(k_t). Here k is the number of candidates left, and V(k) is the
  policy's mean reward-to-go from states with k left, pooled over many games. The game's later
  luck no longer enters a move's credit.
- **The greedy controller's values (method 3 in the decision record) would miss it.** The
  controller never gambles, so to it a state with 2 left is worth 0.98 and one with 1 left 0.99.
  The deciding question would get exactly 0, and a wasted one −0.01. The reference must describe
  the policy's own play.
- **For arm I there is a choice, and it matters for H1.**
  - (a) If arm I uses its own values, which include bonus still to come, the bonus mostly
    cancels out. This is the same reason M2 did not separate the arms.
  - (b) If every arm uses the task value (arm B's reward), arm I's credit is arm B's plus the
    bonus earned on that move. The bonus then acts on the question that earned it. But arm I
    then optimizes something slightly different, and H1 would have to say so.
- **Mixed outcomes.** Under M4, groups whose games all won carry signal too, so mixed groups
  matter less for the signal. For the bonus, the useful kind of loss is one where the information
  gathered and the outcome come apart. A move budget does that: a loss becomes a game that ran
  out of moves, and lost games then differ in how close they got. E10's fifth run checks this
  cheaply.

## 1. Was the verdict too strict?

**What the screen showed, and how firm it is.** E11's second run measured ρ₈ (how far two
independent updates of 8 groups agree) under each method. It compared each method with per-game
credit on the same samples:

| T | Per-game | Gain of M1 (95% interval) | Gain of M2 (95% interval) |
|---|---|---|---|
| 1.0 | 0.125 | −0.002 (−0.059 to +0.054) | −0.026 (−0.083 to +0.031) |
| 1.3 | 0.071 | +0.012 (−0.027 to +0.051) | +0.006 (−0.015 to +0.027) |

The gains are paired, so their intervals are narrow. This is fairly firm evidence that **M1 and
M2, as built**, do not raise ρ₈ by more than about 0.05. That part of the verdict stands.

**What the screen did not test.** The decision record lists them: method 3, a discount on the
reward-to-go, larger groups and a larger λ. This report adds the most direct one: a reference
that uses the policy's own value of the *next* state, instead of the rest of the game.

**Why M1 and M2 could hardly pass.**
1. *The outcome stayed in every move's credit.* Take a question that rules nothing out, asked
   with 2 left. Its reward-to-go is about +0.97 if the game later asked the deciding question,
   and about −0.12 if it later guessed wrong. So its credit swings by more than 1 on luck that
   comes after it. The move's own effect, −0.01, is lost in that swing. E10's second run proposed
   this explanation; it was not measured.
2. *M2 adds the step term to the per-game advantage.* With ω = 1, the per-game part is kept
   whole. E11's second run found the whole update turned by only 3–4% at T = 1.0.
3. *The bar joined two questions.* "Does it give a cleaner signal?" and "does it separate arm I
   from arm B?" are different questions. A method that passed the first but not the second
   would still have been set aside. The joint bar has a reason: H1 needs both. But it means
   the record cannot say which half failed for which reason. Both halves failed for M1 and M2, so
   the outcome would have been the same here.

**Reading.** The verdict was right about M1 and M2, and their failure is informative: credit
that carries the outcome cannot single out the deciding move. It does not rule out per-move
credit that leaves the outcome out.

## 2. What per-move credit should find at this start

E4's iteration-3 run sampled 8 games for each of 64 training games at T = 1.0 (512 games). Its
play table (`results/experiments/iteration-3-memory-and-curve/E4-20261214T025334Z-82bfe64-pilot/`,
`play_by_candidates_left.csv` and `play_summary.json`):

| Candidates left | Questions | Share that rule nothing out | Guesses | Guess win rate |
|---|---|---|---|---|
| 1 | 3 | 1.00 | 439 | 1.00 |
| 2 | 1,157 | 0.745 | 67 | 0.433 |
| 3 | 599 | 0.561 | 4 | 0.50 |
| 4–7 | 1,057 | 0.302 | 0 | — |
| 8+ | 1,028 | 0.049 | 0 | — |

Of the 512 games, 470 ended with a correct guess, 40 with a wrong guess, and 2 ran out of moves.

**From this table** (arithmetic, so each step can be checked):
- A game leaves "2 left" exactly once: by a question that tells the two apart, or by a guess.
  So about 1,157 × (1 − 0.745) = 295 questions told the two apart, and 67 games guessed. About
  362 games reached 2 left: **71%**.
- Wrong guesses with 2 left: 67 × (1 − 0.433) = **38**, of the 42 losses. So almost every loss
  is a gamble with 2 left.
- Of the games that reached 2 left, 38 / 362 = **10.5%** were lost.
- **V(2)**, the mean reward-to-go of moves made with 2 left, under arm B (+1 for a win, −0.01
  per move, a loss counted as 21 moves). A winning game has about 3 moves left from there, so a
  reward-to-go of about 0.97. A lost game's reward-to-go from move t is −0.01 × (22 − t), about
  −0.12 near move 10. If winning and losing games spend about as many moves at 2 left:
  V(2) ≈ 0.895 × 0.97 + 0.105 × (−0.12) ≈ **0.85**.
- **V(1)** ≈ 1 − 0.01 = **0.99**: a guess with one candidate left always wins.

**What each move with 2 left is worth to this policy** (arm B, credit = r + V(after) − V(before)):

| Move made with 2 left | Reward r | V after | V before | Credit |
|---|---|---|---|---|
| A question that tells the two apart | −0.01 | 0.99 | 0.85 | **+0.13** |
| A question that rules nothing out | −0.01 | 0.85 | 0.85 | **−0.01** |
| A guess that is right | +0.99 | 0 (game over) | 0.85 | **+0.14** |
| A guess that is wrong | about −0.12 | 0 (game over) | 0.85 | **about −0.97** |

On average a guess with 2 left is worth 0.433 × 0.14 + 0.567 × (−0.97) ≈ **−0.49**.

**These worths are already in today's update, on average.** It is a standard result of policy
gradients: subtracting a reference that depends only on the state, not on the move chosen,
leaves the average update unchanged; it changes only the noise. So per-game credit already
pushes the deciding question up by about 0.13 *on average*. In any single game, though, that
push is buried under swings of about ±1 from how the game ended. Per-move credit does not
invent this signal; it takes the outcome's noise off it. Whether that raises ρ₈ is what the
GPU screen measures.

**The main assumption.** The estimate assumes that winning and losing games spend about as many
moves with 2 left. If gambling games guess sooner, losses weigh less in V(2), and V(2) is higher.
Then the gap to V(1) is smaller. E10's fifth run measures V(2) directly.

## 3. M4: credit from the policy's own state values

**The state.** With the candidate hint, the model sees the set of candidates still possible. Its
size, k, is a short summary of where the game stands. It ranges from 16 down to 1.

**The value table.** V(k) is the mean reward-to-go over all moves the policy made with k left.
It is pooled over every sample of every game, not only over the 4 games of one group as M2 did.
This gives hundreds of moves for each common k, so V is stable.

**The credit (Eq. M4).**

A_t = r_t + V(k_{t+1}) − V(k_t), with V = 0 after the game's last move.

In words: did this move leave the policy better or worse off than it usually is at this point?

**Its properties.**
- *Each game's total is unchanged.* The credits add up to the game's return minus V(k_1), its
  starting value. Only the split over the moves is new.
- *It needs no group mean.* A move's credit depends only on the state before and after it.
- *A question that rules nothing out gets exactly its move cost,* −c, because it leaves k
  unchanged.
- *Its only bias is V's error.* With the true values of the policy, the average update equals
  the policy gradient. With estimated values, it is off by the estimation error. This is the
  one-step case of generalized advantage estimation (Schulman et al., 2016).

**How V is estimated reliably.**
- *Leave one game out.* The V used to score a game is pooled over every *other* game, so a move's
  own result never enters its own reference.
- *Fail, don't merge.* If a visited k has no value, the code stops, instead of silently merging
  it with a neighbour.
- *Check its stability.* E10's fifth run reports V(k) separately for each saved draw of samples,
  and a jackknife standard error over games.
- *In training (not built yet),* V would be a running average over recent updates. As the
  policy stops gambling, V(2) rises toward 0.99 and the push on the deciding question fades,
  exactly as the mistake disappears.

**Why k, and not the exact set of candidates or the moves left.** Two states with the same k can
differ: some pairs of animals are split by many questions, some by few. The 20-move cap almost
never binds (2 of 512 games ran out of moves), so the moves left add little. Grouping by k is
the simplest table that is still stable. A finer table is a later option.

**Why not the greedy controller's values (method 3).** The decision record proposed subtracting
the exact value of each state under the greedy controller. The controller always asks a
deciding question with 2 left and never gambles. Under arm B:
- V_greedy(2) = 1 − 2c = 0.98 (one question, then a sure guess);
- V_greedy(1) = 1 − c = 0.99.

So the deciding question gets −0.01 + 0.99 − 0.98 = **0**, and a wasted question gets **−0.01**,
the same as arm B's move cost today. The +0.13 comes entirely from the policy's own risk of
gambling, which the controller does not have. So method 3 is not implemented. Its numbers
follow from this arithmetic.

## 4. Arm I: two ways to use the values

Arm I's reward adds, on move t, a bonus of λ·δ^(t−1)·ΔH_t/H0. Here ΔH_t is the bits the move's
answer ruled out, and H0 = 4 bits for 16 candidates. With λ = 0.2, a question that halves the
candidates earns up to 0.05.

**(a) `sv_own`: arm I uses its own values,** V_I(k), which include bonus still to come. The bonus
then mostly cancels. Example: a first question that halves 16 candidates to 8 earns 0.05. But
from 8 left there is one bit less to gather than from 16, so V_I(8) holds about 0.05 less bonus
still to come than V_I(16). The two nearly cancel.
- This follows from reward-shaping theory (Ng et al., 1999; the literature review's [26]).
  Arm U's bonus is *potential-based*: summed over a game, it depends only on the first and last
  states. Such a bonus is exactly the kind that a value-based reference absorbs.
- Arm I differs from U only by its discount, and in lost games, which gather less information.
- This is also a likely reason why M2 did not separate the arms.

**(b) `sv_task`: every arm uses the task value V_B(k),** arm B's reward, computed on that arm's own
games. Then arm I's credit is arm B's credit plus the bonus earned on that move. The bonus acts
directly on the question that earned it. Where it differs from B:
- *Early and middle moves:* under B, a question that halves 16 to 8 gets about 0 to +0.01, the
  value of one move saved. Under I it gets about +0.05 more.
- *With 2 left:* the bonus and the task value agree (both favour the deciding question), so
  little separation comes from there.

**What (b) changes.** Arm I would no longer count bonus it will earn later. The bonus would become
a per-move nudge toward informative questions, on top of the task's value. The arms would still
differ only in their reward, under one shared credit rule. But what arm I optimizes would change,
and H1 would have to state it. This is a team decision. The screens measure both versions, so the
decision can rest on data.

## 5. Inducing mixed outcomes

**Why mixed groups mattered so far.** Under per-game credit, groups whose games all won differ
only by a move cost of 0.01 per move. So almost all the signal sat in the 19–24% of groups that
held a loss. They carried 99.4% of the squared gradient in E4's check.

**Under M4 this changes.** A group whose games all won still has deciding questions (+0.13) and
wasted ones (−0.01), so it carries signal. Mixed groups matter less for the *signal*.

**For the information bonus, what matters is which kind of loss.** At the hint start, losses
are gambles with 2 left. Their games gathered about as much information as the wins, so the
bonus repeats the outcome. The arm-separation report found the opposite at the pre-hint start:
there, losses differed in how much they had gathered, and the bonus had ten times the share
(distinct share 0.0165 against 0.0016). So the useful lever is one that creates losses that
differ in information gathered.

**The levers, from most to least relevant to the bonus.**
1. **A move budget.** Give some training games fewer than 20 moves; the prompt already says
   "You have N moves" and "Moves remaining: k". A game that wastes questions then runs out of
   moves. Lost games then differ in how close they got: 1 bit short, or 3. The bonus can tell
   those apart, and arm B cannot. Evaluation stays at 20 moves, and the abstract already reports
   success at 5, 8 and 12 moves.
   - *Cost:* the warm start has only seen 20-move games, and a game's loss would cost K + 1
     moves instead of 21 (E2's checks).
   - *Cheap check:* E10's fifth run cuts the saved games at K moves and recounts mixed groups and
     the separation. The model played them believing it had 20 moves, so this is only a first
     look.
2. **32-candidate games.** The data already holds 2,000 training, 200 dev and 500 test games
   with 32 candidates. The abstract allows 16 or 32, and its fallback says "if reward variation
   vanishes, adjust difficulty". The decision tree already names 32 candidates
   (`notebooks/experiments/README.md`, "What to do when a notebook finds a problem").
   - *Cost:* longer prompts (E1's memory check), and a warm start trained on 16-candidate games.
3. **Branching at decisive states.** Play several continuations from the same state with 2 left.
   This gives mixed outcomes exactly at the decision that matters, and an exact-state reference
   (VinePPO, the literature review's [15]).
   - *Cost:* new rollout code.
4. **A hotter sampler.** Already screened: T = 1.3 doubled the share of mixed groups, but its gain
   in ρ₈ did not replicate (E11's second run).

## 6. What the screens will test

**E10's fifth run (CPU, the three saved E11 draws at T = 1.0).**
- V_B(k) and V_I(k), per draw, with a jackknife standard error over games.
- The credit of each kind of move with 2 left (deciding question, wasted question, guess) under
  per-game credit, M2, M4, and M4 without the next state's value (reward-to-go − V(k_t)). The
  last one isolates what using the next state's value adds.
- The distinct share of arms I and B under `sv_own` and `sv_task`.
- The move-budget check at K = 6, 8, 10, 12 and 20.
- Predictions are committed in E10's question card before the run.

**E11's fourth run (T4, a new draw of 48 games at T = 1.0).**
- Real gradients for M4 (`sv_own` and `sv_task`), with ρ₈ compared with per-game credit on the
  same samples.
- The bar is read in two halves, each on its own:
  - **signal:** the paired ρ₈ gain has a 95% interval above 0, for arm B and for arm I under
    `sv_task`;
  - **separation:** the distinct share of arms I and B under `sv_task` is at least 0.01.
- Reading:
  - both halves pass: the trainer change and the restated arm I go to the team;
  - only the signal passes: per-move credit is justified for learning in every arm, and
    separation stays a question of the reward's form (E10's fourth run);
  - neither passes: M4 is set aside, with the measured reason.

## Limits

- **Estimates, not measurements.** The values in sections 2 to 4 come from E4's summary table,
  with stated assumptions. The screens measure them.
- **The start only.** Everything is at the warm start. In training, V must follow the policy.
- **k is a coarse state.** States with the same k can have different values.
- **The values come from the same 48 games** (plus 48 more in draw 3), from other samples. In
  training they would come from earlier updates on other games, so the screen is slightly
  optimistic.
- **The move-budget check is a counterfactual.** The model played believing it had 20 moves.

## References

- Ng, A. Y., Harada, D., and Russell, S. (1999). Policy invariance under reward
  transformations: theory and application to reward shaping. ICML 1999. (The literature
  review's [26].)
- Schulman, J., Moritz, P., Levine, S., Jordan, M., and Abbeel, P. (2016). High-dimensional
  continuous control using generalized advantage estimation. ICLR 2016.
- Feng, L., Xue, Z., Liu, T., and An, B. (2025). Group-in-Group Policy Optimization for LLM
  agent training (GiGPO). NeurIPS 2025. (The literature review's [11].)
- Kazemnejad, A., Aghajohari, M., Portelance, E., Sordoni, A., Reddy, S., Courville, A., and
  Le Roux, N. (2025). VinePPO: refining credit assignment in RL training of LLMs. ICML 2025.
  (The literature review's [15].)
- `docs/decision-2026-12-15-per-move-credit.md`; `docs/findings-2026-12-13-arm-separation.md`;
  `results/experiments/README.md`, iteration 3.

## Update (2026-12-16, after E10's fifth run)

E10's fifth run (`results/experiments/iteration-3-memory-and-curve/E10-20261216T083601Z-add056b-pilot/`)
measured M4 at the advantage level. One rule in section 3 was revisited after its data:
- **Then:** "Fail, don't merge." Every k has its own value, and a k with too few moves fails
  the run's gate.
- **Now:** a rare state joins the next smaller k. Going down from the largest k, a state whose
  left-out value rests on fewer than 30 moves for some game is pooled with the next smaller k,
  until every game passes (`pool_rare_states`). Only move counts are read, never values or
  outcomes. A visited k with no value at all still stops the code.
- **Why:** the fifth run's gate failed on 21 of 13,439 moves, made with 14 or 15 candidates
  left, states that are rare by chance. On its counts the rule pools 13, 14 and 15. The states
  with 1 and 2 left, where M4's signal lies, keep their own values.

The fifth run's other numbers, and the reading of them, are in its record. E10's sixth run
repeats it with the rule.


## Update (2026-12-16, after E11's fourth run)

E11's fourth run (`results/experiments/iteration-3-memory-and-curve/E11-20261216T180348Z-f818244-pilot/`)
measured M4 in real gradients at learning rate 0, on 48 games at T = 1.0, with new samples and
each game's values from E10's sixth run. Its bar was read in two halves, as section 6 proposed.
Neither half passed, so, by the rule committed before the run, M4 is set aside and every arm
keeps per-game credit. What it found, against this report's three questions:

- **The step-level reference works as predicted.** On the new samples, with 2 left, M4 gives a
  deciding question +0.165 and a move that leaves 2 −0.010, with almost no spread. Section 2
  estimated +0.13 and −0.01. Per-game credit gives the same moves +0.033 and −0.065, with
  spreads of 0.12 and 0.24.
- **The signal: M4 points the right way, but one draw cannot show it.** M4 about doubles ρ₈,
  from 0.063 to 0.127 for arm B (0.065 to 0.13 for arm I). The paired gain is +0.064 with a
  standard error of 0.052, so its 95% interval (about −0.04 to +0.17) contains 0. M1 and M2's
  gains had upper ends of at most about 0.05; M4's point gain lies above them, on another draw
  of the same games. About three times the games would be needed to show a gain of this size.
- **The separation: neither version of arm I separates the arms in real gradients.** Scored
  against arm B's values (`sv_task`), arm I's distinct share is 0.0039, against 0.083 from the
  advantages; against its own values, 0.0003. Arm I's update under `sv_task` is arm B's plus a
  bonus part, and that part is about five times smaller, relative to arm B's, in the gradients
  than in the advantages. The saved data does not say why (it holds one gradient per sample,
  not per move). So section 4's choice does not open a way to separate the arms at λ = 0.2.
- **A lesson for the screens.** Separation measured from advantages treats every token as its
  own direction. For per-move credit it overstated the real separation by a factor of 3 to 21
  here. Such advantage-level numbers are upper bounds; only gradients decide.

So, to the question this report began with: the verdict on M1 and M2 stands. Per-move credit
from the policy's own state values is the first per-move method whose measured effect on the
signal points upward, but it is not shown, and it does not separate arms I and B. Whether to
measure its signal with more games is a team decision (the run's record).

## Update (2026-12-18, after E15)

The team decision this report left open was taken on 2026-12-17: M4 became the credit rule of
every arm in the main run, E15 (`docs/decision-2026-12-17-step-level-credit.md`). E15
(`results/experiments/iteration-3-memory-and-curve/E15-f8c706a-d29714d5-main/`) trained arms B, I and U with M4 for 60 updates at c = 0.05, learning rate 2e-5 and
λ = 1. Against this report:
- **M4 trains stably.** Every gate passed in all ten runs, M4's own gates included.
- **In training, M4 did separate arms I and B.** The sentence above, "it does not separate arms I
  and B", holds at learning rate 0, where it was measured. After 60 updates arm I asked 0.88
  fewer questions per game than arm B and played the 500 test games in 0.89 fewer moves (95%
  interval 0.63 to 1.16). H1 is *supported*, just at its bar.
- **With per-game credit, the arms did not separate.** E14's ten pairs found arm B minus arm I
  −0.06 moves (−0.32 to +0.21) on the same test games (record `E14-c43aa2b-f21c0a69-pilot`, on
  `feat/hyperparameter-tuning`). Side by side, as a description and never pooled, this suggests
  that the bonus lowered M only when it was credited per move.
- **Why is not measured.** Under `sv_task` the bonus is not centred, so arms I and U got a larger
  push than arm B, as well as credit for information. E15 had no arm S, so it cannot tell the two
  apart.
- **M4's signal (ρ₈) was not measured again.** M4 was adopted by decision, so whether it raises
  ρ₈ is no longer needed for the main run's verdicts.

The text above is unchanged.
