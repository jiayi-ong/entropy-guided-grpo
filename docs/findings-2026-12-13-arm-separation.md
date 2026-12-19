# Findings: can arm I's update differ from arm B's at the hint start? (2026-12-13)

## Why this report exists

The main experiment compares arm I (success, move cost and a bonus for information gathered)
with arm B (success and move cost only). E4's iteration-3 run
(`E4-20261214T025334Z-82bfe64-pilot`) found that, on the same games, arm I's advantages have
a cosine of 0.9992 with arm B's. If the two arms make almost the same update, the main runs
cannot show a difference between them, whatever fixes the flat learning curve.

This report asks which design changes would give the bonus a real share of the update. It
uses only samples that earlier runs saved, on a CPU: no GPU, no training.

## Summary

- **At the current design, the bonus barely changes the update.** Only 0.16% of arm I's
  advantage, in squared size, cannot be reproduced by arm B's. Even if that part pushed the
  same way in every update, it would be at most about 11% as long as the update's consistent
  part.
- **Why: at the hint start, winning means having resolved all uncertainty.** 93.9% of won
  games resolve all of it, against 0.9% of lost games. So the information gathered mostly
  repeats the outcome. Among games with the same outcome, the discounted bonus differs only by
  *when* information arrived, which tracks the number of moves (correlation 0.65), the thing
  the move cost already rewards.
- **No change to arm I's settings fixes this cheaply.**
  - G = 8 changes nothing.
  - Raising the bonus weight λ helps slowly. Even λ = 2, a bonus up to twice the reward for
    winning, leaves 91% of arm I's advantage reproducible by arm B's.
  - Per-group scaling gives the bonus a larger share (4.9% at λ = 0.2), but has two costs.
    The update's agreement ρ₈ falls from 0.13 to 0.05, and arm I's update then leans *less*
    toward informative questions than arm B's, not more.
- **The pre-hint start was different.** There, information and outcome came apart, and the
  bonus had ten times the share (1.65%), because every lost game cost the same and only the
  bonus told lost games apart. That start was dropped for degenerate play, so it is a
  comparison, not a candidate.
- **Changing what the bonus measures does better.** This revisits the expected-information
  direction, which iteration 1 set aside after E2 found that the summed version could be
  farmed by asking more (section 7). A bonus for the *average* expected information per
  question, capped at the same 0.2, has about ten times arm I's distinct share (1.7%), and
  26% at a weight of 1, while every win still scores above every loss. It still needs E2's
  exploit checks.
- **The open question is the reward's design, not its settings.** At this start, arm I's
  bonus measures something success and speed already measure. The options, and what each
  would re-open, are at the end. They are team decisions.

## What was compared

**Samples.** E4 plays 8 samples of each of 200 held-out (dev) games from the warm start, at
temperature 1, and scores every sample under every arm. Two such sets exist, with the same
reward settings (λ = 0.2, δ = 0.95, move cost c = 0.01, 16 candidates):
- the **hint start**: iteration 2's E4 run, `E4-20261209T074737Z-163ad0f-pilot`, win rate
  0.929 (the current start);
- the **pre-hint start**: iteration 1's E4 run, `E4-20261207T162909Z-1471ce9-pilot`, win rate
  0.061 (the start used before the candidate hint was added).

**Arms.** All arms share the success term (1 for a win). B adds the move cost: c per move,
with every lost game counted as 21 moves. I adds the bonus
λ · Σₜ δ^(t−1) · (bits resolved at move t) / log₂(16), at most λ. U is I without the discount
(δ = 1). S is I with the bonus shuffled among a game's 8 samples, so it keeps the bonus's size
but not its link to the sample's play.

**Design variants.** Each combination of:
- the start (hint, pre-hint);
- the scaling of advantages: `none` (the current choice) or `group` (divide by the group's
  standard deviation);
- the group size G: 4 (current) or 8;
- the bonus weight λ: 0.2 (current), 0.5, 1 or 2. The stored bonus is exactly proportional
  to λ, so the returns at another λ are exact, not estimates.

**Measures.**
- **Distinct share** = 1 − cos²(A_I, A_B). A_I and A_B are the two arms' advantages on the
  same samples, and the cosine is taken over all samples. It is the part of arm I's advantage
  that arm B's cannot reproduce, as a share of its squared size. For a given batch the update
  is linear in the advantages, so this stands in for how differently the two arms would update
  on the same games. The same measure is reported for I against S.
- **EIG tilt** = the within-group correlation of A_I with each sample's mean question EIG
  (expected information gain per question, the feature E4 uses), minus the same for A_B.
  Positive means arm I's update leans more toward games with informative questions than arm
  B's does.
- **ρ₈ under group scaling.** E4's gradient check measured 64 group gradients under `none`.
  Per-group scaling divides all advantages of a group by the same number, so it divides that
  group's gradient by the same number. ρ₈ under group scaling is therefore an exact rescaling
  of the measured gradients, not a new measurement.

Intervals are 95% bootstrap intervals over games (2,000 resamples), except ρ₈, which uses a
jackknife over groups, as in E4.

## Results

### 1. At the current design, the bonus barely changes the update

Hint start, G = 4, no scaling, λ = 0.2:
- distinct share I vs B: **0.0016** [0.0013, 0.0021]; I vs S: 0.0044;
- EIG tilt I − B: **+0.017** [0.015, 0.020]. Arm B's advantages already correlate +0.173
  with mean question EIG (fewer moves means fewer wasted questions), and arm I's +0.190.

**How small is 0.0016?** E4 measured that an update's consistent part is 13% of its squared
size (ρ₈ = 0.13). Suppose, as the best case, the distinct part pointed the same way in every
update. Its consistent push would then be at most √(0.0016 / 0.13) ≈ 0.11 of the length of
the update's consistent push. So if learning is fixed, the bonus could steer at most about a
tenth of it, and likely much less: the small EIG tilt suggests that most of the distinct part
does not point one way. This refines E4's decision record, which said the arms would not
learn differently at all.

### 2. Why: at the hint start, winning means having resolved all uncertainty

| | Hint start | Pre-hint start |
|---|---|---|
| Won games that resolved all uncertainty | 93.9% | 25.5% |
| Lost games that resolved all uncertainty | 0.9% | 20.3% |
| Groups of 4 with one outcome | 80% (all won) | 79% (all lost) |

- **Hint start.** The undiscounted bonus (arm U) is the share of uncertainty resolved, and
  that is 1 for almost every win and less than 1 for almost every loss. So it repeats the
  outcome.
  - Arm I's discount makes the bonus differ among won games only by when the information
    arrived. Inside groups with one outcome, that correlates 0.65 with fewer moves, and its
    spread (standard deviation 0.0097) is less than half the move cost's (0.0253).
  - So among won games the bonus is a smaller, partly collinear copy of the move cost.
  - U against B has the same distinct share as I against B (0.0017), so the discount is not
    the cause.
- **Pre-hint start.** The policy often gathered all the information and then guessed wrong.
  Every lost game counts as 21 moves, so in all-lost groups arm B's returns tie and give no
  signal; only the bonus separates those games. That is where the bonus had its share.

### 3. Raising λ helps slowly

Hint start, G = 4, no scaling:

| λ | Largest bonus | Distinct share I vs B | Distinct share I vs S | EIG tilt I − B |
|---|---|---|---|---|
| 0.2 (current) | 0.2 | 0.0016 [0.0013, 0.0021] | 0.0044 | +0.017 [0.015, 0.020] |
| 0.5 | 0.5 | 0.0093 [0.0072, 0.0119] | 0.026 | +0.040 [0.034, 0.048] |
| 1 | 1 (= a win) | 0.031 [0.025, 0.041] | 0.094 | +0.073 [0.061, 0.086] |
| 2 | 2 | 0.090 [0.072, 0.114] | 0.287 | +0.120 [0.101, 0.141] |

The tilt toward informative questions grows with λ and stays positive. But even at λ = 2,
91% of arm I's advantage is reproducible by arm B's. A bonus as large as the reward for
winning also changes what the reward is about, and E2 and E5, which check the reward for
exploits, would need to run again.

### 4. Per-group scaling gives the bonus a share, but costs signal and points it the wrong way

Hint start, G = 4, group scaling:

| λ | Distinct share I vs B | Distinct share I vs S | EIG tilt I − B |
|---|---|---|---|
| 0.2 | 0.049 [0.035, 0.066] | 0.196 | −0.019 [−0.031, −0.009] |
| 0.5 | 0.132 [0.102, 0.164] | 0.513 | −0.048 [−0.067, −0.031] |
| 1 | 0.203 [0.162, 0.247] | 0.742 | −0.076 [−0.100, −0.055] |
| 2 | 0.264 [0.221, 0.311] | 0.865 | −0.099 [−0.127, −0.073] |

- Group scaling gives every group with a spread the same weight. So the all-won groups, where
  only the move cost and the bonus differ, now count as much as the groups with a loss. That
  is why the distinct share rises.
- **Cost 1: the update gets noisier.** The return spread inside all-won groups is small
  (median standard deviation 0.025, against 0.58 in groups with a loss). Scaling therefore
  enlarges their gradients about 23 times more than those of mixed groups, and those
  gradients barely agree with each other (E4: ρ₁ = 0.008). Rescaling E4's measured gradients:

  | Scaling | ρ₈ | B_noise (groups per update) | Share of squared gradient from mixed groups |
  |---|---|---|---|
  | none (as run) | 0.130 [−0.06, 0.32] | 53.5 | 0.994 |
  | group | 0.051 [−0.10, 0.20] | 147 | 0.52 |

- **Cost 2: the extra push does not favour informative questions.** Under group scaling,
  arm B's advantages correlate +0.616 with mean question EIG, and arm I's +0.597. So arm I's
  update leans slightly *less* toward informative questions than arm B's. The bonus's extra
  direction there is mostly about timing and lucky guesses, not question quality.
- This is the trade-off that E4's scaling rule settled for `none`.

### 5. G = 8 changes nothing

With no scaling, the distinct share at G = 8 is within 3% of its value at G = 4 at every λ
(0.0016 at λ = 0.2 for both; 0.031 at λ = 1 for both). With group scaling it is lower than at
G = 4 (0.034 against 0.049 at λ = 0.2).

### 6. The pre-hint start, for comparison

Pre-hint start, G = 4:
- no scaling, λ = 0.2: distinct share I vs B **0.0165** [0.0135, 0.0208], ten times the hint
  start's. EIG tilt I − B +0.038 [0.030, 0.048].
- no scaling, λ = 1: 0.293.
- group scaling, λ = 0.2: 0.791 [0.751, 0.832], with an EIG tilt of +0.205 [0.142, 0.268].

At this start, information and outcome were separate, so the bonus mattered. But the policy
ignored the answers when it guessed, which is why the candidate hint replaced this start.

### 7. Revisiting the expected-information direction: a bonus for average question quality (2026-12-14)

**Background.** The project's starter reward (`EIGReward`) paid a weight per bit of
*expected* information gain, summed over every question. In iteration 1, E2 found that asking
more could farm it. A losing game that keeps asking weak one-versus-rest questions collected a
bonus of 1.70 and beat every win by 0.70 (E2 `20261207T143225Z-a3aefb5-pilot`). Iteration 1
therefore set the expected-information direction aside, in favour of the current bounded bonus
for realized information. Section 2 shows that the realized bonus is what ties arm I to the
outcome at the hint start. This section revisits the expected-information direction with a
version that asking more cannot farm.

**The variant, Q.** Q = arm B's return + w × (the game's average expected information gain
per question).
- A question's expected gain is judged before its answer, from the candidates left. A
  question whose answer is already certain is worth 0.
- Questions are yes/no, so the average is at most 1 bit, and the bonus at most w.
- More questions never raise an average by themselves; only better questions do.

**Every win still beats every loss.** Under arm B, the lowest-scoring win (20 moves) scores
0.80, and every loss scores −0.21: a gap of 1.01. A bonus between 0 and w therefore keeps
every win above every loss whenever w is below 1.01. The same holds for arm I's bonus, which
is at most λ. All weights below satisfy this.

Hint start, G = 4, no scaling:

| Weight w (largest bonus) | Distinct share Q vs B | Arm I at λ = w (section 3) |
|---|---|---|
| 0.2 | 0.017 [0.013, 0.022] | 0.0016 |
| 0.5 | 0.090 [0.074, 0.112] | 0.0093 |
| 1 | 0.262 [0.221, 0.310] | 0.031 |

- **At the same cap, Q has about ten times arm I's distinct share.** Q at w = 0.5 matches
  arm I at λ = 2 (0.090), and arm I at λ = 2 no longer keeps every win above every loss.
- **Why.**
  - Q still tracks speed. Inside groups with one outcome, its bonus correlates 0.72 with
    fewer moves (arm I's: 0.65), because fewer moves usually means fewer wasted questions.
  - But it varies three times as much: standard deviation 0.030 at w = 0.2, against 0.0097
    for arm I's bonus and 0.025 for the move cost. So the part that speed does not explain is
    about three times arm I's.
  - Q also repeats the outcome less. In groups with a loss, it favours the wins by 0.016,
    against 0.033 for arm I's bonus.
- **Other measures.**
  - Against its own shuffled control (built like arm S), Q's distinct share is 0.034 at
    w = 0.2 (arm I against S: 0.0044).
  - Under group scaling, Q against B is 0.18 at w = 0.2 (arm I: 0.049). Group scaling's cost
    to ρ₈ was measured for arm I only.
- **Pre-hint start, for comparison.** Q against B is 0.012 at w = 0.2, close to arm I's
  0.0165. There, wins and losses asked equally good questions (on average 0.69 and 0.68
  bits per question), so Q added nothing over arm I.

**Not known yet.**
- **Exploits beyond the bound.** The bound only guarantees that a loss never beats a win.
  E2's checks would need to test, for example, one good question followed by an early guess,
  and skipping a needed but low-value question near the end.
- **Q's gradient agreement ρ₈.** Q's advantages differ from arm I's, so E4's measurement does
  not carry over.
- **Whether Q's push favours better play.** Q's EIG tilt is not reported: Q's bonus *is* mean
  question EIG, so the tilt would be high by construction.

## What this means

- **The flat curve and the arm comparison are separate problems.** Fixing the learning rate or
  the signal per update could make every arm learn. At the current design, it would leave the
  bonus at most about a tenth of the consistent push, best case.
- **E5's I − B difference** (−0.45 dev moves, one seed per arm) is more likely seed noise than
  an effect of the bonus. E5's record already lists seed noise as its first alternative
  explanation. E8 (seed variance) can test it.
- **At this start, arm I's bonus measures what success and speed already measure.** Its
  settings (λ, scaling, G) trade this off against signal or against the reward's meaning, and
  none gives the bonus a large share that also favours informative questions. Changing what
  the bonus measures does better (section 7).
- **Options.** Each is a team decision:
  - **The average-question-quality bonus (section 7),** the option this check supports.
    Before any GPU run, E2's exploit checks need to cover it. It changes `reward.*`, which E5
    froze, so the re-runs are E2, then E4, E5, E6 and E8 (README, decision tree). The summed
    expected-information reward stays ruled out (E2, iteration 1).
  - **A start or task where information and outcome come apart** (untested here: it needs new
    samples), for example a harder game or a warm start that wins less often. This changes
    `sft.start` or `data.*`. Re-runs: E3 and the notebooks after it (README, decision tree).
  - **Changing the hypothesis instead.** The main comparison could ask what the bonus does
    when the policy already wins, using I against S (bonus with and without its link to play)
    rather than I against B. At the current design the distinct share of I against S is also
    small (0.0044), so this does not avoid the problem.

## Limits

- **A stand-in for the update.** The distinct share compares advantages, not gradients. Games
  with similar advantages can still have different gradients. Only the group-scaling ρ₈ comes
  from measured gradients.
- **The start only.** Both sets of samples come from the warm start. As an arm trains, its
  samples change.
- **One feature for question quality.** The EIG tilt uses mean question EIG, the feature E4
  uses. It does not count zero-gain questions directly; the sample files do not store them.
- **The discount** was tested only at δ = 0.95 and δ = 1 (arm U), the two values the samples
  were scored with.
- **ρ₈ under group scaling** rests on the same 64 groups as E4's measurement, and its interval
  includes 0.
- **Arm Q** was checked at the advantage level only. Section 7 lists what is not known yet.

## How the numbers were computed

- **Inputs:**
  - the sibling samples `samples/siblings.jsonl` of the two E4 runs above, as saved by E4's
    cell 19 and packaged in each run's `e4_siblings` zip on Drive. The hint start's zip is
    the registered artifact (sha256 `bc865a84…`). The files' own sha256 values:
    - hint start `7a08c56b…`;
    - pre-hint start `131ab08d…`.
  - E4 iteration 3's `gradient_groups.jsonl` and `gradient_gram.json`, in
    `results/experiments/iteration-3-memory-and-curve/E4-20261214T025334Z-82bfe64-pilot/`.
- **Returns at another λ:** success + move cost + (λ / 0.2) × the stored information term.
  At λ = 0.2 this reproduces every stored return to within 1e-9 (asserted).
- **Groups:** consecutive blocks of G samples of the same game, as E4 forms them (asserted).
- **Advantages:** `group_advantages` from `src/rl_pipeline/advantages.py`, the function E4
  uses, which matches TRL (unbiased standard deviation, plus 1e-4).
- **EIG tilt:** for each arm, Σ A·q̃ / √(Σ A² · Σ q̃²), where q̃ is mean question EIG minus
  its group mean. Games without questions count as 0, as in E4.
- **ρ₈ under group scaling:** each Gram entry is divided by
  (s_k + 1e-4)(s_l + 1e-4), where s_k is the standard deviation of group k's arm-I returns.
  The code first asserts that the saved advantages are the returns minus their group mean, so
  that the check ran with no scaling. Then ρ₈ is computed as in E4 (Eq. E4.8), with a
  jackknife over groups.
- **Resolved uncertainty:** arm U's information term divided by λ. It is the share of the
  starting uncertainty resolved, and equals 1 when the game resolved all of it.
- **Best-case bound:** √(distinct share / ρ₈) = √(0.0016 / 0.130).
- **Arm Q:** arm B's stored return + w × the stored mean question EIG. That is the field E4
  saves: the average expected gain over the game's eligible questions, 0 for a game without
  questions. Q's shuffled control uses `shuffle_information` from
  `src/reward_design/rewards.py`, with E4's group ids and shuffle seed 0. Applied to arm I's
  term, it reproduces the stored arm S exactly (asserted).
- **Bonus spreads:** standard deviations of each term after removing its group mean, in groups
  of 4. The speed correlation is computed the same way, against −M.
- The analysis ran as a one-off script and is not committed. Every step is listed above.

## Update (2026-12-18, after E15)

This report found that, at the hint start, arm I's bonus barely separates arms I and B, and it
listed options for the team. Where they stand after the main run, E15 (`results/experiments/iteration-3-memory-and-curve/E15-f8c706a-d29714d5-main/`):
- **The team took none of the options listed here.** On 2026-12-17 it kept the abstract's bonus
  at λ = 1 and credited it per move by M4, the policy's own state values
  (`docs/decision-2026-12-17-main-run.md`, `docs/decision-2026-12-17-step-level-credit.md`).
  The average-question-quality bonus and a new start are set aside, superseded by M4. A
  different bonus form would test a different hypothesis from the abstract's H1.
- **With M4, the arms separated in training.** After 60 updates at c = 0.05 and 2e-5, arm I
  asked 0.88 fewer questions per game than arm B and played the 500 test games in 0.89 fewer
  moves (95% interval 0.63 to 1.16). This report's measures are of single updates at learning
  rate 0, and they did not predict this.
- **With per-game credit, the arms did not separate.** E14's ten pairs found arm B minus arm I
  −0.06 moves (−0.32 to +0.21) on the same test games (record `E14-c43aa2b-f21c0a69-pilot`, on
  `feat/hyperparameter-tuning`). This agrees with this report's reading for per-game credit.

The text above is unchanged.

## Update (2026-12-18, after E14's review)

E14 measured this report's distinct share in real training with per-game credit, on arm I's own
training games (record `results/experiments/iteration-3-memory-and-curve/E14-c43aa2b-f21c0a69-pilot/`,
"Note added after the review").
- **At E14's move cost, c = 0.05,** the share was 1.7% at the first update, when the policy still
  equals the start, then 1.4%, 1.4% and 1.3% over the thirds of 60 updates. At λ = 0.2 it would be
  0.07%.
- **At this report's c = 0.01, on the same games,** it would be 5.3% at the first update.
- So the share depends on the move cost: a larger c widens the task reward's spread within a group
  while the bonus stays the same. This report's numbers hold at c = 0.01. At c = 0.05 the bonus
  repeats the outcome even more, and training did not change that.

The text above is unchanged.
