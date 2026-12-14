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
- **No tested change fixes this cheaply.**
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
- **The open question is the reward's design, not its settings.** At this start, the bonus
  measures something success and speed already measure. Untested options, and what each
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
does not point one way. This corrects E4's decision record, which said the arms would not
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

## What this means

- **The flat curve and the arm comparison are separate problems.** Fixing the learning rate or
  the signal per update could make every arm learn. At the current design, it would leave the
  bonus at most about a tenth of the consistent push, best case.
- **E5's I − B difference** (−0.45 dev moves, one seed per arm) is more likely seed noise than
  an effect of the bonus. E5's record already lists seed noise as its first alternative
  explanation. E8 (seed variance) can test it.
- **At this start, the bonus measures what success and speed already measure.** The settings
  available (λ, scaling, G) trade this off against signal or against the reward's meaning, and
  none gives the bonus a large share that also favours informative questions.
- **Options outside this check** (untested here, because they need new samples or new reward
  code). Each is a team decision:
  - **A bonus for expected, not realized, information per question.** A question with zero
    expected gain would earn nothing at once, whatever the outcome. The repository has such a
    reward (`EIGReward` in `src/reward_design/rewards.py`), not one of the current arms.
    Unlike the current bonus, its sum over questions is not bounded, so the exploit checks
    matter most for it. This changes `reward.*`, which E5 froze. Re-runs: E2, then E4, E5, E6
    and E8 (README, decision tree).
  - **A start or task where information and outcome come apart,** for example a harder game
    or a warm start that wins less often. This changes `sft.start` or `data.*`. Re-runs: E3
    and the notebooks after it (README, decision tree).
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

## How the numbers were computed

- **Inputs:**
  - the sibling samples `samples/siblings.jsonl` of the two E4 runs above, as saved by E4's
    cell 19 and packaged in each run's `e4_siblings` zip on Drive. The hint start's zip is
    the registered artifact (sha256 `bc865a84…`). The files' own sha256 values:
    - hint start `7a08c56b…`;
    - pre-hint start `131ab08d…`.
  - E4 iteration 3's `gradient_groups.jsonl` and `gradient_gram.json`, in
    `results/explore/iteration-3-memory-and-curve/E4-20261214T025334Z-82bfe64-pilot/`.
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
- The analysis ran as a one-off script and is not committed. Every step is listed above.
