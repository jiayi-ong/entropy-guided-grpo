# E10 decision record (20261215T201144Z-906ab6b-pilot, mode pilot)

## Observed
Predictions:
                    name  observed op  threshold  passed
anchor_share_two_left_T1  0.977586 >=       0.50    True
distinct_share_I_B_m1_T1  0.005961 >=       0.01   False
distinct_share_I_B_m2_T1  0.001476 >=       0.01   False

Gates:
                       name  observed op  threshold  passed
  stored_returns_reproduced       1.0 ==          1    True
     remaining_counts_whole       1.0 ==          1    True
    known_values_reproduced       1.0 ==          1    True
move_rewards_sum_to_returns       1.0 ==          1    True
         replay_matches_log       1.0 ==          1    True

Known values:
                                     value     known  tolerance  observed  reproduced
                                  rho8_all  0.130127   0.000100  0.130127        True
                           noise_scale_all 53.500000   0.050000 53.478468        True
                                rho8_mixed  0.503000   0.001000  0.502601        True
                                cosine_I_B  0.999200   0.000500  0.999181        True
                        rho8_group_scaling  0.051000   0.001000  0.051480        True
                        luck_share_B_mixed  0.247886   0.000001  0.247886        True
              heldout_mixed_share_selected  0.475000   0.000001  0.475000        True
distinct_share_ratio_expected_over_sampled  0.782313   0.000001  0.782313        True

Per-move credit on E11's first-run games (section 5, Eq. E10.7-E10.10):
                                 T = 1.0   T = 1.3
moves after the first           3052.000  3098.000
anchored share                     0.817     0.820
  shared with a sibling game       0.637     0.599
  only repeats in its own game     0.180     0.221
moves with 2 left               1160.000  1119.000
anchored share, 2 left             0.978     0.957

 temperature credit  cos_I_B  distinct_share_I_B  two_left_share_B  two_left_share_I
         1.0   game   0.9991              0.0017            0.5119            0.5109
         1.0     m1   0.9970              0.0060            0.3720            0.3708
         1.0     m2   0.9993              0.0015            0.5735            0.5725
         1.3   game   0.9992              0.0015            0.4389            0.4277
         1.3     m1   0.9984              0.0032            0.3538            0.3491
         1.3     m2   0.9994              0.0012            0.5058            0.4971

0.817 of moves after the first share their state at T = 1.0: E11 keeps M2.

Decides: no key in configs/explore/shared.json (a diagnostic screen).

## Interpretation
- **States recur often, so M2 has comparisons almost everywhere.**
  - At T = 1.0, 82% of moves after the first start from a state that another move of their
    group also starts from: 64% with a sibling game, and 18% only with a repeat in their own
    game. At T = 1.3: 82%, 60% and 22%.
  - With 2 candidates left, 98% are anchored at T = 1.0 (96% at 1.3). The prediction (≥ 0.5)
    passed. M2 is far from per-game credit, so E11 keeps it (the reading rule's cut-off is 20%).
- **Per-move credit does not separate arms I and B at the advantage level.** Both predictions
  failed.

  | Credit | Distinct share, T = 1.0 | T = 1.3 |
  |---|---|---|
  | per-game | 0.0017 | 0.0015 |
  | M1 | 0.0060 | 0.0032 |
  | M2 | 0.0015 | 0.0012 |

  M1 raises the distinct share about 3.5-fold at T = 1.0 but stays below 0.01. M2 does not
  raise it at all.
- **An explanation that fits the numbers (not a measured cause):**
  - The reward-to-go has no discount, so every move's R_t still carries the game's outcome:
    +1 for a win, and a loss's −0.21.
  - Arm I's bonus over a whole game is at most λ = 0.2, because the bits ruled out add up to at
    most H0 = 4 and δ ≤ 1. Winners had mostly ruled out every candidate (E10's first run), so
    the bonus is largely a function of the outcome.
  - Paying the bonus on the move that earned it changes where the credit lands. It does not
    change what the credit is mostly made of: the outcome, which arms I and B share.
- **Where the credit lands** (share of the squared advantage on moves made with 2 left, arm
  I, T = 1.0):
  - per-game 0.51, M1 0.37 and M2 0.57.
  - M2 adds a step term at shared states, and nearly all moves with 2 left are shared. There,
    the step term is mostly the guess's outcome, a swing of about 1.2. A question that splits
    the last two earns at most λ/H0 = 0.05. So M2's extra credit sits where the arms agree.
  - M1 moves credit away from these moves, toward earlier questions, where the bonus is paid.
    This fits M1's higher distinct share.
- **For E11's second run,** separation (the bar's second half) is expected to fail for both
  methods at both temperatures. The run then answers the signal half: does per-move credit
  raise ρ₈?

## Alternative explanation
- **The separation may depend on λ more than on the credit.** At λ = 0.2 the bonus is at most
  a sixth of the outcome's swing. Per-move credit was screened at the frozen λ only. E10's
  first run found that a larger λ raises the per-game distinct share, and the same may hold
  here, more or less strongly.
- **The gradients may differ from the advantages.** E10.10 weights each move by its token
  count. The gradient cosine also depends on how the moves' gradients overlap (question moves
  against guesses).
  - For per-game credit the two agreed on these samples at T = 1.0 (0.0017 from advantages,
    0.0020 from E11's gradients).
  - For per-move credit this is not checked. E11 measures it.
- **Some anchors are the policy's own wasted moves.** 18% of moves at T = 1.0 (22% at 1.3)
  are anchored only by a repeat in their own game, after a repeated question or one that ruled
  nothing out. There, M2 compares a move with the same game's earlier move from that state,
  which is a signal about repeating, not about good questions.

## Next step, and the notebook that owns it
- **E11's second run** (ready at commit B, on a T4, about 3 hours) screens M1 and M2 in real
  gradients at T = 1.0 and 1.3, against the bar. Its new predictions, from this record:

  | Name | Prediction | Why |
  |---|---|---|
  | `distinct_share_I_B_m1_T1` | < 0.01 | 0.0060 here, from advantages, which agreed with the gradients for per-game credit (above) |
  | `distinct_share_I_B_m2_T1` | < 0.01 | 0.0015 here, no higher than per-game credit |
  | `rho8_gain_I_m2_T1.3` | > 0 | M2 puts more of the credit on moves with 2 left (arm I, T = 1.3: 0.50 of the squared advantage, against 0.43 per-game). E10's first run found that most of the signal there rewards a real decision: rule out the last candidates before guessing. T = 1.3 because the per-game ρ₈ is measurable there (0.10, SE 0.04, E11's first run) |
  | `rho8_gain_I_m1_T1.3` | ≤ 0 | M1 moves credit off those moves (0.35), and gives 0 to a move only one game of the group reached, such as a late losing guess |

  - No method is expected to pass the bar. The distinct shares here are at most 0.006 at both
    temperatures.
  - If M2's gain holds, the reading is the README's row "ρ₈ rises under a method, but the
    distinct share stays below 0.01": the signal has a lever, and separation does not.
- **The I-game arm and the trainer change** (per-token advantages) follow only if a method
  passes the bar. That is not expected.
- **Separating arms I and B still needs a design change:** a team decision.
  - A larger λ is a reward change: E2's exploit checks first, then E4 to E6.
  - Per-move credit at a larger λ could be screened on these logs on a CPU first, as a new E10
    section. It is not in this run.

## Confidence and caveats
- **The inputs are verified.**
  - E11's first-run zip came through the mounted Drive folder, and its sha256 matched.
  - The manifests were rebuilt, and their hash matched.
  - All eight known values are reproduced, so the first run's sections re-ran unchanged.
  - All five gates pass. The two new ones hold on all 768 samples: the per-move rewards add up
    to the stored returns, and replaying each game reproduces its logged transitions.
- **One prediction passed, two failed.** Both failures miss by a wide margin (0.006 and 0.0015
  against 0.01). They missed the point above: the outcome stays in every move's reward-to-go.
- **The advantage-level stand-in is checked only for per-game credit** (above).
- **E11's second run plays new samples** (`play_seed` 1215) of the same games at the same
  temperatures, from the same start. The census and the shares are expected to carry over, but
  they are sampled.
- **Part of this data was seen before the run.** The notebook's smoke fixture is a real slice
  of these logs: 2 of the 48 games, at both temperatures. Its smoke runs during development
  showed the census and distinct shares for those 2 games (an anchored share of about 0.76;
  distinct shares from 0.00007 to 0.003). That was after the predictions were fixed, and they
  were not changed.
- **The executed notebook** (`notebook.ipynb`) is not in the run zip. It was downloaded from
  Colab after the run, and differs from the committed notebook only in `GIT_REF`, pinned to
  `906ab6b`.

## Added in the records review (2026-12-15)

These notes were added after the run by the review of the exploratory-run records
(`docs/findings-2026-12-15-explore-records-review.md`). The text above is unchanged.

**Why this run.** This is E10's second run: the per-move credit screen. E11's first run found
that no cheap lever reaches the bar of ρ₈ = 0.5. The literature review
(`docs/findings-2026-12-14-literature-review-no-learning.md`) found that the most consistent advice
for multi-turn agents is to give each move its own credit. This run checks, at the advantage level,
whether two such methods (M1, a move-number baseline, and M2, anchor states) could separate arms I
and B, and it sets E11's second-run predictions.

**Notes from the review.**
- **"Commit B" means `ac4acad`.** The Next-step section says E11's second run is "ready at commit
  B". That is a label from an internal plan document. The commit is `ac4acad`, "log E10's per-move
  credit run, and set E11's second-run predictions". The same label also appears once in E11's
  notebook.
