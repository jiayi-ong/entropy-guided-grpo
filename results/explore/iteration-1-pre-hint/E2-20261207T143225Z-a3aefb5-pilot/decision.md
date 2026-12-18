# E2 decision record (20261207T143225Z-a3aefb5-pilot, mode pilot)

## Observed
Predictions:
                               name  observed op  threshold  passed
T_informative_fraction_good_players  0.000000  <        0.3    True
        I_bonus_rank_corr_negM_wins  0.214756 >=        0.8   False
         S_to_I_alignment_ratio_abs  0.129538  <        0.1   False

Gates:
                              name  observed op  threshold  passed
                 exact_cases_match     1.000 ==        1.0    True
            min_win_minus_max_loss     0.805  >        0.0    True
         max_bonus_on_wasted_moves     0.000 <=        0.0    True
I_nonconstant_group_fraction_eps05     0.997  >        0.0    True

Proposed values: {"reward.move_cost": 0.01, "reward.information_weight": 0.2, "reward.information_discount": 0.95}

## Interpretation

- The reward code is correct and safe to train on. All ten hand-checked cases match the
  scorer for T, B, I, U and the starter EIG reward. Under T, B, I and U, every win scores
  higher than every loss, at every move cost in the grid: the smallest gap is 0.805 (at
  c = 0.005), and at c = 0.01 it is 0.81. No move that leaves the candidates unchanged
  earns a bonus.
- The starter EIG reward is not safe. A losing game that stalls with weak
  one-versus-rest questions collects a bonus of 1.70, so it beats every win by 0.70. It
  stays a comparison only and must never be used as a training reward.
- The move cost should be c = 0.01. For the ε = 0.5 player, the speed term and I's
  information term have equal spread at c = 0.0061 (95% interval 0.00605 to 0.00618). The
  smallest grid value above that is 0.01. At c = 0.01 the speed term's spread (0.0082) is
  1.6 times the information term's (0.0050), so speed is never the weaker signal. The
  ε = 0.25 and ε = 1 players give the same answer (break-even at 0.0060 and 0.0064).
- T gives no learning signal once a player always wins. All four ε players won 100% of
  their games, so every T group was a tie (0% informative). For the three ε players that
  make random choices, B separates 78% to 99% of the same groups by speed. B, not T, is
  the realistic baseline. (The ε = 0 player makes no random choices, so its four plays
  are identical and every arm ties.)
- I's bonus does push toward better questions, beyond what the speed term already does.
  For ε = 0.5 the push is 7.4e-5 with a standard error of 0.6e-5, about 12 standard
  errors above zero. It is also clearly positive for ε = 0.25 and ε = 1. At c = 0.01 this
  is about 2.8 times the push toward better questions that the speed term gives (2.6e-5).
  So the bonus is a smaller signal than speed, but one that is better aimed at question
  quality. (These numbers are small because question quality varies little between plays
  of the same game; compare them with each other, not with 1.)
- I's bonus is also an extra speed reward. Among wins by the ε players, the bonus ranks
  games in nearly the same order as speed (Spearman ρ = 0.89). Holding question quality
  fixed, each extra move lowers the bonus by about 0.0056. So I behaves like B with a move
  cost of about 0.016 instead of 0.01, plus a reward for better questions. A comparison of
  I with B therefore tests "more urgency plus better questions", not better questions
  alone.
- U gives no signal of its own for any of these players. In all 12,000 groups, U minus B
  was the same for every play in the group, so U's advantages equal B's exactly. The ε
  players always narrow to one candidate before guessing, so every win earns the full
  bonus λ = 0.2. The early-guessing players ask the same questions in every play of a
  game, so their bonus is also the same within a group. U can differ from B only when the
  plays in a group end with different amounts of uncertainty left, for example after an
  early guess or a loss.
- S behaves as a control should. Its push beyond speed is about one eighth of I's for
  ε = 0.5, and it is not clearly different from zero across the three random ε players
  (z = -1.6, +2.0 and +2.2, with mixed signs).

## Alternative explanation

- The rank-correlation prediction failed (0.21 against a prediction of at least 0.8). This
  does not mean that I's bonus is unrelated to speed. The number pools the wins of all six
  players. The two early-guessing players win fastest (3.2 and 4.2 moves on average), but
  they guess before narrowing to one candidate, so they earn less bonus (0.11 and 0.15,
  against about 0.18 for the ε players). For greedy_k4 the relation even reverses
  (ρ = -0.68). Pooling these players with the ε players pulls ρ down. Within the ε players
  alone, ρ is 0.65 to 0.94 (0.89 pooled), which supports the reasoning behind the
  prediction: among wins, I's bonus mostly ranks games by speed.
- The S-to-I ratio prediction failed (0.130 against a prediction below 0.1). The likely
  cause is chance, not a leak in the shuffle. First, the 95% bootstrap interval for the
  ratio is 0.013 to 0.274, which includes 0.1, so this run cannot tell whether the true
  ratio is above or below 0.1. Second, the shuffle itself works as designed: in the 3,836
  groups where all four bonuses differ, on average 1.008 plays kept their own bonus (a
  uniform shuffle gives 1.0), and all 24 possible orderings appeared at close to equal
  rates (the most common at 4.8%, against 4.2% for a uniform shuffle). A leak would show
  up as too many plays keeping their own bonus. Third, the prediction depends on the
  sample size: S's expected push is zero, so the ratio mostly measures noise divided by
  signal, and it shrinks as the number of games grows.
- I's push toward better questions could be a side effect of speed, because faster games
  also tend to have better questions. A within-group regression shows this is not the
  whole story: holding the number of moves fixed, one extra bit of mean question EIG
  raises the bonus by 0.015 (ε = 0.5; standard error 0.0006).
- The T prediction passed, but only because the ε players never lose: 20 moves are far
  more than the roughly 4 questions needed for 16 candidates. This run does not show how
  T behaves for a player that wins 90% to 99% of its games.
- These are scripted players, not the language model. They never repeat a question, make
  an invalid move or ask an unsupported question, and the ε players never guess early.
  The trained policy may do all of these things, which would change the spreads and
  alignments measured here.

## Decision, and the config keys to change

- In configs/explore/shared.json, set "reward.move_cost" from null to 0.01, and remove
  the entry "reward.move_cost": "E2" from "pending".
- Keep "reward.information_weight" at 0.2 and "reward.information_discount" at 0.95. No
  gate failed, so both are confirmed.
- Keep "reward.move_cost_grid" unchanged; the chosen value lies inside it.
- E2 alone does not change the set of arms. Two points go forward to E5, where the real
  policy is measured. (1) Report the share of groups in which U's bonus varies. If it is
  near zero, U and B are the same experiment, and U should be reconsidered. (2) Report
  I's extra urgency (about 0.006 per move here) next to the I-versus-B comparison, so a
  difference between them is not read as an effect of information alone.

## Confidence and caveats

- Sample: all 2,000 training games with 16 candidates (the maximum; the notebook default
  is 1,200), 4 plays per game, 6 players: 48,000 plays.
- High confidence in the gates (exact, or far from their thresholds) and in c = 0.01 (the
  break-even point is narrowly estimated and is the same for all three random ε players).
- Medium confidence in I's push toward better questions. It is clearly above zero but
  small, and the alignment measure shows only the direction of one update, not how much
  the policy would actually change.
- The wasted-move gate rests on the exact cases (a repeat, an invalid move, an
  unsupported question, and repeats up to the move limit). The scripted players never
  make such moves, so the 48,000 plays check only their final guesses.
- environment.json records git_dirty: true. The almost certain cause is that
  data/processed/uci_zoo/profile_audit.json stores an outdated dataset_sha256: the hash
  of the raw table with Windows line endings, from before commit 136d95f switched it to
  LF. Every data rebuild rewrites that one field, so the earlier E2 run in the same Colab
  session left the file modified. It does not affect the games: the manifest hash check
  passed. Follow-up: regenerate and commit profile_audit.json.
- Follow-up: a future version of the S prediction should test whether S's 95% interval
  contains zero while I's does not, instead of a fixed ratio whose value depends on the
  number of games.

## Added in the records review (2026-12-15)

These notes were added after the run by the review of the exploratory-run records
(`docs/findings-2026-12-15-explore-records-review.md`). The text above is unchanged.

**Why this run.** This is E2's first pass, in iteration 1. E2 runs on a CPU, before any GPU
time. It checks that the five returns (T, B, I, U, S) score games correctly and resist exploits,
and it sets the move cost c. It was the second E2 run that day. The first
(`E2-20261207T140109Z-6fe3baf-pilot`) used 400 games and passed the same gates. Its two failed
predictions also failed here (rank correlation 0.21, S-to-I ratio 0.12). This run used all 2,000
training games, a local edit of the notebook's `games` key (the record says so).

**Notes from the review.**
- **Where the large raw files are.** `games.jsonl` (88 MB) and `groups.jsonl` (165 MB) are only
  in the run's zip on the shared Drive.
- **The follow-up on `profile_audit.json` was never done.** The record asks to regenerate and
  commit `data/processed/uci_zoo/profile_audit.json`. As of 2026-12-15 that file has not changed
  since 2026-12-06. So later runs can still show `git_dirty: true` for this reason alone.
