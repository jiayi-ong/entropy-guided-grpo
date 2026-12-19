# Findings: E14's test of H1, the information bonus against arm B in pairs (2026-12-18)

*An independent review checked this report on 2026-12-18. The verdict stands. Some readings below
are corrected, and the open questions are answered, in "Note added after the review (2026-12-18)"
at the end. Read that note with the sections it names.*

## Why this report exists

E14 has two parts.
- **An automatic search** for training settings at which arm B learns. It chose the default
  setting: move cost c 0.05, learning rate 2e-5, KL weight β 0.04 and sampling temperature 1.0
  (`docs/findings-2026-12-18-e14-search.md`).
- **A paired test of H1** at that setting. This report covers it.

H1 says that the information bonus (arm I) cuts the failure-penalized moves M by at least 10%
against arm B, while the share of games won falls by at most 2 percentage points. M is the mean
number of moves over the test games, with a loss counted as 21 moves. Lower is better. Arm B
pays 1 for a win and −c for every move. Arm I adds a bonus for the uncertainty each question
removes, discounted for later moves (λ = 1, δ = 0.95).

**How the test was run.**
- Each pair trained arm B and arm I for 60 updates, with per-game credit, from the same start and
  on the same seed. So the two runs of a pair saw the same training games in the same order, and
  only the reward differed.
- Each run then played the 500 test games with greedy play.
- The run notebook hid every result from the sessions, so that no session would stop or go on
  because of a result.
- The verdict rule and the target of at least 6 pairs were fixed before the first pair.

E14 is built to help answer H1. It uses the test split by design, so its second part is a test,
not a pilot.

**Sources.**
- **The official analysis,** `E14_analysis.ipynb`, run once on Colab on 2026-12-18 at 21:12 UTC
  (commit `c43aa2b`). It gives the verdict of record. Its output and executed notebook are in the
  record folder, under `analysis/20261218T211251Z-c43aa2b-pilot/`.
- **The review,** `notebooks/experiments/E14_pairs_review.ipynb`, run locally on CPU on 2026-12-18,
  with its outputs saved. It recomputes the verdict, checks that it equals the official one, and
  probes it. Unless a number is marked as the official run's, it comes from one of the review's
  cells.
- **A local copy of the 20 test runs and the start:** each run's record and zip from the search's
  Drive folder, in `temp/E14-pairs/` (not in git).
- **The record folder:**
  `results/experiments/iteration-3-memory-and-curve/E14-c43aa2b-f21c0a69-pilot/`. It holds
  `decision.md`, the pair and run tables, M on every test game, `summary.json`, the figures and the
  official analysis.
- **For context only:** E13's per-game pairs (`feat/guided-grpo` at `ee24aee`), and E15's main run
  (`feat/guided-grpo` at `dad5d31`, a local commit). Their numbers are typed into the notebook
  with their sources.

## Summary

- **The verdict, by the rule fixed before the runs: no gain as large as 10%.**
  - Over 10 complete pairs, the bonus saved −0.056 moves. The 95% interval runs from −0.323 to
    +0.212.
  - The bar, 10% of arm B's M, is 0.848 moves, and the whole interval lies below it.
  - Arm B averaged M 8.478 and arm I 8.534. Success changed by −0.3 percentage points.
  - The official analysis and the review give the same pairs and the same verdict.
- **The data rule out more than a small gain.**
  - A saving as large as the bar is rejected: one-sided p = 0.00002.
  - The largest saving consistent with the data is 0.21 moves (2.5% of arm B's M).
  - "No difference at all" is not rejected: p = 0.65.
  - In relative terms, the bonus changed M by −0.7%, with an interval from −3.9% to +2.5%.
- **The verdict does not hang on any part of the data.** It is the same on each GPU type alone,
  without the pairs that hold a resumed run, and with any one pair left out. Tests that do not
  assume normal differences also find nothing: arm I was better in 6 of 10 pairs, Wilcoxon
  p = 1.00.
- **Both arms learned, by about the same amount.** On the test games, against the untrained start
  (M 8.976): arm B −0.50 moves (−0.69 to −0.31), arm I −0.44 (−0.70 to −0.19). So the test was run
  at a setting that learns, as E14 intended.
- **The bonus barely touched the update or the play.**
  - In training, only about 1.4% of arm I's advantage was something arm B's advantage would not
    also give. That share was about the same in each third of training.
  - The trained arms asked equally informative early questions: early-question EIG differed by
    +0.002 bits (−0.014 to +0.018).
  - Arm I's KL did not differ clearly from arm B's (1.29 times, 0.89 to 1.86).
- **One pattern to note:** arm I did worse on the L4 than on the T4s, while arm B did the same on
  both. The T4 and L4 pairs differ at p = 0.051. GPU type and seed set are tangled, and each type
  alone gives the same verdict.
- **The runs were sound.**
  - Every zip matched its export, and every run used the planned code, setting, seed, GPU type and
    reward.
  - A second session continued five runs from their last save. All five continued from their
    trained weights, not from the start.
- **Next to E15 (never pooled):** E15, with per-move credit (M4) on the same 500 test games, found
  a saving of 0.89 moves, "supported". Side by side, this suggests that the bonus may need credit
  that reaches single questions. E15 differs in too many ways for this to be more than a lead.
- **Cost:** 27.0 GPU-hours for the 20 test runs, about $3.83 (an estimate). The official analysis
  puts all of E14, the search included, at 43.4 GPU-hours, about $6.47.

## What ran (notebook section 1)

| GPU | Pairs | Seeds | Minutes per run | GPU-hours | Dollars (estimate) |
|---|---|---|---|---|---|
| T4 | 4 (pairs 1 to 4) | 11 to 14 | 113 | 15.0 | 1.79 |
| L4 | 6 (pairs 51 to 56) | 61 to 66 | 60 | 12.0 | 2.05 |

- 10 complete pairs, above the planned minimum of 6.
- **Pairs that did not finish:**
  - Pair 5: its arm B run stopped at update 35, and its arm I run never started.
  - Pair 57: its arm B run began 2 minutes before the official analysis, and the user then stopped
    it early. By the official notebook's card, no pair may be added once the analysis has run.

  No finished run was left without a partner, and nothing was dropped.
- **Five runs were continued by a second session,** after their first session ended: B-p02 (after
  update 40), B-p03 (after 20), B-p04 (after 40), I-p03 (after 50) and I-p55 (after 50).
  - The update a run continued from is read from the run's second TensorBoard file.
  - I-p03's second session trained updates 51 to 60 and measured the test games.
- **The untrained start** played the same 500 test games once, on a T4: M 8.976, 94.0% won. E15's
  start gave exactly the same result. Both used test-game seed 125, so both played these games.

**Checks that passed** (notebook, "Inputs and checks"):
- every zip matches the sha256 recorded when it was exported;
- every run ran commit `c43aa2b` at the default setting, with its planned seed (pair number + 10),
  GPU type, reward (`speed` for B, `information` for I), per-game credit, λ = 1 and δ = 0.95;
- every run's test M and success equal the means over its 500 game records;
- every run played the same 500 test games, the start included;
- the pairs and the verdict equal those of the official analysis.

**When the results were opened.**
- The local copy was first made while one session (`7f2195`, on the L4) was still running. It
  held 9 pairs.
- A first version of the review and of this report used those 9 pairs (local commit `d61efa1`).
  It gave the same verdict: −0.034 (−0.334 to +0.266), bar 0.854.
- The session then finished pair 56, and the official analysis counted it under the rule. Pair 56
  trained and played by itself: nobody stopped or extended a session because of a result.
- One local copy of B-p02's zip differed from its export. It was copied again from Drive and then
  matched.

## The verdict on H1 (notebook section 2)

**The rule (Eq. E14.2), fixed before the first run.**
- For each pair, D = M_B − M_I is the number of moves the bonus saved on the 500 test games.
- The pairs give a mean and a 95% t interval.
- **"H1 supported"** needs the interval above 0, a mean of at least 10% of arm B's M, and success
  down by at most 2 points.
- **"No gain as large as 10%"** needs the whole interval below 10% of arm B's M.
- Anything else is **"inconclusive"**.

**Observed.**

| Pair | GPU | M_B | M_I | Moves saved (D) | Success, I − B (points) |
|---|---|---|---|---|---|
| 1 | T4 | 8.218 | 8.218 | 0.000 | −2.2 |
| 2 | T4 | 8.568 | 8.388 | +0.180 | +2.8 |
| 3 | T4 | 8.456 | 8.216 | +0.240 | −0.8 |
| 4 | T4 | 8.676 | 8.316 | +0.360 | +2.0 |
| 51 | L4 | 8.336 | 9.254 | −0.918 | −4.4 |
| 52 | L4 | 8.744 | 8.654 | +0.090 | +1.4 |
| 53 | L4 | 8.554 | 8.932 | −0.378 | −0.8 |
| 54 | L4 | 8.488 | 8.482 | +0.006 | +0.4 |
| 55 | L4 | 8.826 | 8.712 | +0.114 | −0.6 |
| 56 | L4 | 7.918 | 8.168 | −0.250 | −1.2 |
| **Mean** | | **8.478** | **8.534** | **−0.056** (−0.323 to +0.212) | **−0.3** |

**H1: no gain as large as 10%.**
- The bar is 0.848 moves, and the interval's upper end, 0.212, is a quarter of it.
- The official analysis gives the same table and verdict.
- Recomputing D game by game from the game records gives the same mean, to 1e-9.

**Interpretation.** At this setting, with per-game credit and λ = 1, the information bonus did not
make the policy need fewer moves within 60 updates. The verdict is clear-cut, not borderline. The
interval is centred near 0, and its upper end is far below the bar.

## How robust the verdict is (notebook section 3)

**Observed.** These checks were chosen after the result files were opened, so they describe.

| Pairs used | Pairs | Mean D | 95% interval | Verdict by the same rule |
|---|---|---|---|---|
| all (the verdict) | 10 | −0.056 | −0.323 to +0.212 | no gain as large as 10% |
| T4 pairs only | 4 | +0.195 | −0.044 to +0.434 | no gain as large as 10% |
| L4 pairs only | 6 | −0.223 | −0.635 to +0.190 | no gain as large as 10% |
| without the 4 pairs that hold a resumed run | 6 | −0.242 | −0.636 to +0.153 | no gain as large as 10% |
| each pair left out in turn | 9 | −0.102 to +0.040 | upper ends 0.179 to 0.271 | always no gain as large as 10% |

- **The two GPU types.**
  - The T4 pairs leaned towards arm I (+0.195) and the L4 pairs against it (−0.223).
  - Welch's t test: t = 2.36, p = 0.051. This is at the edge of the usual 5% level.
  - The L4 pairs spread more (sd 0.39, against 0.15). Most of that comes from pair 51, where arm I
    lost 39 test games against arm B's 17.
- **Tests that do not assume normal differences.** Arm I needed fewer moves in 6 of 10 pairs,
  more in 3, and the same in 1. Sign test p = 0.51, Wilcoxon signed-rank test p = 1.00 (both
  two-sided).
- **Relative to each pair's own M_B:** −0.7%, interval −3.9% to +2.5%.
- **Success, arm I minus arm B:** −0.34 points, interval −1.85 to +1.17. The rule allows a drop of
  up to 2 points.
- **New test games.** The verdict's interval treats the 500 test games as fixed.
  - Re-drawing both the pairs and the 43 target animals (a two-level bootstrap) gives −0.361 to
    +0.219, a width of 0.58.
  - The t interval has a width of 0.53, and a bootstrap over the pairs alone 0.43.
  - So drawing other test games from the same animals would barely change the conclusion.

**Interpretation.**
- The verdict does not depend on one GPU type, on the resumed runs, or on any single pair.
- The T4–L4 difference is worth noting: the T4 pairs all lean slightly towards arm I, and the L4
  pairs do not. It was not planned, it sits at p = 0.051, and even the T4 pairs alone stay at about
  half the bar. Section 5 shows where it comes from.

## What the data rule out (notebook section 4)

**Observed.**
- The mean saving is −0.056 moves. The sd over pairs is 0.374, and the standard error 0.118.
- "No saving" is not rejected: t = −0.47, 9 degrees of freedom, p = 0.65.
- "A saving of at least the bar (0.848)" is rejected: one-sided t = −7.64, p = 0.00002.
- The largest saving consistent with the data:
  - 0.212 moves (2.5% of arm B's M) by the two-sided interval;
  - 0.161 (1.9%) as a one-sided 95% bound.
- **Spread against the plan.** The plan expected the difference within a pair to vary by about
  0.51 moves (E13's seed spread of 0.36, times √2). It varied by 0.37.
- **Power.**
  - 10 pairs would find a true saving of 0.37 moves (4.4% of M_B) 80% of the time.
  - They would find a saving as large as the bar almost always (power above 0.9999).
- **Pairing.** Across pairs, M_B and M_I correlate 0.30, so the paired standard error (0.118) is
  somewhat below the unpaired one (0.141). Within the T4 pairs they correlate 0.70, and within the
  L4 pairs 0.37, with only 4 and 6 pairs.

**Interpretation.**
- The test was well powered for its question. A 10% gain would almost surely have shown.
- What the data cannot settle is a small effect either way, of a few percent.
- Sharing the seed made the two runs of a pair only a little alike by update 60. The two runs
  played the same number of moves in only 39% of the test games (next section).

## Did the arms learn at the chosen setting? (notebook section 5)

**Observed.** These are changes from the start, with 95% t intervals over runs.

| Arm | Runs | Test M | Change in test M | Change in dev M at update 60 |
|---|---|---|---|---|
| B | all 10 | 8.478 | −0.498 (−0.689 to −0.306) | −0.202 (−0.465 to +0.061) |
| B | the 4 T4 runs | 8.479 | −0.497 (−0.809 to −0.184) | −0.210 (−0.871 to +0.451) |
| I | all 10 | 8.534 | −0.442 (−0.695 to −0.189) | −0.115 (−0.522 to +0.292) |
| I | the 4 T4 runs | 8.285 | −0.692 (−0.824 to −0.559) | −0.313 (−1.134 to +0.509) |

- **The comparison with the start.** The start was measured only on a T4. So the comparison is
  clean for the T4 runs, and for the L4 runs it also holds the GPU difference.
- **L4 against T4, by arm.**
  - Arm B scored the same on both: 8.478 on the L4 (sd 0.33, 6 runs) and 8.479 on the T4s (sd
    0.20, 4 runs).
  - Arm I scored worse on the L4: 8.70 (sd 0.37) against 8.28 (sd 0.08).
  - The GPU type and the seed set are tangled here (T4 seeds 11 to 14, L4 seeds 61 to 66). So this
    does not measure a GPU effect.
  - Within a pair the GPU is the same, so it cancels in D.
- **The dev learning curves** (figure `learning.png`) swing by up to about 1 move between
  measurements. Arm B's mean falls from 8.84 to 8.64, and arm I's to 8.73.
- **The area under the dev curve** (the average dev M over the 60 updates, the kind of measure H2
  uses): B − I = −0.101, interval −0.278 to +0.075. No rule applies.

**Interpretation.**
- E14's precondition holds on the test games. Both arms play about 0.45 to 0.5 moves (about 5%)
  better than the start after 60 updates, and they do so about equally.
- The 200 dev games do not show the gain clearly at update 60. They are fewer, and the start lost
  fewer of them (9 of 200, against 30 of 500 test games), so there was less to gain there.
- **The GPU pattern is in arm I only.**
  - On the T4s, arm I learned more than arm B (−0.69 against −0.50 moves). On the L4, it ended
    worse than arm B (test M 8.70 against 8.48).
  - Possible causes are chance among few seeds, the seed sets, or the bonus acting differently
    with the L4's numerics. This test cannot tell them apart.
  - A later run that compares GPU types should give both types the same seeds.
- The gain is modest. It is about two-thirds of what E15's arm B reached with per-move credit on
  the same games (section 8).

## Where the two arms differed (notebook section 6)

**How D splits.** On the 500 test games, with W wins of m moves on average and L losses, the moves
saved split exactly into two parts:

D = (L_B − L_I)(21 − m_B)/500 + W_I(m_B − m_I)/500.

The first part comes from losing fewer games, and the second from shorter wins.

**Observed.**
- **The split.** From losses: −0.045 (−0.242 to +0.152). From the length of wins: −0.010 (−0.177
  to +0.156). Neither part shows a difference.
- **Flips.** Over all pairs, 95 test games were won by arm I only and 112 by arm B only. Pair 51 is
  the largest flip: arm I lost 39 games and arm B 17.
- **Alike games.** On average, the two runs of a pair used the same number of moves in 39% of the
  test games (from 12% to 52% by pair).
- **Play (means over runs; I − B with a 95% interval):**

| Measure | Start | Arm B | Arm I | I − B |
|---|---|---|---|---|
| losses (of 500) | 30 | 17.3 | 19.0 | +1.7 (−5.8 to +9.2) |
| early-guess losses | 30 | 14.9 | 18.9 | +4.0 (−3.8 to +11.8) |
| move-limit losses | 0 | 2.4 | 0.1 | −2.3 (−6.5 to +1.9) |
| moves per win | 8.21 | 8.03 | 8.04 | +0.012 (−0.163 to +0.187) |
| early-question EIG (bits) | 0.729 | 0.746 | 0.748 | +0.002 (−0.014 to +0.018) |
| new questions with 2 left, per game | 2.32 | 2.22 | 2.20 | −0.026 (−0.126 to +0.074) |
| share of those that cannot split the two | 76.4% | 72.4% | 72.7% | +0.2 points (−1.5 to +1.9) |

- **Move-limit losses** (the "stuck with 2 left" loop from the search review) appeared in two arm B
  runs (B-p04: 6, B-p54: 18), against one game in all of arm I.
- **Early-question EIG** is the mean expected information gain of the questions asked while more
  than 2 candidates were left.

**Interpretation.**
- The two arms play alike. Early-question EIG is exactly what the bonus pays for, and it rose by
  about the same amount in both arms (from 0.729 to about 0.747). So the rise comes from training
  on the task, not from the bonus.
- Both arms still waste most questions with 2 candidates left, as in the search runs.
- Arm I had no stuck-with-2 loops. This is too rare here to be a finding: 2 of 10 arm B runs, and
  the interval includes 0.

## Training: health, separation, and the resumed runs (notebook section 7)

**Observed: health.** Mean over the runs of each arm.

| Updates | KL, B | KL, I | Entropy, B | Entropy, I | Training games won, B | Training games won, I |
|---|---|---|---|---|---|---|
| 1-20 | 0.0052 | 0.0057 | 0.577 | 0.575 | 96.9% | 96.8% |
| 21-40 | 0.0096 | 0.0090 | 0.571 | 0.567 | 96.9% | 97.2% |
| 41-60 | 0.0099 | 0.0161 | 0.564 | 0.560 | 97.4% | 97.3% |

- **Arm I's late KL** is pulled up by a single update. I-p54 reached a KL of 0.93 at update 59, and
  about 0.02 otherwise. Each run's median KL over updates 41 to 60 is robust to such spikes. By
  that measure, arm I is 1.29 times arm B (geometric mean over pairs, 95% interval 0.89 to 1.86).
- **The bonus's size.** It paid 0.86 per training game on average, next to a move cost of −0.44 and
  a win reward of about 0.97. But within a group of 4 games its sd was 0.041, against 0.164 for the
  task reward.

**Observed: separation in real training.**
- **How it was measured.** With per-game credit and Dr. GRPO, a game's advantage is its return
  minus its group's mean return. Arm I's training log holds each move's task reward and bonus. So,
  on arm I's own training games, its advantage A_I can be compared with the advantage arm B would
  have given, A_B.
- **The check.** The rebuilt advantages matched the logged credit in all 20 runs.
- **The measure.** The distinct share, 1 − cos²(A_I, A_B), is the part of arm I's advantage that
  arm B's cannot reproduce (`docs/findings-2026-12-13-arm-separation.md`). It was:
  - 1.4% in updates 1 to 20 (from 0.97% to 1.7% across runs);
  - 1.4% in updates 21 to 40;
  - 1.3% in updates 41 to 60.
- **The comparison point.** The arm-separation report measured 3.1% at the start, at λ = 1,
  from saved games.

**Observed: the resumed runs.**

| Run | Continued after update | KL, 3 updates before | KL, 3 updates after | Runs never resumed, same updates | Own KL at updates 2-4 |
|---|---|---|---|---|---|
| B-p02 | 40 | 0.0087 | 0.0099 | 0.0068 | 0.0002 |
| B-p03 | 20 | 0.0040 | 0.0067 | 0.0048 | 0.0026 |
| B-p04 | 40 | 0.0094 | 0.0096 | 0.0068 | 0.0001 |
| I-p03 | 50 | 0.0156 | 0.0283 | 0.0108 | 0.0005 |
| I-p55 | 50 | 0.0107 | 0.0069 | 0.0108 | 0.0013 |

- Every run logged a KL of exactly 0 at update 1, when the policy still equals the start.
- A run that a second session wrongly restarted from its first weights would show that 0 again at
  the first update after the resume. This is the known fault of the older `train_worker` path,
  which E14's own resume code works around. None did.

**Interpretation.**
- **The bonus hardly changed the update.**
  - About 1.4 parts in 100 of arm I's advantage were new. The rest repeated arm B's advantage.
  - Within a group, the bonus varies four times less than the task reward, and largely along with
    it. Winning fast means having cut the uncertainty fast, so the bonus mostly repeats the
    outcome. This is the structural reason the arm-separation report gave.
  - Its share in real training (1.4%) is even below that report's 3.1% at the start.
- With an update this close to arm B's, the null verdict is what one would expect. The bonus at
  λ = 1 with per-game credit is too weak a lever to change play within 60 updates.
- The resumed runs are sound, and the verdict holds without them anyway.

## Next to E13 and E15 (notebook section 8; a description, never pooled)

Two other experiments trained arms B and I at the same setting (the default, λ = 1, δ = 0.95) from
the same start.

| Experiment | Credit | Arm | Runs | Mean test M | sd | Change from the start |
|---|---|---|---|---|---|---|
| E14 | per game | B | 10 | 8.478 | 0.268 | −0.498 |
| E14 | per game | I | 10 | 8.534 | 0.354 | −0.442 |
| E15 | per move (M4) | B | 4 | 8.248 | 0.127 | −0.728 |
| E15 | per move (M4) | I | 4 | 7.356 | 0.162 | −1.620 |

- **E14:** paired, per-game credit. A saving of −0.056 (−0.323 to +0.212), bar 0.848: no gain as
  large as 10%.
- **E15:** unpaired, per-move credit (M4). A saving of +0.893 (0.626 to 1.160), bar 0.825:
  supported.
- **E13** used per-game credit on three seeds, on the 200 dev games only. Its B − I differences
  were +0.01, +0.445 and −0.65 moves: no consistent sign, like E14.

**Interpretation (a lead, not a finding).**
- With per-game credit, the bonus did nothing measurable in two experiments (E13 and E14). With
  per-move credit it saved about 0.9 moves (E15).
- One reading: the bonus can only act when the credit reaches single questions. Per-game credit
  gives every move of a game the same advantage, so the bonus becomes a small, collinear change to
  the game's total.
- E14 and E15 differ in more than the credit rule, so this is not tested:
  - **seeds:** 11 to 14 and 61 to 66, against 40 to 43;
  - **GPUs:** E14 has L4 pairs. Even on the T4s alone, E14's arm I saved only +0.195 moves;
  - **design:** paired against unpaired;
  - **how far the policy moved:** in E15, arms I and U moved 3 to 4 times further from the start
    (KL) than arm B, and its per-move bonus (`sv_task`) is not centred. In E14 the arms moved
    about equally far.
- E15 has no arm S (bonuses shuffled between games), so it cannot yet say whether its gain comes
  from information or from a larger, noisier reward.
- **Arm B with per-move credit** (E15) also learned more than arm B with per-game credit (E14) on
  the same games: −0.73 against −0.50. That is one more reason to read the two experiments as
  different regimes, not as one effect measured twice.

## What this means for the hypotheses

- **H1, as tested by E14 (λ = 1, per-game credit, the default setting, 60 updates): not
  supported.** The pre-registered verdict is "no gain as large as 10%". Any saving above about 2.5%
  is ruled out at the 95% level.
- **H1 as originally worded (λ = 0.2, main runs of 150 updates): not tested.**
  - At λ = 0.2, the bonus's distinct share at the start is 0.16%, 20 times less than at λ = 1.
  - So, with per-game credit, a gain at λ = 0.2 seems even less likely than at λ = 1. This is an
    interpretation, not a measurement.
- **H1 across the project.** E14 and E15 give opposite verdicts under different credit rules.
  Reported side by side, as the team decided, they say that the bonus's effect depends on how
  credit is given. Whether the credit rule is the cause is open.
- **H2: not tested by E14.** There is no rule and no arm U. The dev curve areas (B − I −0.101,
  −0.278 to +0.075) are a description and show no difference.

## Limits

- **One setting, chosen for arm B.** A setting that suits the bonus could give another answer.
- **60 updates.** Every claim is "within 60 updates", 40% of a planned main run.
- **λ = 1 and per-game credit only.**
- **The games are treated as fixed.** The test games are the same 500 for every run. The bootstrap
  over target animals suggests that other games from the same animals would change little.
- **Two GPU types.** Within a pair the type is the same. Between types, GPU and seed set are
  tangled, and arm I alone differed between them.
- **The descriptive sections were planned after the files were opened.** This covers the
  robustness checks, the power, learning, play, training and context sections. Some single test M
  values were seen while checking that the copy was complete. None of these sections can change the
  pre-registered verdict.
- **The results were first opened before every session had stopped** ("When the results were
  opened", above). The last pair to finish, pair 56, ran by itself, and the verdict is the same
  with or without it.
- **Serving cost is left out.** The official analysis computes one, but its per-GPU fix was
  deferred.
- **The test games are now used** by E14 and E15. Later main runs should play new test games, or
  their report must say that these were played first.

## Open questions for the team

1. **Report H1 with E14 and E15 side by side?** This would state that per-game credit gave no gain
   (E14) and per-move credit a gain at the bar (E15), and never pool them.
2. **Test the credit-rule lead directly?** One design would cross per-game and per-move credit
   with arms B, I and S, on the same seeds and GPU type. Arm S would show whether a per-move gain
   comes from information.
3. **Does λ = 0.2, the planned weight, still need a run?** Or should the team adopt λ = 1 by a
   written decision, as the pre-registration requires (guidance 3 under "Adding an experiment" in
   `notebooks/experiments/README.md`)?
4. **New test games for any later main run.** E14 and E15 have both played the 500 test games of
   this split.

## Note added after the review (2026-12-18)

Three reviewers who had not written this report checked E14 on 2026-12-18: one checked the method
and the code, one the statistics and the claims, and one the recording. Two of them recomputed the
verdict and the numbers here from the run zips with their own code, and got the same values. They
found no error that changes the verdict. The text above is unchanged; this note corrects some
readings and answers the open questions. The new numbers come from `E14_pairs_review.ipynb`,
extended after the review (so not pre-registered). The notebook now reads E13's and E15's numbers
from their record folders in this repository (E13 at `17ab8db`, E15 at `f8c706a`), and they match
the numbers typed in before.

**Corrections.**
- **Summary, the relative saving.** The bonus did not "change M by −0.7%": arm I's M was 0.7%
  *higher*. The relative *saving* was −0.7% (−3.9% to +2.5%) of arm B's M.
- **Section 1, the L4's cost** is $2.04, not $2.05 (12 runs, 12.0 GPU-hours); the total of $3.83
  is right.
- **Section 3, the GPU pattern.** Three of the four T4 pairs lean towards arm I, not all four:
  pair 1's D is 0.000. And the new-games comparison is better made with the bootstrap over pairs
  alone (0.43 wide) than with the t interval: re-drawing the animals widens the interval by about
  a third. The verdict does not change.
- **Section 4, power.** "A 10% gain would almost surely have shown" and "power above 0.9999"
  describe a two-sided test of no saving, not the verdict rule. If the true saving were exactly the
  bar, the rule would say "supported" about 50% of the time, "no gain as large as 10%" 2.4%, and
  "inconclusive" 47% (simulated with 10 pairs at the observed sd; the success condition not
  simulated). What rules out a 10% gain here is the interval itself, whose upper end is 0.21
  moves, and the one-sided test (p = 0.00002). The sd of D, 0.37, has its own 95% interval of
  about 0.26 to 0.68, so the detectable saving of 0.37 moves is itself uncertain.
- **Section 5, "the GPU pattern is in arm I only".** Arm I's mean differed by GPU type (by 0.42
  moves) and arm B's did not, but arm B's interval (±0.38) cannot rule out a difference of that
  size. And "the gain is about two-thirds of what E15's arm B reached" is withdrawn: see section 8,
  below.
- **Section 6.** Arm I had one game of the stuck-with-2 loop (I-p02, at the move limit), not none.
- **Section 7, the distinct share.** The arm-separation report's 3.1% was measured at a move cost
  c = 0.01, on E4's samples of the dev games. E14 trained at c = 0.05. A larger move cost widens
  the task reward's spread within a group while the bonus stays the same, and that alone lowers
  the share. On E14's own training games, at c = 0.05 the share was 1.7% at the first update
  (when the policy still equals the start), then 1.4%, 1.4% and 1.3%. At c = 0.01 the same games
  give 5.3% at the first update and 4.5% in updates 1 to 20. So "even below that report's 3.1%"
  is withdrawn: training did not shrink the share. The share was small from the start because of
  the move cost. The reading "the bonus hardly changed the update" stands.
- **Section 8, arm B under the two credit rules.** "Arm B with per-move credit also learned more
  than arm B with per-game credit (−0.73 against −0.50)" is withdrawn. The two arm B means differ
  by 0.23 moves (Welch p = 0.05; 0.10 against E14's four T4 runs alone), and the two experiments
  differ in seeds, GPUs, sessions and code. Against E13's per-game runs, E15 found no clear change
  in arm B's dev M from M4: per-game minus M4 was −0.05 moves (−0.72 to +0.62).
- **"What this means for the hypotheses", H1 across the project.** "Reported side by side, as the
  team decided, they say that the bonus's effect depends on how credit is given" claims more than
  the data show. The team decided that the two are reported apart and never pooled
  (`docs/decision-2026-12-17-main-run.md`). Read instead: E14 (per-game credit) found no gain as
  large as 10%, and E15 (M4) found a gain at the bar. The two differ in credit, seeds, GPUs, code
  and design, so side by side they are a description; whether the credit rule explains the
  difference was not tested.
- **Limits, 60 updates** are 40% of the 150 updates first planned for a main run. The main run,
  E15, used 60 too.
- **Stale wording.** The first version of this report is commit `d61efa1`, and E15's record is
  `results/experiments/iteration-3-memory-and-curve/E15-f8c706a-d29714d5-main/` (pushed; it was a local
  commit, `dad5d31`, when this report was written). Both are now in this branch's history.

**Added.**
- **The progress line leaked a stand-in for test M.** For test runs, the run notebook's progress
  line hid M and wins, but still printed how many seconds each measurement took. Longer games take
  longer to play, so at update 60 those seconds tracked test M: r = 0.80 over the 12 L4 runs, and
  0.20 over the 8 T4 runs. Nothing shows that anyone used them: sessions were stopped by the pair
  count, and the verdict holds on each GPU type alone and without any one pair. The code now hides
  the seconds for test runs.
- **Who played the test games first.** E14's start played the 500 test games on 2026-12-17 from
  21:45 to 21:56 UTC, before E15's start (22:20 to 22:30 UTC).
- **The serving cost** is left out because the official summary averages it over test runs on two
  GPU types with different prices and speeds, so it describes neither. No hypothesis depends on
  it, and no per-GPU version is planned.

**Answers to the open questions.**
1. **Report E14 and E15 side by side?** Settled by the main-run decision: reported apart and never
   pooled; side by side only as a description, as in E15's record.
2. **Test the credit-rule lead directly?** Not run, by design: the main-run decision spent the
   budget on E15. Any such test is a new, pre-registered run. The verdicts do not depend on it.
3. **Does λ = 0.2 still need a run?** No: the main-run decision adopted λ = 1 in writing. On E14's
   games at c = 0.05, λ = 0.2 gives a distinct share of 0.07% in updates 1 to 20, about 20 times
   less than at λ = 1.
4. **New test games.** A standing rule for any later main run: play new test games, or say that
   E14 and E15 played these 500 first. None is planned.

The list of what this branch leaves open is in the central history, under "What
`feat/hyperparameter-tuning` leaves open, and why".
