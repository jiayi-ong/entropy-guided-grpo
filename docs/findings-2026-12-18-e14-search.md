# Findings: what E14's automatic search found (2026-12-18)

*Written before the official analysis ran. "Note added after the official analysis and the review
(2026-12-18)", at the end, says what is now known: what the real choice saw, the 18th run, and
the answers to the open questions.*

## Why this report exists

E14 has two parts. First, an automatic search (Bayesian optimization) for training settings
that make arm B learn. Second, a hidden paired test of H1 (arms I and B) at the setting the
search chose. The search tuned four settings:
- the move cost c (0.02 to 0.20);
- the learning rate (1e-5 to 1e-4);
- the KL weight β (0.01 to 0.10);
- the sampling temperature (1.0 to 1.3).

Each search run trains arm B for 60 updates. Its **score** is its greedy dev M after update 60,
minus the start's dev M of 8.84. Dev M is the mean number of moves over the 200 dev games, and a
loss counts as 21 moves. Lower is better, so a negative score means the run improved on the
start.

The search has ended, and the I-vs-B pairs are running now. Their results stay hidden until
`E14_analysis.ipynb` is run, once, after every session has stopped. This report covers **the
search runs only**. They are all arm B. It reads no I-vs-B data and says nothing about H1. It is
meant for planning: which settings learn, how sure that is, and what this search teaches about
running such searches.

**Sources.**
- `notebooks/experiments/E14_search_review.ipynb`, run locally on CPU on 2026-12-18 with its outputs
  saved. Every number below comes from one of its cells.
- A local copy of the 17 search runs. These are the zips in the search's Drive folder
  (`results/`), unzipped without their adapters into `temp/E14-search/`, which is not in git.
  - All 17 zips match the sha256 recorded when they were exported.
  - The first unzip of search-01 had lost 580 files of its training batches and logs. They were
    restored from its zip, and every folder now matches its zip.
- The four E12 runs that the search started from (`configs/experiments/search.json`).
- E13's two arm B runs at the default setting (seeds 1 and 2, commit `ee24aee`), which the search
  adds to its model.

## Summary

- **The search found no setting that beats the default.** The search's own model was refitted
  with all 17 runs.
  - It gives the default (c 0.05, learning rate 2e-5, β 0.04, temperature 1.0) the best
    predicted score: −0.43 moves.
  - The best searched setting that qualifies for the choice has only a **38%** chance of beating
    it. 80% was needed.
  - The answer is the same without search-17 or without E13's runs (38% to 42%).
  - The H1 test is running at the default, as the test runs' file names show.
- **Within these ranges, the settings matter little next to the luck of the seed.**
  - The model estimates the spread between seeds at **0.46 moves** and the size of the settings'
    effect at 0.31 moves.
  - Its length scales stayed at their prior value (about 0.5). The 17 runs hardly told it how the
    score changes across the space.
- **Most runs improved a little, by similar amounts.** 13 of the 14 finished runs ended below
  the start, from −0.20 to −1.26 moves.
- **The GPU type is tangled with the settings. Whether the GPU itself changes the scores is not
  settled.**
  - Observed (a fact of how the runs were done): the default's runs and the start (8.84) were all
    measured on T4s, while 15 of the 17 search runs ran on the L4. So comparing a searched
    setting with the default also compares the L4 with the T4.
  - Not statistically clear: the model puts the L4 0.21 moves lower than the T4, but with an sd
    of 0.16 (about a 92% chance that it is lower, short of a usual 95% bar). The two settings run
    on both types both did worse on the T4. With one T4 seed each, that is weak evidence: 2 of 2,
    one-sided p = 0.25.
  - So part of the L4 runs' gains may come from the GPU rather than the setting. The data neither
    confirm nor rule this out.
- **High learning rates are a gamble.** At 4e-5 and above, finished runs had about the same mean
  as below 2.5e-5 (−0.58 against −0.56 moves) but twice the spread (sd 0.51 against 0.24). All
  three runs that were stopped early had a high learning rate, and so did the one finished run
  that ended worse than the start.
- **Two ways runs failed.**
  - Early wrong guesses: 27 losses in search-05 and 18 in search-10.
  - A "stuck with 2 left" loop: the policy asks questions that cannot separate the last two
    candidates until it reaches the 20-move limit. search-12 lost 52 games this way at
    update 40.
  - The loop showed up at update 20 in all three runs of the setting that led the search, and in
    two low-learning-rate runs.
- **How runs improved: fewer losses and shorter wins, in about equal parts.** Play with 2
  candidates left barely changed. Every run still asks about 2 new questions per game there, and
  67% to 77% of them cannot separate the two.
- **Training signal.**
  - The reward's spread within a group grows with the move cost: 0.14 at c = 0.033 and 0.56 at
    c = 0.17.
  - Groups that hold both a win and a loss get rarer as the policy wins more: 9% to 28% of groups
    in updates 1 to 20, and 2% to 18% in updates 41 to 60.
- **The early stops look sound.** To reach the default's predicted score, the three stopped runs
  would have had to fall 1.1 to 2.9 moves in their last 20 updates. The largest fall any finished
  run made in that stretch was 1.0.
- **Cost.**
  - 16.2 GPU-hours, about $2.62 (an estimate).
  - The L4 did an update in 49 s, against 92 s on a T4. That makes a 60-update run cost about
    $0.16 on the L4 against $0.20 on a T4.

## What ran

| GPU | Finished | Stopped at update 40 | Runs |
|---|---|---|---|
| L4 (one session) | 13 | 2 (search-08, search-10) | 15 |
| T4 (one session) | 1 (search-15) | 1 (search-12) | 2 |

- The search planned 18 runs. Runs 1 to 6 covered the space evenly. Later runs took the setting
  with the highest expected improvement, and runs 9, 12 and 15 repeated the leading setting on
  a new seed.
- The downloaded results hold no run 18.
- Two settings have more than one search run:
  - the leading setting (c 0.109, learning rate 6.11e-5, β 0.0129, temperature 1.04): search-07
    and search-09 on the L4, and search-12 on the T4;
  - c 0.0826, learning rate 1.35e-5, β 0.0219, temperature 1.04: search-06 on the L4, and
    search-15 on the T4.

## What the search would choose (notebook section 2)

**Observed.** The rule that chose the setting for the H1 test (`choose_final`) considers only
settings with 2 finished seeds and at least 187 dev wins on average. Among those, it takes the
one with the best predicted score, but only if the model gives it at least an 80% chance of
beating the default. Run again on the local files, it gives:

| Scores the model saw | Chosen | Chance the best searched setting beats the default | Spread between seeds | L4 minus T4 |
|---|---|---|---|---|
| every run, with E13 | default | 38% | 0.46 | −0.21 (sd 0.16) |
| without search-17, with E13 | default | 39% | 0.47 | −0.20 (sd 0.16) |
| every run, without E13 | default | 41% | 0.49 | −0.21 (sd 0.16) |
| without search-17, without E13 | default | 42% | 0.51 | −0.19 (sd 0.16) |

Two inputs of the real choice are unknown here: whether the search read E13's runs from Drive,
and whether search-17 had finished when it chose. The table shows that neither changes the
answer.

The model's predictions (every run, with E13; a prediction is for a T4, without seed noise):

| Setting | Scores (GPU) | Predicted | sd | Chance it beats the default |
|---|---|---|---|---|
| **default:** c 0.05, 2e-5, β 0.04, T 1.0 | −0.74, −0.31, −0.615 (all T4: E12, E13) | −0.43 | 0.19 | — |
| c 0.082, 1.16e-5, β 0.063, T 1.11 | −0.725 (L4, search-17) | −0.42 | 0.24 | 49% |
| c 0.0826, 1.35e-5, β 0.022, T 1.04 | −0.655 (L4), −0.195 (T4) | −0.36 | 0.22 | 38% (the best that qualifies) |
| c 0.109, 6.11e-5, β 0.013, T 1.04 (the leader) | −0.945 (L4), −1.04 (L4), stopped (T4) | −0.28 | 0.20 | 27% |

A stopped run enters the model as a guess of its final score, with extra uncertainty. For
search-12 that guess is +2.17. The notebook lists every tried setting.

**Interpretation.**
- The simulation before the search expected it to gain about 0.46 moves over the default. In
  fact, the default is about as good as anything the search tried.
- The model's settings effect (0.31) is smaller than its seed spread (0.46), and its length
  scales did not move from the prior. Seventeen runs, mostly one seed per setting,
  cannot map a four-setting space with this much noise. This was a stated limit of the design.
- The leader's prediction (−0.28) sits well above its two L4 scores (−0.945 and −1.04). The
  model pulls it up for three reasons: its T4 run that broke down, the L4's offset, and its
  neighbours in the space.

## The L4 and the T4 (notebook section 3)

**Observed.**

| Setting | L4 runs | T4 run |
|---|---|---|
| c 0.0826, 1.35e-5, β 0.022, T 1.04 | −0.655 (search-06) | −0.195 (search-15) |
| the leader | −0.945, −1.04 (search-07, search-09) | +2.485 at update 40, stopped (search-12) |

- **How the runs were spread over the GPUs (a fact of the design).** The default's three runs,
  and the measurement of the start (8.84), were all on T4s. 15 of the 17 search runs ran on the
  L4, and most searched settings ran only there.
- **The model's estimate.** At the same setting, an L4 scores 0.21 moves lower than a T4, with an
  sd of 0.16.
  - That gives about a 92% chance that the L4 scores lower (88% to 92% across the four sets of
    scores in the previous section). It is short of a usual 95% bar.
  - The 95% band runs from −0.52 to +0.09 moves, so it includes no difference at all.
  - Before any run, the model was told to expect an offset within about 0.2 either way (sd 0.2,
    `GPU_OFFSET_SD` in `src/experiment_design/search_model.py`). The 17 runs narrowed that only
    to 0.16.
- **The two settings run on both types.**
  - At c 0.0826, the T4 run scored 0.46 moves worse. Two single runs of one setting differ by
    about 0.65 moves (sd) through the seed alone (0.46 × √2), so this gap is well within chance
    (z ≈ 0.7).
  - At the leading setting, the one T4 run broke down. With one T4 seed, a GPU effect cannot be
    told apart from a bad seed.
  - That both settings favour the L4 is 2 of 2: one-sided p = 0.25.
- **The start on the L4.** Every session measured the start on its own GPU and stopped unless it
  was within 0.25 of 8.84 (the start check in `E14_automatic_search.ipynb`). So the L4's start
  lies between 8.59 and 9.09. The exact value is printed in the session's output. It reaches
  Drive only when a session ends cleanly, and the search's `sessions/` folder is still empty.

**Interpretation.**
- The tangling is certain. A real difference between the GPUs is not: the evidence leans
  towards the L4 scoring lower, but it is not statistically significant. It is consistent with
  no difference, and with one of about half a move.
- If L4 runs do score about 0.2 lower at the same setting, the L4 runs' gains over the start
  shrink by that much, and so do their apparent gains over the default.
- The search's offset term exists for this. It lets the model put a difference shared by all
  L4 runs down to the GPU rather than to the L4 runs' settings.

## The spread grows with the learning rate (notebook section 4)

**Observed.** The tried learning rates leave a gap between 2.42e-5 and 4.25e-5. The runs were
split at that gap after seeing the data. Both bands include E12's and E13's runs.

| Learning rate | Runs | Finished | Mean | sd | Range | Stopped at update 40 (score then) |
|---|---|---|---|---|---|---|
| ≤ 2.5e-5 | 10 | 10 | −0.56 | 0.24 | −0.85 to −0.18 | none |
| ≥ 4e-5 | 13 | 10 | −0.58 | 0.51 | −1.26 to +0.43 | 3 (+0.69, +1.02, +2.48) |

- At the high rates the learning curves swing between measurements. Examples:
  - search-14: 7.60 at update 20, 9.25 at 40, 8.26 at 60;
  - search-09: 9.10, then 7.93, then 7.80.
- At the low rates the curves fall slowly and steadily.
- The other three settings also differ within a band, so a band's spread is not seed noise
  alone.

**Interpretation.**
- A higher learning rate takes bigger steps. Here those steps sometimes found the best scores of
  the search and sometimes broke play.
- The search's model has one seed spread for every setting (Eq. E14.4). So it reads a collapse
  at a high rate as noise. It also cannot say that a high rate is riskier, only that it is
  uncertain.
- For a main run, or for a pair in the H1 test, risk matters as much as the mean. One collapsed
  run in a pair adds a large difference that has nothing to do with the arms.

## How runs improved, and how they failed (notebook section 5)

**How dev M splits.** With W wins of m moves on average and L losses, the change from the start
splits exactly:

ΔM = (L − L₀)(21 − m₀)/200 + W(m − m₀)/200.

The first part comes from losing fewer games, and the second from shorter wins. The start has
W₀ = 191 wins and m₀ = 8.27 moves per win.

**Observed.**

| Run | Learning rate | Wins | Moves per win | ΔM from losses | ΔM from win length |
|---|---|---|---|---|---|
| search-03 (best score) | 7.0e-5 | 200 | 7.59 | −0.57 | −0.68 |
| search-07, search-09 (leader, L4) | 6.1e-5 | 200, 200 | 7.90, 7.80 | −0.57, −0.57 | −0.37, −0.47 |
| search-02 | 2.4e-5 | 191 | 7.38 | 0.00 | −0.85 |
| search-04, 06, 16, 17 (low rate, L4) | 1.2e-5 to 1.4e-5 | 194 to 197 | 7.72 to 7.99 | −0.19 to −0.38 | −0.27 to −0.53 |
| search-15 (low rate, T4) | 1.4e-5 | 196 | 8.39 | −0.32 | +0.12 |
| search-05 (finished worse) | 8.5e-5 | 173 | 7.44 | +1.15 | −0.72 |

How the runs failed. An *early guess* is a wrong guess made while 2 or more candidates were
still possible. A *move-limit* loss is a game that reached 20 moves without guessing.

| Run | Early-guess losses at 20 / 40 / 60 | Move-limit losses at 20 / 40 / 60 |
|---|---|---|
| search-02 (c 0.166) | 0 / 4 / 3 | 13 / 6 / 6 |
| search-07 (leader, L4) | 4 / 1 / 0 | 10 / 0 / 0 |
| search-09 (leader, L4) | 0 / 9 / 0 | 24 / 0 / 0 |
| search-12 (leader, T4) | 1 / 0 / — | 27 / 52 / — |
| search-15 (c 0.0826, T4) | 3 / 2 / 4 | 12 / 4 / 0 |
| search-05 (T 1.3, 8.5e-5) | 12 / 7 / 27 | 0 / 0 / 0 |
| search-10 (stopped) | 19 / 18 / — | 0 / 0 / — |

- No other run had a move-limit loss.
- In the move-limit games the policy repeats itself a lot: search-12 averaged 3.0 repeated
  questions per game at update 40, against 0.0 to 0.5 in most runs.
- Loops happened in 5 of the 13 runs with c ≥ 0.08 and in none of the 4 runs with c < 0.08. Runs
  with a loop at update 20 had few early-guess losses then (0 to 4). The other runs had 1 to 19
  (median 6).
- With 2 candidates left, every run asks 1.7 to 2.5 new questions per game, and 67% to 77% of
  them cannot separate the two. This share hardly differs between runs that improved a lot and
  runs that did not.

**Interpretation (hypotheses, not tested here).**
- **The loop.**
  - A move-limit loss and an early-guess loss earn the same reward (−21c), so the reward
    cannot tell them apart.
  - With per-game credit, a lost game pushes down every move in it, the final wrong guess
    included.
  - One reading: a strong push away from guessing, from a high learning rate, a low β or a high
    c, overshoots into not guessing at all. The same reward then corrects it, as search-07 and
    search-09 did by update 60. In search-12 the correction did not come within 40 updates.
  - The few runs and the post-hoc counts above are consistent with this but do not test it.
- **Play with 2 candidates left.** It stayed as wasteful as at the start (E4 saw 74.5% of
  questions with 2 left rule nothing out, in sampled play). Per-game credit gives every move of a
  game the same advantage, so it cannot single out these questions.
  `docs/findings-2026-12-16-step-level-credit.md` makes the same point. That is the motivation
  for the per-move credit that E15 uses.

## Training signal (notebook section 6)

**Observed.** These come from the 32 training games each update saved, in 8 groups of 4. The
batch rewards match the mean reward that the trainer logged, in every run.
- **Groups with a win and a loss.** Updates 1 to 20: from 8.8% of groups (search-10) to 27.5%
  (search-09). Updates 41 to 60: from 1.9% (search-03) to 17.5% (search-04). They fall as the
  policy wins more.
- **Reward spread within a group.** In updates 1 to 20 it rises with the move cost: 0.14 at
  c = 0.033 (search-01), 0.26 to 0.45 at c ≈ 0.08 to 0.11, and 0.56 at c = 0.166 (search-02).
  The trainer's mean absolute advantage per token follows it closely.
- **Temperature.** The two runs at temperature 1.26 and 1.3 had 25% to 26% mixed groups early
  on. Runs near 1.0 ranged from 9% to 28%. No clear trend.

**Interpretation.**
- A higher move cost makes the reward differences between wins of different lengths larger, so
  every group carries more signal. That is the reason a higher c was in the space.
- The larger signal did not turn into clearly better scores within 60 updates: the model cannot
  tell the move costs apart.

## The early stops (notebook section 7)

**Observed.**
- The stop rule assumed the change from update 40 to 60 has a mean of −0.31 and an sd of 0.45
  (from E12's four runs).
- The 14 finished runs had a mean of −0.18 and an sd of 0.47, ranging from −1.02 to +0.68.
- To reach the default's predicted score (−0.43), the stopped runs would have needed falls of:
  - 1.12 moves (search-08);
  - 1.44 (search-10);
  - 2.91 (search-12).

**Interpretation.**
- The rule's assumed spread was about right, and its mean was slightly optimistic.
- None of the three stopped runs was likely to come back, so stopping them saved about 20
  updates each without losing a likely winner.

## Time and cost (notebook section 8)

| GPU | Runs | GPU-hours | Dollars (estimate) | Minutes per finished run | Seconds per update | Largest memory reserved |
|---|---|---|---|---|---|---|
| L4 | 15 | 13.4 | 2.28 | 56 | 48.7 | 21.2 GiB |
| T4 | 2 | 2.8 | 0.34 | 103 | 91.9 | 14.2 GiB |

- PyTorch allocated at most 6.9 to 8.0 GiB in every run. The larger "reserved" figure is
  PyTorch's cache.
- The cost is hours × Colab units per hour (1.19 on a T4, 1.71 on an L4) × $0.0999 per unit. It
  leaves out each session's setup and checks.

**Interpretation.** Per update, the L4 is 1.9 times as fast as a T4 at 1.4 times the price per
hour. So a run costs less on the L4, provided the start is checked on it (see the L4 and T4
section).

## Limits

- **Search runs only.** Nothing here concerns H1 or arm I.
- **Few runs, little power.**
  - 17 runs over four settings, and most settings have one seed.
  - Only two settings have a run on each GPU type, with one T4 seed each.
  - Every claim is "within 60 updates".
- **One start, measured on T4s.** Every score is measured from 8.84, as the search did. The
  start on the L4 is not in these files.
- **Groupings chosen after seeing the data.** The learning-rate bands, the c ≥ 0.08 count, and
  the reading of the loop are descriptive.
- **Selection.** All runs were scored on the same 200 dev games, and the search kept the best,
  so the best scores here are too good on average. The H1 test does not have this problem: it
  uses new seeds and the test games.

## Open questions for the team

1. **What is the start's dev M on the L4?** It is printed near the top of session bf3f41's
   Colab output ("The start's dev M is …"). Reading it there before Colab ends that session
   would show directly how differently the L4 plays the start. It would not settle how trained
   runs differ.
2. **Should the main runs stay below 2.5e-5?** Nothing here argues for moving off the default.
   The high rates gave the best and the worst runs.
3. **Does the stuck-with-2 loop appear in E15's runs with per-move credit (M4)?** Move-limit
   losses at update 20 would show it early.
4. **For any later search:** the seed spread should be allowed to differ with the learning rate.
   Or the learning rate could be fixed and the other settings searched. Settings could also be
   repeated on more seeds before trusting the model.

## Note added after the official analysis and the review (2026-12-18)

This report was written while the I-vs-B pairs ran. Since then the official `E14_analysis.ipynb`
has run once, on Colab (2026-12-18, 21:12 UTC; its output is in the record folder,
`results/experiments/iteration-3-memory-and-curve/E14-c43aa2b-f21c0a69-pilot/analysis/`), and three
reviewers who had not written this report checked E14. The text above is unchanged; this note
adds what is now known.

**The official analysis agrees.** Its `comparison.csv` gives the same scores and statuses for all
17 search runs as the local copy read here. It chose the default, with a spread between seeds of
0.46 moves and an L4 offset of −0.21 (sd 0.16), as this report's first row.

**What the real choice saw.** The "two inputs of the real choice" that section 2 calls unknown are
now known. The search chose on 2026-12-17 at 21:43 UTC, and search-17 ended at 22:33, so the choice
did not see search-17. It did see E13's two runs. The recorded chance, 0.386, matches only the
table's second row (without search-17, with E13), to seven digits. So the 39% in the record and in
the central history is the real choice. The 38% in this report's summary is the refit with every
run. `E14_analysis.ipynb` prints that refit (with 17 runs) next to the recorded 39% without saying
that they differ.

**The 18th run.** "The downloaded results hold no run 18" was true of the local copy. The official
analysis lists search-18 (a repeat of search-16's setting, on a T4) as incomplete at update 20. The
run notebook's card says that runs still training at the choice are finished and saved, but the
code does not finish them, so search-18 stayed there. Had it finished, the choice would still have
been the default: refitting the model with any score from −1.5 to −0.2 for it gives at most a 75%
chance, against the 80% needed.

**Corrections.**
- **The L4 offset's prior.** "Within about 0.2 either way (sd 0.2)" should read: an sd of 0.2, so
  within about 0.4 either way at 95%, as the central history says.
- **E13's runs** were made at commit `17ab8db`. `ee24aee` is the commit that recorded them.
- **The H1 test** is no longer running. Its result is in `docs/findings-2026-12-18-e14-h1-test.md`:
  no gain as large as 10%.

**Answers to the open questions.**
1. **The start's dev M on the L4** was not recovered: session bf3f41's Colab output was not saved.
   The start check bounds it to 8.59 to 9.09. No verdict needs it: the test of H1 compares the arms
   within a GPU type, and its start was measured on a T4.
2. **Stay below 2.5e-5?** The main run used 2e-5 (`docs/decision-2026-12-17-main-run.md`), and
   nothing here argues for moving.
3. **The stuck-with-2 loop under M4** is not needed for any verdict. E15's zips can show it
   (move-limit losses at update 20) if anyone wants it.
4. **For any later search** (none is planned), these stay as lessons: let the seed spread differ
   with the learning rate, or fix the learning rate and search the rest, and repeat settings on
   more seeds before trusting the model.
