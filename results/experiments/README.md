# The exploratory runs: a central history

This document tells the full story of the exploratory runs: why each run was made, what it
showed, why its settings were kept or changed, and why the direction changed between
iterations. It is written for a researcher who wants to audit the project without having taken
part in it. It is meant to be read on its own; every claim links to the run record or document
that holds the details.

Status as of **2026-12-18**: every planned run is finished, and iteration 3 is closed. H1 was tested
twice, with different answers, reported apart and never pooled. E15, the main run, credits the
bonus per move and finds H1 supported, just at its 10% bar. E14 credits it per game and finds no
gain as large as 10%. H2 reaches its bar in neither half (E15). Section 7 ends with
[what iteration 3 found](#what-iteration-3-found-and-what-it-leaves-open). To run or check an
experiment, see [`docs/REPRODUCING.md`](../../docs/REPRODUCING.md).

**Folder names.** Until 2026-12-18 the folders `notebooks/experiments/`, `results/experiments/` and
`configs/experiments/` were called `explore`. The run records, the executed notebooks and links to
a past commit keep the old name: read `explore` there as `experiments`.

**Contents**
1. [How to read this document](#1-how-to-read-this-document)
2. [The project in one page](#2-the-project-in-one-page)
3. [Timeline of every run](#3-timeline-of-every-run)
4. [The current design, and where each setting came from](#4-the-current-design-and-where-each-setting-came-from)
5. [Iteration 1: the initial design, before the candidate hint](#5-iteration-1-the-initial-design-before-the-candidate-hint)
6. [Iteration 2: the candidate hint](#6-iteration-2-the-candidate-hint)
7. [Iteration 3: memory at the cap, and the flat learning curve](#7-iteration-3-memory-at-the-cap-and-the-flat-learning-curve)
8. [Threads that run across the iterations](#8-threads-that-run-across-the-iterations)
9. [Open questions and hypotheses](#9-open-questions-and-hypotheses)
10. [Re-running a past run](#10-re-running-a-past-run)
11. [Glossary](#11-glossary)
12. [Appendix A: settings changed by each run](#appendix-a-settings-changed-by-each-run)
13. [Appendix B: how to add a run to this document](#appendix-b-how-to-add-a-run-to-this-document)

## 1. How to read this document

**Where the details live.** Each run that informed a decision has its own folder,
`iteration-<N>-<slug>/<run folder name>/`. A run folder name has the form
`E#-<start time in UTC>-<commit>-pilot`. Runs that span several sessions are named by their
code and settings instead: `E#-<commit>-<settings fingerprint>-pilot` (E13, E14), or `-main`
for the main run (E15). The folder holds:
- `decision.md`, the decision record. It states what was observed, what it means, other
  explanations, the decision, and how confident we are. Since 2026-12-15 every record ends with a
  dated section, "Added in the records review", that says why the run was made and corrects or
  completes the record where needed;
- `summary.json` (predictions, gates and proposed values), `config.json` (every setting the
  run used) and `environment.json` (commit, packages, GPU);
- the figures and the small raw files the record cites;
- the executed notebook, `notebook.ipynb`.

Two folders differ. E14 was run by several sessions, so its `config.json`, `environment.json` and
executed notebook are those of its official analysis, in `analysis/<run>/`. `E12-joint-analysis/`
is not a run: it holds the script that compares E12's four runs, and its output.

The large raw files stay in each run's zip on the shared Drive folder, at
`egrpo-shared/E#/<run folder name without the E# prefix>.zip`.

**Words used for a run's status.**
- *Of record:* its decision was applied, and still holds unless a later run replaced it.
- *Superseded:* a later run, named in the text, replaced its decision.
- *Crashed:* it stopped before writing its record, but its saved files informed a decision.
- *Not kept:* it has no folder here, usually because no decision was written. It is listed so
  that the count of runs is complete. Its files are in its Drive zip.
- *Diagnostic:* a run of E10, E11 or E12. It decides no setting. Its record names the next step.
- *Test of H1:* the second part of E14, a paired test whose setting, seeds, games and verdict
  rule were fixed before its first pair. It decides no setting; its verdict goes to the team.
- *Main run:* E15. It decides no setting either. Its record states the verdicts on H1 and H2.

**How to read a result.** Every exploratory run is a *pilot*: one seed, short, and designed to
set the design. Its numbers set the next step. They are **not** effect estimates, and none of
them is evidence for or against the project's hypotheses (H1 and H2, below). There are two
exceptions. E15 is the main run: its verdicts are the project's evidence on H1 and H2, at its
setting. E14 is built to help answer H1 as well: its search runs are pilots, and its second part
is a test of H1 whose setting, seeds, games and verdict rule are fixed before its first pair
(E14's entry in section 7 says what it can claim). In this document,
"we saw" marks an observation, and "this suggests" or "a likely reason" marks an
interpretation.

**How to trace a setting.**
1. Find the setting in the `provenance` map of `configs/experiments/shared.json`, or in any later
   run's `config.json`. It names the iteration and the run (or design document) that last set
   or confirmed it.
2. Read that run's entry in this document, then its `decision.md`.
3. Settings missing from `provenance` are initial design values that no run has changed
   (`notebooks/experiments/README.md`, sections 4 and 7).

**The review behind this document.** The records were reviewed on 2026-12-15:
[`docs/findings-2026-12-15-explore-records-review.md`](../../docs/findings-2026-12-15-explore-records-review.md).
That report scores each folder and lists what could and could not be recovered.

## 2. The project in one page

**The question.** Assistants often need to ask useful questions before they decide. The project
studies this skill in a Twenty Questions game. A small language model (Qwen2.5-1.5B-Instruct)
must find a hidden animal among 16 candidates within 20 moves. It does so by asking yes/no
questions from a fixed list of 21, then naming one candidate (the *guess*). A correct guess
wins, and a wrong guess loses. The model is trained with GRPO, a reinforcement-learning method
that compares several plays of the same game with each other.

The research question asks whether a reward for reducing uncertainty early (an *information
bonus*) makes the model deduce more efficiently on unseen games than a reward that already pays
for winning quickly.

**The five reward arms.** An *arm* is one reward design. The arms differ only in their reward.
- **B, speed:** 1 for a win, minus a move cost c for every move. This is the reference.
- **I, information:** B plus a bonus for the uncertainty each question removes, paid more for
  early moves (discount δ = 0.95; weight λ = 0.2 in the pilots, and 1 in E13, E14 and E15).
- **U, undiscounted:** like I, but without the discount.
- **S, shuffled:** like I, but the bonuses are shuffled among the games of a group. This is a
  control: if S does as well as I, the gain comes from extra reward variation, not from
  information.
- **T, success only:** 1 for a win.

**The hypotheses**, for the main runs, not the pilots:
- **H1:** compared with B, the bonus (arm I) lowers the failure-penalized moves M (the moves
  of a win, or 21 for a loss) by at least 10%, while the win rate falls by at most 2 points.
- **H2:** the bonus also lowers the area under the learning curve, and the discounted bonus (I)
  beats the undiscounted one (U).

**What the exploratory notebooks are for.** Before the main runs, many settings are unknown:
- whether the model fits a free T4 GPU, and what one update costs;
- the move cost, and the warm start (the fine-tuned model RL begins from);
- the reward scaling, and the run length.

Several assumptions are also untested: that the reward has no exploit, that RL has room to
improve, and that the rollout code is exact. Each notebook settles one question. It writes its
predictions, its gates (pass/fail conditions) and its decision rule before it runs, saves its
raw data, and ends with a decision record. The design, and why each notebook exists, are in
[`notebooks/experiments/README.md`](../../notebooks/experiments/README.md).

**The notebooks.**

| Notebook | Question | Decides |
|---|---|---|
| E1 | Does the model fit a T4, and what does an update cost? | model, memory settings, time per update |
| E2 | Do the five rewards score games correctly and resist exploits? What is c? | the move cost c |
| E3 | Which warm start plays validly and still leaves room to improve? | the warm start |
| E4 | Is one GRPO update correct? Which scaling, loss and group size? | update settings |
| E5 | Does each arm move the policy as designed, without exploits? | freezes the rewards and evaluation |
| E6 | How many updates should a main run have? | run length |
| E7 | Is the cached rollout driver fast and exact? | the rollout driver (code) |
| E8 | How much do seeds disagree, and how many does the main design need? | seeds per arm (never run; section 9) |
| E10, E11 | Where is the learning signal, and what would raise it? | nothing (diagnostic) |
| E12 | Does arm B learn in 60 real updates, at a higher learning rate or a re-priced move cost? | nothing (diagnostic) |
| E13 | Does M4, the per-move credit, improve learning and separate arms I and B in real training, over three training seeds? | nothing (diagnostic; its outcome goes to a team decision on the trainer's credit rule). Closed at its partway check on 2026-12-17 |
| E14 | Which training settings make arm B learn (an automatic search)? At the chosen one, does the information bonus save at least 10% of the moves (H1)? | nothing: the search chose the default, which the main run already uses; its test of H1 found no gain as large as 10% (2026-12-18) |
| E15 | The main run: do H1 and H2 hold with M4 credit in arms B, I and U, at E13's setting? | nothing; it gave the verdicts on H1 and H2 (2026-12-18: H1 supported; H2 no gain as large as the bar, in both halves) |

## 3. Timeline of every run

Times are UTC. "It." is the iteration. Runs that were not kept are in *italics*. Documents
that changed the direction are listed in their place.

| Date | It. | Run or document | Question in short | What it showed, in one line | Status |
|---|---|---|---|---|---|
| 12-07 01:44 | 1 | *E1 `…014446Z-a26d06a`* | fit and cost | Ran without clearing the memory cache between stages (reserved memory reached 97–99%); its out-of-memory gate failed; no decision written | not kept |
| 12-07 02:14 | 1 | *E1 `…021433Z-a26d06a`* | fit and cost | Fit with checkpointing (66%). The update without checkpointing ran out of memory, against the memory formula's prediction, so the formula was corrected (`5b43cec`) | not kept |
| 12-07 03:10 | 1 | [E1 `…031047Z-93f24be`](iteration-1-pre-hint/E1-20261207T031047Z-93f24be-pilot/) | fit and cost | 1.5B fits with checkpointing; about 88 s per update | of record |
| 12-07 04:38 | 1 | [E3 `…043814Z-977af7b`](iteration-1-pre-hint/E3-20261207T043814Z-977af7b-pilot/) | warm start | Greedy SFT start chosen, but it ignores the answers and wins 6 of 64 | superseded by it. 2's E3 |
| 12-07 13:43 | 1 | *E8 (DPO) `…134304Z-6fe3baf`* | can offline preferences teach question choice? | No: probe EIG fell by 0.031 | not kept; notebook retired |
| 12-07 14:01 | 1 | *E2 `…140109Z-6fe3baf`* | reward checks, 400 games | Gates passed; same failed predictions as the next run | not kept |
| 12-07 14:32 | 1 | [E2 `…143225Z-a3aefb5`](iteration-1-pre-hint/E2-20261207T143225Z-a3aefb5-pilot/) | reward checks, 2,000 games | Rewards correct and safe; c = 0.01 | of record |
| 12-07 15:07 | 1 | *E4 `…150735Z-1885ccc`* | update audit | The start wins about 6% of sampled games; rules did not fit; log-prob gate failed | not kept |
| 12-07 16:29 | 1 | [E4 `…162909Z-1471ce9`](iteration-1-pre-hint/E4-20261207T162909Z-1471ce9-pilot/) | update audit | Update correct; no scaling, dr_grpo; 80 updates changed nothing | superseded by it. 2's E4 |
| 12-07 20:18 | 1 | [E5 `…201810Z-9811dad`](iteration-1-pre-hint/E5-20261207T201810Z-9811dad-pilot/) | arm pilot | Only arm I changed its questions; no arm played better | of record |
| 12-07 22:51 | 1 | [E7 `…225105Z-1dc9167`](iteration-1-pre-hint/E7-20261207T225105Z-1dc9167-pilot/) | rollout driver | Cached driver 4× faster and exact within fp16 noise | of record |
| 12-07 23:23 | 1 | [E6 `…232307Z-1dc9167`](iteration-1-pre-hint/E6-20261207T232307Z-1dc9167-pilot/) | run length | No learning curve in 146 updates | superseded by it. 2's E6 |
| 12-08 22:29 | 1 | [E5 `…222936Z-1dc9167`](iteration-1-pre-hint/E5-20261208T222936Z-1dc9167-pilot/) | learning-rate probe at 1e-4 | Arm I's questions changed clearly; still no better play | superseded before it was applied |
| 12-08 | 1→2 | [Decision: the candidate hint](../../docs/decision-2026-12-08-candidate-hint.md) | — | Show the model which candidates are still possible | opened iteration 2 |
| 12-09 05:10 | 2 | *E1 `…051041Z-3440aa4`* | memory at new token limits | Fit, but its controller games had no hint; no decision | not kept |
| 12-09 06:05 | 2 | [E3 `…060547Z-3440aa4`](iteration-2-candidate-hint/E3-20261209T060547Z-3440aa4-pilot/) | warm start with the hint | Wins 124 of 128; the weakness is now question choice | of record |
| 12-09 07:47 | 2 | [E4 `…074737Z-163ad0f`](iteration-2-candidate-hint/E4-20261209T074737Z-163ad0f-pilot/) | update audit with the hint | Start wins 93%; 80% of groups all won; settings confirmed | of record |
| 12-09 11:03 | 2 | [E5 `…110333Z-6bc671a`](iteration-2-candidate-hint/E5-20261209T110333Z-6bc671a-pilot/) | arm pilot with the hint | Gates pass, rewards frozen; no evidence the bonus steers questions | of record |
| 12-13 17:01 | 2 | [E6 `…170153Z-6bc671a`](iteration-2-candidate-hint/E6-20261213T170153Z-6bc671a-pilot/) | run length with the hint | Out of memory at update 140; flat curve again | crashed |
| 12-13 | 2 | [Findings: E6's out-of-memory crash](../../docs/findings-2026-12-13-e6-oom.md) | — | One very long game sets the memory of a whole update | led to the next E1 |
| 12-13 22:09 | 2 | [E1 `…220954Z-c951065`](iteration-2-candidate-hint/E1-20261213T220954Z-c951065-pilot/) | worst-case update | At micro-batch 4 the worst case does not fit | of record |
| 12-13 23:55 | 3 | [E1 `…235542Z-2f433a1`](iteration-3-memory-and-curve/E1-20261213T235542Z-2f433a1-pilot/) | micro-batch 2 | Fits at 73.5% of the T4 | of record |
| 12-13 | 3 | [Findings: the flat curve](../../docs/findings-2026-12-13-flat-curve.md) | — | E4, E5 and E6 did not learn; diagnose before changing a setting | led to E4's gradient check |
| 12-14 02:00 | 3 | *E4 `…020006Z-f9b0c70`* | gradient check | Stopped at a false alarm in a weight check | not kept |
| 12-14 02:53 | 3 | [E4 `…025334Z-82bfe64`](iteration-3-memory-and-curve/E4-20261214T025334Z-82bfe64-pilot/) | gradient check | ρ₈ = 0.13: updates are mostly noise; arms I and B nearly identical | of record |
| 12-13/14 | 3 | [Findings: arm separation](../../docs/findings-2026-12-13-arm-separation.md) | — | At the hint start the bonus mostly repeats success and speed | informs the team decision |
| 12-14 | 3 | [Literature review](../../docs/findings-2026-12-14-literature-review-no-learning.md) | — | Most consistent advice: give each move its own credit | led to the per-move screens |
| 12-15 05:14 | 3 | [E10 `…051411Z-8ec6b5c`](iteration-3-memory-and-curve/E10-20261215T051411Z-8ec6b5c-pilot/) | signal screen, saved data | Filtering to groups with a win and a loss looks promising; only PODS separates I and B | diagnostic |
| 12-15 05:18 | 3 | [E11 `…051847Z-8ec6b5c`](iteration-3-memory-and-curve/E11-20261215T051847Z-8ec6b5c-pilot/) | signal screen, real gradients | No lever reaches ρ₈ = 0.5; T = 1.3 with filtering is best (0.23). Its edge over T = 1.0 did not replicate in the second run | diagnostic |
| 12-15 20:11 | 3 | [E10 `…201144Z-906ab6b`](iteration-3-memory-and-curve/E10-20261215T201144Z-906ab6b-pilot/) | per-move credit, saved data | Neither method separates I and B | diagnostic |
| 12-15 20:31 | 3 | [E11 `…203138Z-ac4acad`](iteration-3-memory-and-curve/E11-20261215T203138Z-ac4acad-pilot/) | per-move credit, real gradients | Neither method raises ρ₈ or separates I and B; on the same games, T = 1.0's ρ₈ came out 0.125, not the first run's 0.005 | diagnostic |
| 12-16 02:41 | 3 | [E10 `…024151Z-12802a7`](iteration-3-memory-and-curve/E10-20261216T024151Z-12802a7-pilot/) | reward forms, saved gradients | A larger move cost aims updates more at wasted questions but makes them less consistent; two draws were too few to decide; every bonus form separates at its largest safe weight | diagnostic |
| 12-16 03:17 | 3 | [E11 `…031700Z-a4b8da0`](iteration-3-memory-and-curve/E11-20261216T031700Z-a4b8da0-pilot/) | one more draw for E10 | 96 games at T = 1.0: arm B's ρ₈ = 0.153; on the 48 shared games 0.084, between the first two draws | diagnostic |
| 12-16 05:29 | 3 | [E10 `…052915Z-8e08f69`](iteration-3-memory-and-curve/E10-20261216T052915Z-8e08f69-pilot/) | reward forms, three draws | A larger move cost aims updates more at wasted questions on every draw; whether they still add up was inconclusive (draw 3's extra games set the verdict); question quality and the waste penalty separate in every fold | diagnostic |
| 12-16 | 3 | *Filtered training: notebook `E12_filtered_training`, on the branch `personB/e12-filtered-training` (`3ccd73d`)* | does training arm B only on groups with a win and a loss make it learn? (70 updates) | Built, not run, and not merged. The GPU probe of c and the learning rate took the number E12 and ran the same day (next row) | not run |
| 12-16 06:55 | 3 | [E12 `…065529Z-16b1896`](iteration-3-memory-and-curve/E12-20261216T065529Z-16b1896-pilot/) | arm B in real training: the control (c = 0.01, 2e-5) | No learning by the rule (dev M −0.18, −0.55 to +0.18); the policy moved toward fewer early guesses (losses 9 to 3), not fewer wasted questions | diagnostic |
| 12-16 | 3 | [Findings: per-move credit revisited](../../docs/findings-2026-12-16-step-level-credit.md) | — | M1 and M2 kept each game's outcome in every move's credit; M4 uses the policy's own state values instead | led to E10's fifth run |
| 12-16 08:36 | 3 | [E10 `…083601Z-add056b`](iteration-3-memory-and-curve/E10-20261216T083601Z-add056b-pilot/) | state-value credit (M4), saved data | With 2 left, M4 gives a deciding question +0.165 and a wasted one −0.010, with little spread; only arm I scored against arm B's values separates (0.083); a move budget does not; one gate failed on 21 moves in rare states | diagnostic; re-run with rare states pooled |
| 12-16 09:08 | 3 | [E12 `…090854Z-16b1896`](iteration-3-memory-and-curve/E12-20261216T090854Z-16b1896-pilot/) | arm B in real training at 1e-4 (c = 0.01) | No learning by the rule (dev M +0.06, −0.40 to +0.51); fewer early guesses, but longer wins and more wasted questions; at updates 20 and 40 greedy play lost 10 to 11 games at the move limit; KL 0.012, below the predicted 0.02 | diagnostic |
| 12-16 09:16 | 3 | [E10 `…091658Z-40e48bb`](iteration-3-memory-and-curve/E10-20261216T091658Z-40e48bb-pilot/) | state-value credit (M4), rare states pooled | Pooling 13 to 15 changed nothing the fifth run concluded: every gate passes, and the distinct shares move by less than 0.0004 (`sv_task` 0.083, `sv_own` 0.002) | diagnostic |
| 12-16 18:03 | 3 | [E11 `…180348Z-f818244`](iteration-3-memory-and-curve/E11-20261216T180348Z-f818244-pilot/) | state-value credit (M4), real gradients | M4 about doubles ρ₈ (0.063 to 0.127 for arm B), but the paired gain's interval contains 0 at 48 games; in real gradients it does not separate I and B (`sv_task` 0.0039, against 0.083 from advantages); by the committed rule, M4 is set aside | diagnostic |
| 12-16 19:42 | 3 | [E12 `…194257Z-16b1896`](iteration-3-memory-and-curve/E12-20261216T194257Z-16b1896-pilot/) | arm B in real training at c = 0.05 (2e-5) | Learns by the rule (dev M −0.74, −1.19 to −0.30; against the control −0.56), mostly from shorter greedy wins; sampled play did not improve and wasted questions with 2 left did not fall | diagnostic |
| 12-16 21:56 | 3 | [E12 `…215608Z-16b1896`](iteration-3-memory-and-curve/E12-20261216T215608Z-16b1896-pilot/) | arm B in real training at c = 0.05 and 1e-4 | No learning by the rule (dev M −0.49, −0.94 to −0.05, after +1.09 at update 20); sampled play improved (−1.01), the only setting where it did; wasted questions with 2 left did not fall. With all four settings run, the card's table names re-pricing as the lever | diagnostic |
| 12-17 03:50 | 3 | [E13 `17ab8db-818f76f0-pilot`](iteration-3-memory-and-curve/E13-17ab8db-818f76f0-pilot/) | M4 in real training, three seeds per cell (stage 1: the six per-game runs) | Stopped at the partway check, before any M4 run: runs of one cell spread 0.36 moves in dev M and 0.029 bits in E, so three seeds settle neither test (7 and 13 needed). Per-game training at c = 0.05 lowered dev M by 0.53 on average (−1.10 to +0.05 over seeds); the same seed does not repeat a run | diagnostic; stopped at the check |
| 12-17 08:47 | 3 | [E14's search, `c43aa2b-f21c0a69-pilot`](../../docs/findings-2026-12-18-e14-search.md) | which settings make arm B learn (an automatic search) | 17 scored runs of arm B (an 18th was left at update 20): no searched setting beats the default by the rule (a 39% chance when the search chose, from 16 runs and E13's two, 80% needed), so the test of H1 ran at the default (c 0.05, 2e-5, β 0.04, T 1.0) | diagnostic |
| 12-17 | 3 | [Decision: the main run](../../docs/decision-2026-12-17-main-run.md); [decision: per-move credit](../../docs/decision-2026-12-17-step-level-credit.md) | — | E13 is closed at its check, with no stage 2. The main run, E15, tests H1 and H2 with M4 credit in arms B, I and U (4, 4 and 2 seeds, 60 updates at c = 0.05 and 2e-5), in about 18 T4-hours | decided; E15 pre-registered |
| 12-17 21:45 | 3 | [E14's test of H1, `c43aa2b-f21c0a69-pilot`](iteration-3-memory-and-curve/E14-c43aa2b-f21c0a69-pilot/) | H1: does the bonus (λ = 1, per-game credit) save at least 10% of the moves on the test games? | 10 pairs: **no gain as large as 10%** (D −0.056, −0.323 to +0.212; bar 0.848), from the official analysis and a review that agrees. Both arms beat the start by about 0.5 moves; in training only about 1.4% of arm I's advantage differed from arm B's | test of H1 |
| 12-17 22:18 | 3 | [E15 `f8c706a-d29714d5-main`](iteration-3-memory-and-curve/E15-f8c706a-d29714d5-main/) | the main run: H1 and H2 with M4 credit (arms B, I and U, at 4, 4 and 2 seeds) | H1 supported: arm I's test M is 0.89 moves below arm B's (0.63 to 1.16; bar 0.82), just at the bar's 10%. H2 no gain as large as the bar in both halves (the first narrowly): arm I's lead on the dev curve comes late, and no measure separates arm U from arm I. Arms I and U moved 3 to 4 times further from the start (KL). E14, with per-game credit, found no gain as large as 10% (reported apart) | main run |

E8 (seed variance) was never run. It would have sized the main runs; E13 measured the seed spread
instead, and the main-run decision used that. E7 ran only once, in iteration 1.

## 4. The current design, and where each setting came from

This is the state of `configs/experiments/shared.json`, last changed on 2026-12-13 (iteration 3).
"Source" is the run or document that last set or confirmed the value. The file holds the design
of the pilots. **E13, E14 and E15 used other values for some settings:** the second table, below,
lists them.

| Setting | Value | Source | Why this value |
|---|---|---|---|
| `environment.show_remaining` (the candidate hint) | true | [hint decision](../../docs/decision-2026-12-08-candidate-hint.md) (it. 2) | Without it the model ignored the answers and won only by chance. With it, wins depend on asking good questions |
| `model.max_completion_length`, `model.max_context_tokens` | 1,360 and 2,440 tokens | hint decision (it. 2) | The hint adds a line after every move. The longest possible game needs 1,344 completion tokens |
| `model.name`, `model.revision` | Qwen2.5-1.5B-Instruct, pinned | [E1 it. 3](iteration-3-memory-and-curve/E1-20261213T235542Z-2f433a1-pilot/) | The abstract's model fits a free T4 with checkpointing at micro-batch 2 |
| `model.fallback_revision` | Qwen2.5-0.5B, pinned | E1 it. 3 | The fallback model; it does not solve the memory problem (E1 it. 2) |
| `model.gradient_checkpointing` | true | E1 it. 3 | Without it the update runs out of memory |
| `grpo.micro_batch` | 2 | E1 it. 3 | At 4 the worst-case update does not fit; at 2 it uses 73.5% of the T4 |
| `grpo.groups_per_update` | 8 | E1 it. 3 | Affordable. The signal measurements (ρ₈) are for updates of this size |
| `cost.seconds_per_update` | 88 | E1 it. 3 | The real trainer took 81.7 s per update in E6. Micro-batch 2 adds about 4 s, so about 86 s, within the 10% margin set in iteration 1. E1's own worksheet (101 to 104 s) is known to overstate the cost, because it times every micro-batch at the widest scripted game, so it was not copied. E4 later measured 82.5 s at micro-batch 2 |
| `grpo.updates_per_run` | 150 (never confirmed; the file still marks it as pending on E6) | [E1 it. 1](iteration-1-pre-hint/E1-20261207T031047Z-93f24be-pilot/) | A budget ceiling: 12 runs of 150 updates take 44 of 60 T4-hours. No learning curve supports it yet |
| `reward.move_cost` (c) | 0.01 | set by [E2 it. 1](iteration-1-pre-hint/E2-20261207T143225Z-a3aefb5-pilot/), frozen by [E5 it. 2](iteration-2-candidate-hint/E5-20261209T110333Z-6bc671a-pilot/) | The smallest grid value at which the speed term varies more than the information term, so speed is never the weaker signal |
| `reward.information_weight` (λ), `reward.information_discount` (δ) | 0.2 and 0.95 | abstract values, confirmed by E2, frozen by E5 it. 2 | No exploit was found. At the hint start, however, the bonus is a tiny share of arm I's update (section 8.3) |
| `eval.dev_games`, `eval.decoding` | 200, greedy | set by [E5 it. 1](iteration-1-pre-hint/E5-20261207T201810Z-9811dad-pilot/), frozen by E5 it. 2 | All 200 dev games narrow the paired intervals about 1.8-fold over 64, for under 2 minutes per run |
| `sft.start` and the SFT adapter, probe states, held-out demonstrations | greedy; files registered by sha256 | [E3 it. 2](iteration-2-candidate-hint/E3-20261209T060547Z-3440aa4-pilot/) | With the hint, the greedy-demonstration start plays validly and leaves 42% headroom |
| `grpo.group_size` (G), `grpo.scale_rewards`, `grpo.loss_type` | 4, "none", "dr_grpo" | [E4 it. 2](iteration-2-candidate-hint/E4-20261209T074737Z-163ad0f-pilot/) | Under group scaling, groups whose games all end the same way carry 79% of arm I's advantage and cancel λ and c, so no scaling. G = 4 gives more informative groups per update than G = 8 |
| `e4_siblings` artifact | registered by sha256 | E4 it. 2 | E4's saved sample games, reused by E7 and E10 |
| `grpo.beta` (β), `grpo.learning_rate` | 0.04, 2e-5 | [E4 it. 3](iteration-3-memory-and-curve/E4-20261214T025334Z-82bfe64-pilot/) | The KL rule keeps them (late KL 0.0030). The rule can only lower the learning rate. These values have not been shown to produce learning |
| `grpo.temperature` | 1.0 | initial design | E11 screened 1.3 and 1.6; neither is adopted |
| `grpo.epsilon` (clip), `model.lora`, `seeds.*` | clip 0.2; LoRA rank 8 and α 16 on every linear projection; seed 0 for each source of randomness, and sampling seeds 0, 1 and 2 | initial design | Not changed by any run |
| `data.*` | 16 candidates, 20 moves, UCI Zoo, named animals | data decisions (`docs/DATA_DECISIONS.md`) | Not changed by any run |
| Rollout driver (code, not in `shared.json`) | the cached driver (`CachedTransformersPolicy`) | [E7 it. 1](iteration-1-pre-hint/E7-20261207T225105Z-1dc9167-pilot/) | 4× faster than the reference driver and exact within fp16 noise |

**What E13, E14 and E15 used instead** (recorded 2026-12-18). Each run sets these in its own
configuration, saved in its record's `config.json` (E14: `configs/experiments/search.json`). The
values in `shared.json` were not changed afterwards: these runs are identified by a fingerprint that
covers the whole file, so any edit would make the notebooks treat their saved runs as foreign.

| Setting | `shared.json` | E13 (diagnostic) | E14's test of H1 | E15 (main run) | Decided in |
|---|---|---|---|---|---|
| Move cost c | 0.01 | 0.05 | 0.05 (its search covered 0.02 to 0.20) | 0.05 | E12's third run; [main-run decision](../../docs/decision-2026-12-17-main-run.md) |
| Bonus weight λ (δ = 0.95; 1 for arm U) | 0.2 | 1 | 1 | 1 | [main-run decision](../../docs/decision-2026-12-17-main-run.md); E14's card |
| Updates per run | 150 | 60 | 60 | 60 | [main-run decision](../../docs/decision-2026-12-17-main-run.md); E13's and E14's cards |
| Credit | per game (the code's default) | per game (its M4 runs were never started) | per game | M4, per move (`sv_task`) | [credit decision](../../docs/decision-2026-12-17-step-level-credit.md) |
| Arms | — | B, I | B, I | B, I, U | the same decisions |
| Training seeds | 0, 1, 2 | 0, 1, 2 | 11 to 14 on T4s, 61 to 66 on the L4 | 40 to 43 (arm U: 40, 41) | each run's card |
| Games for the verdict | 200 dev | 200 dev | 500 test | 500 test | each run's card |

Learning rate 2e-5, β = 0.04 and temperature 1.0 are the same everywhere; E14's search varied all
three and kept them.

**Where a file disagrees with the record, the record holds:**
- E1's `summary.json` proposes 101 to 104 s per update; the records keep 88 s, with a reason;
- E7's `summary.json` proposes the reference driver; the record keeps the cached driver, as a
  stated departure from its rule;
- E3's `summary.json` records the mask gate as failed, because the masks were inspected after
  the gate ran.

**Never settled by a pilot:** `grpo.updates_per_run`, owned by E6. Both E6 runs gave a flat curve, and
E6 was not re-run. The main-run decision fixed 60 updates instead.

**The team decision of iteration 3,** how to give the updates more signal and whether the design
can separate arms I and B at all, was made on 2026-12-17 (section 7, "Where iteration 3 stands").

## 5. Iteration 1: the initial design, before the candidate hint

**Dates:** 2026-12-06 to 2026-12-08. **Opened by:** the first pass through the notebooks with
the initial design (`shared.json` at commit `d998540`).

### E1: does the model fit, and what does an update cost?

- **Why:** every other setting, and the run budget, depend on it.
- **Expected:** the 1.5B model fits with gradient checkpointing and not without it, and playing
  the games is under half of an update's time.
- **Saw:**
  - with checkpointing, the largest memory use is 10.25 GB, 66% of the T4; without it, the update
    runs out of memory;
  - one update costs about 88 s, three quarters of it training;
  - fp16 log-probabilities differ from fp32 by 0.007 nats on average.
- **Concluded:** keep the 1.5B model, with checkpointing, 4 games per micro-batch and 8 groups
  per update. Confidence is high on memory and moderate on cost, because the timed games were
  scripted games, not the model's own.
- **Set:**
  - `model.revision` and `model.fallback_revision`;
  - `model.gradient_checkpointing` true;
  - `grpo.micro_batch` 4 and `grpo.groups_per_update` 8;
  - `cost.seconds_per_update` 88;
  - `grpo.updates_per_run` 150. The worksheet allowed 205, which would leave no time for
    evaluations or re-runs.
- **Earlier attempts:** two earlier E1 runs that day were not kept. The first did not clear the
  memory cache between stages. The second agreed with this run within 0.3% per update, and its
  out-of-memory result led to a correction of E1's memory formula. The record says so.
- [Record](iteration-1-pre-hint/E1-20261207T031047Z-93f24be-pilot/decision.md). The run's commit
  was later renamed (section 10).

### E3: which warm start?

- **Why:** RL starts from a fine-tuned model (supervised fine-tuning, SFT, on scripted games).
  E3 picks between greedy and random demonstrations, and checks that the start still leaves room
  to improve.
- **Expected:** the greedy start plays nearly as well as the greedy controller, leaving little
  room (headroom under 10%).
- **Saw:**
  - **the start learned the format but not the task.** Both starts write 100% valid actions. But
    the greedy start plays the same five moves in 63 of 64 games, "Q0 Q1 Q5 Q6, then guess G12",
    whatever the answers;
  - it wins 6 of 64, only when the target happens to sit in row 12;
  - its headroom (0.74) is all in the win rate, not in shorter games.
- **Concluded:** follow the rule and choose the greedy start, but note that it ignores the
  answers. A later M gain would then mean "learned to use the answers", not "asked better
  questions". One gate, a reference check of 0.028 against 0.01, was accepted as fp16 rounding
  and stated as a deviation.
- **Set:** `sft.start` "greedy"; the warm-start files.
- **Superseded** by iteration 2's E3, under the hint.
- [Record](iteration-1-pre-hint/E3-20261207T043814Z-977af7b-pilot/decision.md).

### E2: are the rewards correct, and what is the move cost?

- **Why:** a broken reward would break every comparison. E2 runs on a CPU with scripted
  players, before GPU time.
- **Saw:**
  - **the reward code is correct.** All ten hand-checked cases match, and every win beats every
    loss in arms T, B, I and U;
  - the "starter" expected-information reward is unsafe: a stalling loss can beat a win. It is
    not used;
  - c = 0.01 is the smallest grid value at which speed varies more than information;
  - I's bonus pushes toward better questions, but it also acts as extra speed pressure: I is
    like B with c ≈ 0.016, plus a push toward better questions;
  - U gave no signal of its own for these scripted players: in all 12,000 groups, U's advantages
    equal B's exactly;
  - S behaves as a control should.
- **Predictions:** two of three failed. Both are explained in the record, as pooling across
  player types and sampling noise.
- **Set:** `reward.move_cost` 0.01. λ and δ were confirmed.
- **An earlier run** with 400 games was not kept. It passed the same gates and failed the same
  predictions.
- [Record](iteration-1-pre-hint/E2-20261207T143225Z-a3aefb5-pilot/decision.md).

### E4: is one GRPO update correct, and with which settings?

- **Why:** every arm uses the same update, so an error there would be in every comparison.
- **A first pilot was not kept.** It found that the start wins only about 6% of sampled games, so
  most groups of 4 were all lost. The rules, written for a high win rate, did not fit, and its
  log-prob gate failed.
- **Rules rewritten before this run, after the first pilot's data** (commit `1471ce9`):
  - the log-prob gate was changed from "largest gap at most 0.001" to "mean gap at most 0.01",
    to match E1's fp16 check;
  - the KL alarm was changed to use the mean of the last third of the updates.

  The record says that the rules were rewritten. Since the review it also says which gates
  were loosened.
- **Saw:**
  - **the update is correct:** all nine invariant checks pass;
  - 79% of groups are all lost. Under per-group scaling, these groups would carry most of arm
    I's update and cancel λ and c inside them, so no scaling is chosen;
  - B has more informative groups per update at G = 4 than at G = 8;
  - 80 updates at learning rate 2e-5 did not change the win rate (7.7% in the first half, 5.9%
    in the second).
- **Set:**
  - `grpo.scale_rewards` "group" to "none", and `grpo.loss_type` "grpo" to "dr_grpo";
  - G = 4, β = 0.04 and learning rate 2e-5, confirmed.
- **Superseded** by iteration 2's E4.
- [Record](iteration-1-pre-hint/E4-20261207T162909Z-1471ce9-pilot/decision.md).

### E5: does each arm move the policy as designed?

- **Why:** this is the last check before the main runs. Arms B, I and S train for 27 updates
  each, from the same start.
- **Saw:**
  - only arm I changed which questions it asks: conditional probe EIG +0.0085 bits, against
    +0.0007 for B and +0.0020 for S;
  - no arm played better. Every game still had exactly 5 moves, so M measured only wins;
  - the guess still ignored the answers;
  - the exploit gate flagged arm I. The record judges this a false positive, because one dev
    game in 64 flipped and the rule has no noise margin, and copies the values anyway. This is
    stated openly.
- **Set:** `eval.dev_games` 64 to 200. The reward settings were kept.
- **The folder's name.** The record was first filed under `…223753Z`, the name of a later
  notebook session that wrote it but made no export of its own. On 2026-12-15 the folder was
  renamed to the run the record describes, `…201810Z`, and that run's files were added from its
  export. The review recomputed the record's numbers from that run's raw files, and they match.
- [Record](iteration-1-pre-hint/E5-20261207T201810Z-9811dad-pilot/decision.md).

### E7: is the cached rollout driver fast and exact?

- **Why:** every rollout of every arm goes through it.
- **Saw:**
  - it is 4.1× faster than the reference driver, and uses 58% of the T4's memory instead of 91%;
  - log-probabilities agree within fp16 noise (largest difference 0.022 nats);
  - one game of 32 took a different question at move 2. The two choices had probabilities 0.267
    and 0.269, an almost exact tie that fp16 rounding flipped.
- **Concluded:** keep the cached driver, and do not build prompt sharing. Both are stated
  departures from the notebook's rule, with reasons: going back would be 1.8× slower and would
  invalidate E1, E4 and E5. Confidence that the flip is a near tie is moderate, because the
  margin was inferred, not measured.
- **Set:** the rollout driver (code, not a `shared.json` key).
- **Not re-run since.** Its exactness does not depend on the prompt, but its speed and memory were
  measured on 5-move games without the hint.
- [Record](iteration-1-pre-hint/E7-20261207T225105Z-1dc9167-pilot/decision.md).

### E6: how long should a main run be?

- **Why:** run length is the largest cost lever of the main runs.
- **Saw:**
  - **there was no learning curve.** Probe EIG closed 1.6% of the gap to its ceiling in 146
    updates and moved up and down with no trend. The forecast gate failed;
  - the policy changed which question it opens with, from Q0 to Q7, but its guesses stayed the
    same in 198 of 200 games, and it won no more often.
- **Concluded:** keep 150 as a budget ceiling, and do not start the main runs until some setting
  makes play improve. The record lists the possible reasons, a learning rate too small or a
  signal too weak for the guess, but cannot tell them apart.
- **Set:** `grpo.updates_per_run` stays 150.
- **Superseded** by iteration 2's E6.
- [Record](iteration-1-pre-hint/E6-20261207T232307Z-1dc9167-pilot/decision.md).

### E5 again: a learning-rate probe at 1e-4

- **Why:** E6 found no curve at 2e-5, and E4's and E6's records suggested a larger learning
  rate. This run repeats E5 with the learning rate set to 1e-4 in the notebook. It was a probe,
  not a planned re-run.
- **Saw:**
  - arm I's question choice changed clearly within 13 updates (probe EIG, I minus B: +0.036 bits,
    standard error 0.0055), and S did not move;
  - no arm played better;
  - arm I's KL to the start averaged 0.082 and peaked at 0.171, against 0.027 for B and S.
- **Proposed:** learning rate 1e-4, provisionally, until a 150-update run showed that training
  stays stable.
- **Never applied.** The candidate hint replaced the warm start first, and iteration 2 ran at
  2e-5.
- [Record](iteration-1-pre-hint/E5-20261208T222936Z-1dc9167-pilot/decision.md).

### The retired DPO notebook

- **The run:** an early notebook asked whether offline preference training (DPO) on "a better
  question against a worse one" could teach question choice more cheaply than GRPO.
- **Saw:** probe EIG fell by 0.031, and dev moves rose by 1.0.
- **Concluded:** DPO is not a useful secondary baseline.
- **Status:** the notebook was retired on 2026-12-13 as out of scope. Its record survives in git
  history (`git show 79583a4^:results/explore/E8/decision.md`).

### What iteration 1 found, and why the direction changed

- **The model asks questions but ignores the answers when it guesses.** It wins about as often
  as a random guess, 1 in 16. In 106 sampled games with only one candidate left, it still won
  only 11%.
- **So the planned measurements could not work:**
  - every dev game took exactly 5 moves, so M could not show a gain in efficiency;
  - most groups of games were all lost, so GRPO had almost no signal;
  - a win was luck, whatever the questions were, so B learned nothing about questions.
- **A larger learning rate moved the questions, but not the play.**

**The change: the candidate hint** ([decision, 2026-12-08](../../docs/decision-2026-12-08-candidate-hint.md)).
After every move, the environment lists the candidates still possible.
- **It is not cheating:** the list follows from public information only.
- **What it does:** it takes over the bookkeeping the model could not do. Wins then depend on how
  well the questions narrowed the list, which is what the research question is about.
- **The price:** a narrower claim ("the model learns to choose questions when told which
  candidates remain"), longer token limits, and a new pass through the notebooks.
- **What was not carried over:** the provisional learning rate of 1e-4, and E6's re-run at that
  rate.

## 6. Iteration 2: the candidate hint

**Dates:** 2026-12-08 to 2026-12-13. **Opened by:** the hint decision. Commit `1089a7c` turned the
hint on, raised the token limits to 1,360 completion and 2,440 context tokens, and emptied the
registry of warm-start files, so nothing could use the hint-free start.

**Planned re-runs:** E3, E4 and E5, then E6, then E1 (because the token limits changed).
**Carried over:** E2, because the rewards do not depend on what the model sees, and E7, whose
exactness does not depend on the prompt.

### E3 with the hint

- **Why:** the warm start had to be trained again with the hint, and re-checked for headroom.
- **Saw:**
  - **the hint fixed the guess.** The greedy start wins 124 of 128 dev games. It never guesses a
    ruled-out candidate, and it always wins when one candidate is left;
  - **its weakness is now question choice.** Its questions carry 0.62 bits on average, against
    0.99 for the greedy controller. It repeats questions, and its won games take 8.3 moves
    against 5.05;
  - headroom is 0.42, and now it is the kind the rule was written for: room to win in fewer
    moves.
- **Set:** `sft.start` "greedy" confirmed; new warm-start files registered by sha256.
- [Record](iteration-2-candidate-hint/E3-20261209T060547Z-3440aa4-pilot/decision.md).

### E4 with the hint

- **Why:** the start now wins most games instead of almost none, so the update settings had to
  be checked in the new regime.
- **Saw:**
  - the update is still correct;
  - the start wins 92.9% of sampled games;
  - 80% of groups are all won, so no scaling is chosen again, for the mirror reason;
  - B is informative in almost every group, because the move cost separates wins of different
    lengths;
  - **the bonus mostly repeats the move cost.** Within a group, it correlates 0.76 with playing
    fewer moves;
  - an update takes 86.8 s, and memory is tight: 14.4 of 15.6 GiB reserved.
- **Read with care:** the record says "the policy learned this time", from a rise in the
  training win rate within the run. The flat-curve report later read the same numbers as an
  early setback and a recovery. The record's addition now points to it.
- **Set:** G = 4, no scaling, dr_grpo, β = 0.04 and learning rate 2e-5, confirmed. E4's sample
  games were registered.
- [Record](iteration-2-candidate-hint/E4-20261209T074737Z-163ad0f-pilot/decision.md).

### E5 with the hint

- **Why:** to check again that each arm moves as designed, and then freeze the rewards.
- **Saw:**
  - all gates pass, and no arm exploits its reward;
  - but on the probe, I minus B was −0.007 bits: the opposite sign to the prediction;
  - on dev games, I and S both beat B by 0.45 moves, and I equals S. So the gain cannot be
    credited to what the bonus says about the game;
  - the information term is only 9% of arm I's advantage.
- **Set:** c, λ, δ and the evaluation protocol are frozen (no value changed).
- **Raised as an open question:** at λ = 0.2 the main runs may be unable to separate I from B
  at this start.
- [Record](iteration-2-candidate-hint/E5-20261209T110333Z-6bc671a-pilot/decision.md).

### E6 with the hint (crashed)

- **Why:** to set the run length from the learning curve at the hint start.
- **Saw:**
  - **the curve was flat again.** Probe EIG closed 1.5% of the gap by update 71, and dev play did
    not improve;
  - **the run ran out of GPU memory at update 140.** One game of 20 invalid actions made a
    completion of 1,313 tokens, and the memory of a whole update is set by its longest game
    ([findings](../../docs/findings-2026-12-13-e6-oom.md)).
- **Concluded:** the forecast gate fails even without the missing last point. `grpo.updates_per_run`
  stays 150 and stays pending.
- [Record](iteration-2-candidate-hint/E6-20261213T170153Z-6bc671a-pilot/decision.md), written
  after the crash from the saved files.

### E1 at the new limits

- **Why:** the hint raised the token limits, and E6 then crashed on memory. An earlier E1 run at
  the new limits had no hint in its scripted games and was not kept.
- **Saw:**
  - the crash is reproduced. At 4 games per micro-batch, the worst-case update does not fit at
    the completion cap;
  - memory grows by about 7.4 MB per completion token;
  - the 0.5B fallback does not solve it.
- **Set:** no value changed. `grpo.micro_batch` and `cost.seconds_per_update` go back to
  pending. Candidate remedies are listed.
- [Record](iteration-2-candidate-hint/E1-20261213T220954Z-c951065-pilot/decision.md).

### What iteration 2 found, and why the direction changed

- **The hint worked:** the start now wins most games, and its weakness is wasted questions.
- **Memory:** a rare long game makes an update too large at micro-batch 4.
- **The learning curve was flat a second time,** from a different start, at learning rate 2e-5.
- **Arms I and B look alike at this start.**

Iteration 3 opened to fix the memory and to diagnose the flat curve before changing any
setting.

## 7. Iteration 3: memory at the cap, and the flat learning curve

**Dates:** 2026-12-13 to 2026-12-18. **Opened by:** E1's out-of-memory result and E6's second
flat curve. **Re-opened settings:** `grpo.micro_batch` and `cost.seconds_per_update` (owner
E1, closed), and `grpo.updates_per_run` (owner E6; never settled, and fixed at 60 for the main
run by decision).

### E1: the memory remedy

- **Why:** the team chose micro-batch 2 on 2026-12-13. This run measures it.
- **Saw:** the worst-case update fits at 11.49 GB reserved, 73.5% of the T4. Memory per token
  halved, as predicted.
- **Set:** `grpo.micro_batch` 4 to 2; 88 s per update confirmed.
- **No other notebook re-runs for this change.** Under dr_grpo the update does not depend on
  the micro-batch, and a unit test confirms it.
- [Record](iteration-3-memory-and-curve/E1-20261213T235542Z-2f433a1-pilot/decision.md).

### The flat curve: diagnose first

The [flat-curve report](../../docs/findings-2026-12-13-flat-curve.md) found that E4, E5 and E6
all failed to learn at the hint start. It named two leading explanations:
- the learning rate is too small;
- the signal per update is too weak, because most groups are all won and carry almost nothing.

E4 gained a gradient check that tells these apart, with a reading rule fixed before the run:
- ρ₈ ≥ 0.5 points to the learning rate;
- ρ₈ ≤ 0.1 points to the signal;
- anything between means both.

### E4: the gradient check

- **Why:** to choose between the two paths, and to re-audit the update at micro-batch 2. A first
  attempt stopped at a false alarm in a weight check and was not kept.
- **Saw:**
  - **two independent updates of 8 groups agree only about 13%:** ρ₈ = 0.13, 95% interval −0.06
    to 0.32. About 87% of an update is sampling noise. The rule reads "both", and the
    learning-rate path alone is ruled out;
  - **the signal comes from the 19% of groups that hold a loss.** They carry 99.4% of the squared
    gradient;
  - **signal and noise would be equal only at about 54 groups per update** (B_noise), against
    today's 8;
  - **arms I and B would make almost the same update** (found after the run). Their advantages
    have a cosine of 0.9992 on the same games; the bonus is 0.26% of arm I's squared advantage.
- **Set:** no value changed. β and the learning rate were re-confirmed by the KL rule.
- [Record](iteration-3-memory-and-curve/E4-20261214T025334Z-82bfe64-pilot/decision.md).

**A CPU check of the design options** ([arm-separation report](../../docs/findings-2026-12-13-arm-separation.md)):
- At the hint start, winning means having resolved all uncertainty, so the bonus mostly repeats
  success and speed. At best it could steer about a tenth of the consistent part of an update.
- Groups of 8 change nothing.
- A larger λ helps slowly.
- Group scaling gives the bonus a share, but weakens the signal and points it the wrong way.
- The report also revisits a direction set aside in iteration 1: a bonus for the *average*
  expected information per question. It would need E2's exploit checks before any GPU run.

### E10: where is the signal, from saved data (CPU)

- **Why:** before any GPU time, screen cheap ways to raise the signal on E4's saved games.
- **Saw:**
  - losses concentrate in some games;
  - training only on groups with a win and a loss (*filtering*) gives ρ₈ = 0.50, but from only
    12 groups, at about twice the time per update (modelled);
  - the guess's luck is not most of the signal;
  - only PODS (keep 4 of 8 games) moves arms I and B apart.
  - **Found after the run:** most losses at the last move were wrong guesses, not games that
    ran out of moves. This broke one of E10's assumptions; the failed predictions still fail.
- **Next:** E11 measures these levers in real gradients.
- [Record](iteration-3-memory-and-curve/E10-20261215T051411Z-8ec6b5c-pilot/decision.md).

### E11: the same levers in real gradients (T4)

- **Why:** to measure the levers, and the sampling temperature, in real gradients at learning
  rate 0.
- **Saw:**
  - at temperature 1, the update has almost no common direction: ρ₈ = 0.005, or 0.02 pooled with
    E4;
  - temperature 1.3 is the only change that clearly raises the signal while play stays intact:
    with filtering, ρ₈ = 0.23 (0.06 to 0.40), at about 1.4× the time per update (modelled);
  - temperature 1.6 breaks play: 77% of moves are malformed or repeated;
  - nothing but PODS separates arms I and B;
  - at temperature 1, three of every four new questions asked with 2 candidates left cannot tell
    them apart. Each such move costs only 0.01, so it barely changes any advantage.
- **Concluded:** no lever reaches the bar of ρ₈ = 0.5. The next step is a team decision.
- **Read again after E11's second run (2026-12-15):** a new draw of samples of the same games
  gave ρ₈ = 0.125 at temperature 1, not 0.005, while temperature 1.3 replicated. So the gain
  of 1.3 over 1 is not shown. See the note at the end of the record, and E11's second run
  below.
- [Record](iteration-3-memory-and-curve/E11-20261215T051847Z-8ec6b5c-pilot/decision.md).

### Per-move credit: E10's second run

- **Why:** today one advantage covers every move of a game. The
  [literature review](../../docs/findings-2026-12-14-literature-review-no-learning.md) found that
  the most consistent advice for multi-turn agents is to give each move its own credit. Two
  methods are screened:
  - M1, a baseline per move number;
  - M2, anchor states (GiGPO), which compares moves made from the same set of remaining
    candidates.
- **Saw:**
  - states recur often: 82% of moves after the first share their state with another move of
    the group, so M2 is kept;
  - but neither method separates I and B at the advantage level. At temperature 1 the distinct
    share is 0.006 for M1 and 0.0015 for M2, against a bar of 0.01. A likely reason: every move's reward-to-go still carries the game's
    outcome, and the bonus is at most 0.2 per game.
- **Next:** E11's second run (about 3 hours on a T4) asks the remaining question, whether per-move
  credit raises ρ₈. Its predictions are fixed in E10's record.
- [Record](iteration-3-memory-and-curve/E10-20261215T201144Z-906ab6b-pilot/decision.md).

### Per-move credit: E11's second run

- **Why:** a diagnostic, and a re-run of E11 after a named change: the per-move credit screen
  (`906ab6b`), with predictions from E10's second run (committed in `ac4acad`). It measures M1
  and M2 in real gradients at learning rate 0, against a bar fixed before the run. A method
  passes at a temperature if both hold:
  - for arm I and for arm B, its ρ₈ gain over per-game credit has a 95% interval above 0;
  - the distinct share of arms I and B is at least 0.01.

  The run plays a new draw of samples of the first run's 48 games, at temperatures 1.0 and 1.3.
- **Expected** (from E10's second run):
  - distinct shares below 0.01 for both methods;
  - at temperature 1.3, a gain for M2 and none for M1;
  - no method passing the bar.
- **Saw:**
  - **neither method passes, at either temperature.** Every gain's interval contains 0, and
    their upper ends are at most about 0.05. The gains are paired on the same samples, so this
    is fairly firm evidence against a large gain, though from one draw of 48 games;
  - the distinct shares are 0.0007 to 0.0017, as predicted;
  - **per-move credit barely turns the update** (found after the run). Its cosine with the
    per-game update on the same samples is 0.98 at temperature 1.0, and 0.94 for M1 at 1.3;
  - on the same games as the first run, ρ₈ at temperature 1.0 is 0.125 (first run: 0.005), and
    0.51 on groups with a win and a loss (first run: 0.055). The differences are within the two
    runs' noise, so each single value is weak evidence. Temperature 1.3 replicates (0.07 and
    0.17). Within this run, 1.3 is not above 1.0: −0.05 (−0.26 to +0.15), too wide to show or
    rule out a gain.
- **Concluded:**
  - M1 and M2 neither raise the signal nor separate the arms. So the trainer change, the I-game
    arm and their re-runs do not follow, and H1 and H2 keep per-game credit.
  - The evidence on the gains is fairly firm, because they are paired on the same samples.
    Any single ρ₈ at temperature 1.0 is weak evidence: there the signal sits in a few games.
  - The first run's finding that temperature 1.3 raises the signal did not replicate.
- **Set:** no setting.
- **Files:** [record](iteration-3-memory-and-curve/E11-20261215T203138Z-ac4acad-pilot/decision.md);
  Drive zip `egrpo-shared/E11/20261215T203138Z-ac4acad-pilot.zip`, sha256 `616da220…`.

### Reward forms: E10's third run

- **Why:** a diagnostic. Arm B prices a loss against a 9-move win at 112 moves of move cost,
  while H1's metric M prices it at 12 moves, and most of M's room to improve is wasted moves in
  won games. After E11's second run, the next-steps discussion (2026-12-15) kept H1's question
  and allowed the base reward that every arm shares to be re-priced toward M. The run screens,
  in real gradients, from the dot products E11's two runs saved:
  - bases: the move cost c, a discounted success reward, and −M;
  - bonuses: realized information over λ and δ, question quality, and a penalty on questions
    that could rule nothing out, each in the return or with its own normalized advantage.

  Each E11 run is one *draw* of samples. Every pick is *cross-fitted*: made on one draw, and
  read on the other.
- **Expected:** a larger c lowers ρ₈ but still adds up over 150 updates at c = 0.05, and aims
  the update more at fewer wasted questions; the bonus separates more at a larger λ and a smaller
  δ; the start's own samples hold efficient play.
- **Saw:**
  - all ten gates pass. The screen reproduces E11's 12 saved values exactly from the saved
    gradients;
  - **a larger move cost trades consistency for aim** (T = 1.0, two draws pooled). From
    c = 0.01 to 0.03, ρ₈ falls from 0.060 to 0.038, about two standard errors below 0 (paired,
    so fairly firm). The agreement of 150 summed updates falls from 0.91 to 0.86, and the waste
    tilt (how much the update favours fewer wasted questions) rises from 0.18 to 0.28. At
    c = 0.05 the summed agreement is 0.79;
  - **the trainability check could not decide.** On draw 1 no c adds up, today's included
    (ρ₈ = 0.002, against 0.118 on draw 2, for the same games). The check averaged a value per
    draw, so it failed every setting. On both draws pooled, the same picking rule chooses
    c = 0.03;
  - **every bonus form separates from today's base,** at its largest weight that keeps every win
    above every loss: realized information at λ = 1 and δ = 0.9 by 0.028, question quality at
    w = 1 by 0.20, and the waste penalty at w = 1 by 0.28, up to 0.58 with their own normalized
    advantage. Today's arm I separates by 0.0013. Below δ = 0.9, the information bonus's
    distinct part favours more wasted questions;
  - **the start has headroom:** on E4's dev games the best of 8 samples takes 5.36 moves on
    average, against a mean of 9.38 and the greedy controller's 5.05;
  - 6 of 9 predictions passed. δ alone does not raise the separation, and arm I's distinct
    share at c = 0.05 and λ = 1 is 0.0136 (predicted below 0.01).
- **Concluded:** re-pricing is a trade-off that one update at learning rate 0 cannot settle, and
  two draws of 48 games are too noisy for the cross-fitted check. At the start, a larger bonus
  weight does separate the arms. That is a reward change: E2's exploit checks come first, and it
  is a team decision.
- **Set:** no setting.
- **Changed after the data:** the trainability check, for E10's next run. It now pools the
  held-out folds' sums before computing ρ₈, instead of averaging a value per draw, so one noisy
  draw no longer vetoes the result. On this run's two draws it would fail too.
- **Next:** E11's third run (one more draw: T = 1.0, 96 games, per-game gradients only,
  `play_seed` 1216), then E10's fourth run over the three draws. Its predictions are in E10's
  card.
- **Files:** [record](iteration-3-memory-and-curve/E10-20261216T024151Z-12802a7-pilot/decision.md); Drive zip
  `egrpo-shared/E10/20261216T024151Z-12802a7-pilot.zip`, sha256 `9c97e8b1…`.

### One more draw: E11's third run

- **Why:** a diagnostic, and a re-run of E11 after a named change (`a4b8da0`). E10's third run
  found two draws of 48 games too noisy to decide whether a re-priced move cost still adds up
  over a run, so the team chose to add a third draw. Four settings changed: T = 1.0 only; 96
  games (the same first 48, and 48 more); per-game gradients only; `play_seed` 1216.
- **Expected:** the first run's predictions that apply at one temperature: arm I's ρ₈ within
  E4's interval; at least 0.3 in groups with a win and a loss; a gain from scoring the guess by
  its expected outcome; arms I and B nearly the same update.
- **Saw:**
  - all five gates pass, and 3 of 4 predictions;
  - arm B's ρ₈ is 0.153 (SE 0.059) over the 96 games, and arm I's 0.161. On the 48 games shared
    with the earlier draws, arm B's is 0.084 (SE 0.085, computed after the run), between the
    earlier draws' 0.002 and 0.118;
  - in groups with a win and a loss (24% of groups), arm I's ρ₈ is 0.47 (SE 0.11);
  - scoring the guess by its expected outcome lowers ρ₈ again (−0.058), the third failure of
    that prediction;
  - arms I and B make the same update (cosine 0.9999);
  - 34 minutes on a T4.
- **Concluded:** the first run's near-zero ρ₈ at T = 1.0 fits sampling noise, not a property of
  the start. One draw of 48 games is too noisy to judge alone (standard errors of about 0.08).
- **Set:** no setting. The run joins E10's `e11_draws` as draw 3.
- **Next:** E10's fourth run over the three draws, with predictions committed before this run.
- **Files:** [record](iteration-3-memory-and-curve/E11-20261216T031700Z-a4b8da0-pilot/decision.md); Drive zip
  `egrpo-shared/E11/20261216T031700Z-a4b8da0-pilot.zip`, sha256 `2b03665a…`.

### Reward forms over three draws: E10's fourth run

- **Why:** a diagnostic. E10's third run could not decide whether a larger move cost c still adds
  up over a run, on two draws. This run adds E11's third run as draw 3 (96 games: the shared 48,
  and 48 more), and pools the held-out folds' sums in the trainability check. Both changes and
  seven predictions were committed in `a4b8da0`, before draw 3 was played.
- **Expected:** the linear family passes, with a pick of c at most 0.05; re-pricing lowers ρ₈
  and raises the waste tilt; the information bonus separates at δ of at least 0.9.
- **Saw:**
  - all ten gates pass, and 4 of 7 predictions;
  - **the trade-off holds on every draw:** from c = 0.01 to 0.05, ρ₈ falls from 0.147 to 0.115
    (−0.032 ± 0.011) and the waste tilt rises from 0.14 to 0.29, over the three draws pooled;
  - **the check as run:** at T = 1.0, the linear family fails (fold picks c = 0.5, 0.5 and 0.03;
    held-out summed agreement 0.59) and the discounted family passes;
  - **post-run checks** (`post_run_check.py`): both verdicts come from how the check combines
    the draws. On draw 3's 48 new games, ρ₈ stays high as c rises (0.21 at c = 0.01, 0.14 at
    c = 0.5); on the shared games it falls. And when the folds pick different settings, the
    pooled sums are dominated by the pick with the largest gradients. With draw 3 cut to the
    shared games, both families pass, with stable picks (linear: c = 0.03 to 0.1);
  - **separation at today's base, in every fold:** question quality (0.165 at w = 1; 0.47 with
    its own normalized advantage) and the waste penalty (0.22; 0.48). The information bonus's
    pick, δ = 0.8, is eligible in only 1 of 3 folds.
- **Concluded:** re-pricing trades consistency for aim on every draw. Whether many re-priced
  updates still add up cannot be settled by this screen. The pooled check assumes that every
  draw covers the same games, and that the folds' picks have gradients of similar size.
- **Set:** no setting.
- **Changed after the data:** the reading of the trainability check. The team decided
  (2026-12-16) to record it as inconclusive instead of setting re-pricing aside, and to compare
  c = 0.01 with c = 0.05 (the third run's prediction, made before any data) in the GPU probe.
- **Next:** E2's exploit checks on c = 0.05, endgame measures in E6's dev evaluation, then the
  GPU probe: arm B, c in {0.01, 0.05} × learning rate in {2e-5, 1e-4}, short real training
  (owner: E4's learning-rate rule and E6).
- **Files:** [record](iteration-3-memory-and-curve/E10-20261216T052915Z-8e08f69-pilot/decision.md); Drive zip
  `egrpo-shared/E10/20261216T052915Z-8e08f69-pilot.zip`, sha256 `6dbae6f5…`.

### Arm B in real training, the control: E12's first run

- **Why:** a diagnostic, and the first of E12's four settings. E10's fourth run left open whether
  re-priced updates still add up over a run, and the learning rate was never varied at the hint
  start. E12 trains arm B for 60 updates at each of c in {0.01, 0.05} × learning rate in
  {2e-5, 1e-4}. This run is the control, today's setting (c = 0.01, 2e-5). The notebook, its
  predictions and its reading rule were committed in `16b1896` before the run.
- **Expected:** no learning by the reading rule (a fall in greedy dev M of at least 0.5 moves,
  with its interval below 0, and at least 0.25 at update 40), and a KL over the last 20 updates
  of at most 0.02.
- **Saw:**
  - all five gates pass, and both predictions. The start reproduced E6's dev M of 8.84
    exactly;
  - greedy dev M changed by −0.18 moves after 60 updates (−0.55 to +0.18) and −0.28 after 40
    (−0.73 to +0.18). One seed, so both are consistent with no change;
  - the policy moved about as much as in E6: KL 0.005 to 0.008 per window of 20 updates, and
    91 of 200 dev games played move for move as at update 0;
  - **post-run checks** (`post_run_check.py`, not pre-registered): training removed early
    guesses. Greedy guesses with 2 or more candidates left fell from 24 to 10, and losses from 9
    to 3 (7 games lost then won, 1 won then lost; sign test p = 0.07). These games make up
    −0.16 of the −0.18. Won games did not get shorter (−0.02, −0.38 to +0.31), and wasted
    questions with 2 left did not fall (+0.14 per game, −0.12 to +0.38).
- **Concluded:** at today's setting, 60 updates do not improve dev M by the bar. The policy moves,
  but toward resolving before guessing, which the reward pays for more than 50 times as much as
  it charges for a wasted question. This fits E10's diagnosis of the exchange rate. It rests on
  about 8 flipped games, so it is weak evidence. Losses are rare in greedy play, so this route
  can lower dev M by at most about 0.5 moves.
- **Set:** no setting.
- **Next:** E12's second setting, c0.01_lr1e-4, at the same commit; then c0.05_lr2e-5 and
  c0.05_lr1e-4.
- **Files:** [record](iteration-3-memory-and-curve/E12-20261216T065529Z-16b1896-pilot/decision.md); Drive zip
  `egrpo-shared/E12/20261216T065529Z-16b1896-pilot.zip`, sha256 `5e32cede…`.

### Arm B in real training at 1e-4: E12's second run

- **Why:** a diagnostic, and the second of E12's four settings: today's move cost (c = 0.01) at
  5 times today's learning rate (1e-4). It tests the learning-rate lever on its own. No run had
  trained from the hint start at 1e-4 before. Predictions and rule as committed in `16b1896`.
- **Expected:** no learning by the rule (at c = 0.01, even halving the losses would lower dev M
  by only about 0.3 moves), and a KL over the last 20 updates of at least 0.02. The control's
  record, written before this run's data was available, expected the control's route, faster.
- **Saw:**
  - all five gates pass. The prediction of no learning passes; the KL prediction fails (0.012).
    The windows of 20 updates gave KL 0.022, 0.010 and 0.012, the first raised by one update
    (0.20 at update 9). That is about twice the control's KL, not more, though the policy moved
    further: 52 of 200 greedy dev games were played as at update 0, against 91 in the control;
  - greedy dev M changed by +0.06 after 60 updates (−0.40 to +0.51), and by +0.95 after 40
    (+0.34 to +1.57): worse at update 40;
  - **post-run checks** (`post_run_check.py`, not pre-registered):
    - fewer early guesses, as in the control but further. Sampled losses fell from 18 to 3 (17
      games lost then won, 2 won then lost; sign test p = 0.001), and greedy losses from 9 to 2;
    - but won games got longer and wasted questions rose. In sampled play at update 60, games
      won at both points took 0.81 more moves (+0.23 to +1.38), and wasted questions with 2 left
      rose by 0.55 per game (+0.08 to +1.05). Greedy play moved the same way, within noise. The
      two effects cancel in dev M;
    - the policy overshot on the way. At updates 20 and 40, greedy play lost 11 and 10 games at
      the move limit: with 2 candidates left it cycled through questions that rule nothing out
      and never guessed. By update 60 these losses were gone;
  - `git_dirty` was true, most likely because the run started in a clone that had already
    rebuilt the data once (the control's runtime). Each rebuild rewrites one line of the
    tracked `profile_audit.json`: its data hash, which the committed file records for Windows
    line endings. The games' hash matched.
- **Concluded:** a larger learning rate makes the control's route faster and less stable; it does
  not change the route. The update pushes on "do not guess with 2 left", which arm B pays about
  0.55 for, and not on "ask the question that separates the last two", which it prices at 0.01 a
  wasted question. So the learning-rate lever alone does not reach the bar at c = 0.01 (an
  interpretation; one seed). At 1e-4 one point can sit 0.9 moves from the next, more than the
  bar, which matters for reading c0.05_lr1e-4.
- **Set:** no setting.
- **Next:** E12's third setting, c0.05_lr2e-5, at the same commit, in a fresh Colab runtime; then
  c0.05_lr1e-4.
- **Files:** [record](iteration-3-memory-and-curve/E12-20261216T090854Z-16b1896-pilot/decision.md); Drive zip
  `egrpo-shared/E12/20261216T090854Z-16b1896-pilot.zip`, sha256 `65ae8658…`.

### Arm B in real training at c = 0.05: E12's third run

- **Why:** a diagnostic, and the third of E12's four settings: 5 times today's move cost
  (c = 0.05) at today's learning rate (2e-5). It tests the re-pricing lever on its own.
  Predictions and rule as committed in `16b1896`.
- **Expected:** no learning by the rule (at 2e-5 the policy barely moves; a larger reward was
  expected to change the step's direction, not its size), and a KL over the last 20 updates of
  at most 0.02.
- **Saw:**
  - all five gates pass. **The setting learns by the rule, so the prediction fails:** greedy dev
    M changed by −0.32 after 20 updates, −0.74 after 40 (−1.18 to −0.33) and −0.74 after 60
    (−1.19 to −0.30). The KL prediction passes: 0.0025, 0.0041 and 0.0071 by window, below the
    control's at first and rising steadily;
  - the pre-registered "fewer wasted questions" fails: in sampled play, wasted questions with 2
    left rose by 0.59 per game (+0.14 to +1.04);
  - **post-run checks** (`post_run_check.py`, not pre-registered):
    - −0.22 of the −0.74 comes from fewer losses (9 to 3), as in the control, and −0.53 from
      shorter won games (−0.55 on the 190 games won both times, −0.98 to −0.17; the control
      −0.02). Much of that is the longest greedy wins, which at update 0 looped through
      questions that rule nothing out with 2 or 3 left; one went from 20 moves to 4. Questions
      that rule nothing out anywhere fell by 0.40 per game (−0.85 to +0.02);
    - four games carry 53 of the 148 moves saved; without them the change is −0.49 (−0.88 to
      −0.10);
    - against the control on the same dev games: −0.56 (−0.91 to −0.24) at update 60, −0.47
      (−0.82 to −0.10) at update 40 (one training seed each);
    - sampled play did not improve (−0.25, −0.96 to +0.41; the same as the control's), sampled
      wins got longer, and the training games, the same in every run, did not get shorter.
      About three in four questions asked with 2 left rule nothing out, before and after.
- **Concluded:** re-pricing moved greedy play where the control's setting did not: the policy's
  top choice now cuts some long endgame loops. It did not narrow the spread of its choices with
  2 left, so sampled play, which training sees, did not improve (an interpretation; one seed,
  and a third of the fall rests on four games). With three settings run, the card's table is
  decided whatever the fourth shows: only settings at c = 0.05 learn, c0.05_lr2e-5 among them,
  so re-pricing is the lever. That row's next step is a team decision on re-pricing, then E2 at
  the new c, E4, E5, E6 and E8.
- **Set:** no setting.
- **Next:** E12's fourth setting, c0.05_lr1e-4, as pre-registered, at the same commit and in a
  fresh runtime. It tests the remaining predictions, gives a second look at c = 0.05, and shows
  whether 1e-4 is as unstable there as at c = 0.01.
- **Files:** [record](iteration-3-memory-and-curve/E12-20261216T194257Z-16b1896-pilot/decision.md); Drive zip
  `egrpo-shared/E12/20261216T194257Z-16b1896-pilot.zip`, sha256 `56296017…`.

### Arm B in real training at c = 0.05 and 1e-4: E12's fourth run

- **Why:** a diagnostic, and the last of E12's four settings: both levers together, 5 times
  today's move cost (c = 0.05) and 5 times today's learning rate (1e-4). The card expected this
  setting to learn. Predictions and rule as committed in `16b1896`.
- **Expected:** learning by the rule, fewer wasted questions with 2 left in sampled play, and a
  KL over the last 20 updates of at least 0.02.
- **Saw:**
  - all five gates pass. **The learning and waste predictions fail:** greedy dev M changed by
    +1.09 after 20 updates (+0.41 to +1.75), −0.05 after 40 (−0.51 to +0.42) and −0.49 after
    60 (−0.94 to −0.05), and sampled wasted questions with 2 left by −0.02 per game (−0.51 to
    +0.43). The KL prediction passes narrowly: 0.015, 0.023 and 0.021 by window;
  - **post-run checks** (`post_run_check.py`, not pre-registered):
    - greedy play swung on the way, as at c = 0.01 and 1e-4. At update 20, 36 games looped with
      2 or 3 candidates left until the last move and then guessed (12 at update 0), and 18
      games were lost. By update 60 only 3 games did this;
    - about half of the fall at update 60 is fewer losses (9 to 1; −0.23 of the −0.49). Won
      games did not get shorter beyond noise (−0.28, −0.73 to +0.13): more games looped (26
      wins of 15 moves or more, against 15), but the loops now end with a separating question
      instead of a coin flip;
    - sampled play improved, unlike in the other three settings: −1.01 (−1.77 to −0.28), below
      every other setting's at update 60 by 0.76 to 1.10. Most of it is fewer losses (18 to 2),
      and sampled wins did not get longer, as they did at c = 0.01 and 1e-4;
  - `git_dirty` was true, most likely for the second run's reason. The run started 9 minutes
    after the third run's last measurement, in what looks like the same runtime (the same
    update time, 96.7 s).
- **Concluded:** at 1e-4, c = 0.05 does not reach the bar either. The larger steps learn the
  lesson every setting learns, "resolve before guessing", faster, with a swing through the
  endgame loop on the way. At this learning rate c = 0.05 kept sampled wins from getting
  longer. No setting cut wasted questions with 2 left (an interpretation; one seed).
- **Set:** no setting.
- **Next:** the comparison of the four settings below, and the team decision it names.
- **Files:** [record](iteration-3-memory-and-curve/E12-20261216T215608Z-16b1896-pilot/decision.md); Drive zip
  `egrpo-shared/E12/20261216T215608Z-16b1896-pilot.zip`, sha256 `d58d017e…`.

### E12's four settings, compared

All four ran at `16b1896`, from the same start, on the same training and dev games, one seed
each. Changes in M from update 0, paired over the 200 dev games (95% intervals over games only):

| Setting | Greedy M at 20 / 40 / 60 | Learns (Eq. E12.3) | Sampled M at 60 | Sampled wasted with 2 left at 60 | KL by window |
|---|---|---|---|---|---|
| c0.01_lr2e-5 (control) | −0.10 / −0.28 / −0.18 (−0.55 to +0.18) | no | −0.26 (−1.00 to +0.44) | +0.29 (−0.16 to +0.72) | 0.007, 0.008, 0.005 |
| c0.01_lr1e-4 | +0.06 / +0.95 / +0.06 (−0.40 to +0.51) | no | +0.09 (−0.62 to +0.78) | +0.55 (+0.08 to +1.05) | 0.022, 0.010, 0.012 |
| c0.05_lr2e-5 | −0.32 / −0.74 / −0.74 (−1.19 to −0.30) | **yes** | −0.25 (−0.96 to +0.41) | +0.59 (+0.14 to +1.04) | 0.003, 0.004, 0.007 |
| c0.05_lr1e-4 | +1.09 / −0.05 / −0.49 (−0.94 to −0.05) | no | −1.01 (−1.77 to −0.28) | −0.02 (−0.51 to +0.43) | 0.015, 0.023, 0.021 |

**The card's table:** only c0.05_lr2e-5 learns, so the row is "only settings at c = 0.05
learn, c0.05_lr2e-5 among them". Re-pricing is the lever. Its next step is a team decision on
re-pricing; if c = 0.05 is adopted, E2 re-runs at the new c, then E4, E5, E6 and E8.

**For that decision** (post-run checks, not pre-registered):
- at update 60, c = 0.05 is below c = 0.01 at both learning rates in greedy dev M, by about the
  same amount: −0.56 at 2e-5 (−0.91 to −0.24) and −0.55 at 1e-4 (−1.03 to −0.12);
- every setting cut greedy losses (9 to 1–3), mostly by no longer guessing before the
  candidates are resolved;
- 1e-4 swung into the endgame loop at one point in both of its runs (+0.95 at update 40, +1.09
  at update 20), with more KL; no point at 2e-5 was worse than the start. E12 gives no support
  for 1e-4 in the re-runs (E4 owns the learning rate);
- no setting cut wasted questions with 2 left in sampled play, so re-pricing did not work
  through the mechanism the probe was built on;
- one seed per setting: E8's seeds should confirm the fall before c = 0.05 is adopted. What
  c = 0.05 means for arm I (its bonus weight, and the separation of arms I and B) is outside
  E12.

The four runs analysed together (the effects of c and of the learning rate on the same dev
games, at every point, in greedy and sampled play), the findings and the options for the team
decision are in the [re-pricing decision draft](../../docs/decision-2026-12-16-reward-pricing.md)
(open), with its script in
[`E12-joint-analysis/`](iteration-3-memory-and-curve/E12-joint-analysis/).

### State-value credit (M4): E10's fifth run

- **Why:** a diagnostic. The decision of 2026-12-15 set aside per-move credit by M1 and M2,
  which still gave each move its game's outcome. The findings report of 2026-12-16
  (`docs/findings-2026-12-16-step-level-credit.md`) proposed M4: each move gets its reward
  plus the change in the policy's own value of the state, V(k), with k the candidates left,
  estimated with the scored game left out. The method and seven predictions were committed in
  `9089d05`, before the run.
- **Expected:** a large step V(1) − V(2); a deciding question with 2 left well above a wasted
  one; arms I and B separated only when arm I is scored against arm B's values (`sv_task`); a
  move budget giving more groups with a win and a loss, and more separation.
- **Saw:**
  - 6 of 7 predictions and 14 of 15 gates pass; every earlier known value is reproduced;
  - for arm B, V(1) − V(2) = 0.175 (V(2) = 0.814, standard error 0.023 over games);
  - with 2 left, M4 gives a deciding question +0.165 (SD 0.003) and a wasted one −0.010
    (SD 0.016), against +0.053 (SD 0.13) and −0.035 (SD 0.28) under per-game credit; a guess
    with 2 left gets −0.39 on average;
  - distinct share of arms I and B: 0.083 under `sv_task` (0.077 to 0.090 per draw), 0.002
    under `sv_own`, 0.0014 under per-game credit;
  - a budget of 8 moves raises the share of groups with a win and a loss from 0.21 to 0.65, but
    not the distinct share (0.0012 against 0.0014);
  - **the failed gate:** 21 of 13,439 moves (0.16%), made with 14 or 15 candidates left, have
    left-out values that rest on fewer than 30 moves. It does not touch V(1), V(2), the credit
    of moves made with 2 left, or the budget. It touches the distinct shares.
- **Concluded:** at the advantage level, M4 removes the outcome's noise from the credit of moves
  made with 2 left, and singles out the deciding question. Whether this makes updates more
  consistent needs real gradients. Only `sv_task` separates the arms, partly by construction.
  A move budget does not separate them.
- **Set:** no setting.
- **Changed after the data:** a rule for rare states. The team decided (2026-12-16) that a state
  whose left-out value rests on fewer than 30 moves joins the next smaller k, judged by move
  counts only. Here 13 to 15 become one group. E10 re-runs with it before E11's fourth run.
- **Next:** E10's sixth run (rare states pooled; the values the failed gate does not touch must
  come out the same), then E11's fourth run: M4 (`sv_own`, `sv_task`) in real gradients, with
  its bar read in two halves (signal, separation).
- **Files:** [record](iteration-3-memory-and-curve/E10-20261216T083601Z-add056b-pilot/decision.md); Drive zip
  `egrpo-shared/E10/20261216T083601Z-add056b-pilot.zip`, sha256 `033f5184…`.

### State-value credit with rare states pooled: E10's sixth run

- **Why:** E10's fifth run failed one gate on 21 moves made with 14 or 15 candidates left. The
  team decided (2026-12-16) to pool rare states by move counts (`pool_rare_states`) and re-run.
  The rule and four predictions were committed in `40e48bb`, before the run.
- **Expected:** the fifth run's distinct shares stay on the same side of 0.01, and move by less
  than 0.005 (`sv_task`) and 0.001 (`sv_own`); the values the failed gate did not touch come out
  exactly the same.
- **Saw:**
  - all 15 gates and all 4 predictions pass;
  - the rule pooled 13, 14 and 15 (61 moves; V_B = 0.73 ± 0.045), and nothing else;
  - the untouched values, and every output of sections 1-6, came out exactly the same;
  - distinct share of arms I and B: `sv_task` 0.0832 (fifth run 0.0828), `sv_own` 0.00195
    (0.00196).
- **Concluded:** the fifth run's failed gate did not affect its readings; section 7 is read in
  full, as in the fifth run's record. The Colab copy reported `git_dirty: true`; a post-run
  check (`post_run_check.py`) shows the numbers come from the committed code.
- **Set:** no setting.
- **Next:** E11's fourth run: M4 (`sv_own`, `sv_task`) in real gradients, reading this run's
  `state_value_sums.csv`, with its bar read in two halves (signal, separation).
- **Files:** [record](iteration-3-memory-and-curve/E10-20261216T091658Z-40e48bb-pilot/decision.md); Drive zip
  `egrpo-shared/E10/20261216T091658Z-40e48bb-pilot.zip`, sha256 `df467a38…`.

### State-value credit in real gradients: E11's fourth run

- **Why:** a diagnostic, and a re-run of E11 after a named change (`f818244`). E10's fifth and
  sixth runs found, at the advantage level, that M4 singles out the deciding question with 2
  left, and that arm I scored against arm B's values (`sv_task`) separates the arms. This run
  measures both in real gradients at learning rate 0: T = 1.0, 48 games, a new `play_seed`
  (1217), and each game's values from E10's sixth run with that game left out. The bar is read
  in two halves: the signal (the paired ρ₈ gain over per-game credit has a 95% interval above 0,
  for arms I and B) and the separation (distinct share of arms I and B ≥ 0.01). Four
  predictions and the reading rule were committed in `f818244`, before the run.
- **Expected:** a positive ρ₈ gain for arm B and for arm I under `sv_task`; a distinct share
  of at least 0.01 under `sv_task` (about 0.03, assuming real gradients keep a third of the
  advantage-level share, as for per-game credit) and below 0.01 under `sv_own`.
- **Saw:**
  - all seven gates pass; 6 of 8 predictions pass. The ρ₈ values and distinct shares were
    recomputed from the raw Gram matrix after the run, and match;
  - **the signal half does not pass, for either version.** M4 about doubles ρ₈: from 0.063 to
    0.127 for arm B, and from 0.065 to 0.132 (`sv_task`) and 0.136 (`sv_own`) for arm I. B_noise
    halves, from about 117 groups to about 53. But the paired gains (+0.064 to +0.071, SE 0.052)
    have 95% intervals from about −0.04 to +0.17. On the 15 groups with a win and a loss, ρ₈
    rises from 0.38 to 0.64 (SE of the gain 0.15);
  - **the separation half does not pass.** The distinct share under `sv_task` is 0.0039,
    against 0.083 at the advantage level (and 0.082 at the advantage level on this run's own
    samples), so that prediction failed. Under `sv_own` it is 0.0003;
  - **why the separation shrinks** (found after the run): arm I's update under `sv_task` is arm
    B's plus a bonus part. That part is 0.32 of arm B's in size at the advantage level, but
    0.067 in real gradients. The shrink happens inside each sample. It is not that the early
    questions, which carry most of the bonus, are sampled almost surely: their surprisal is
    about 2 nats, as for questions with 2 left. The saved data cannot say more;
  - M4's credit with 2 left holds on the new samples: +0.165 for a deciding question and
    −0.010 for a move that leaves 2, as in E10.
- **Concluded:**
  - by the reading rule committed before the run, M4 is set aside, and H1 and H2 keep per-game
    credit. Its signal gain is not shown at 48 games; its separation does not survive real
    gradients;
  - E10's advantage-level distinct shares for per-move credit overstate the real ones by a
    varying factor (about 3 for per-game credit, 7 for `sv_own`, 21 for `sv_task`), so they are
    upper bounds. E10's reward-form screens used real gradients and are not affected;
  - whether to gather more precision on M4's signal (about three times the games would bring
    the gain's standard error to about 0.03) is a team decision.
- **Set:** no setting.
- **Files:** [record](iteration-3-memory-and-curve/E11-20261216T180348Z-f818244-pilot/decision.md),
  [post-run check](iteration-3-memory-and-curve/E11-20261216T180348Z-f818244-pilot/post_run_check.py); Drive zip
  `egrpo-shared/E11/20261216T180348Z-f818244-pilot.zip`, sha256 `3f06de7a…`.

### M4 in real training, three seeds per cell: E13 (stopped at the check)

- **Why:** a diagnostic, and a new notebook, E13. It revisits M4, set aside at learning rate 0
  by E11's fourth run, where it matters: in real training. Arms B and I, each with per-game
  credit and with M4, at three training seeds each (c = 0.05, 2e-5, 60 updates, λ = 1 for arm
  I), with a verdict of known error rates on learning (moves saved) and on separation (early
  question EIG). It runs as a resumable queue of 12 runs across Colab sessions. A partway check
  after the six per-game runs stops the queue if three seeds can settle neither test. The card,
  predictions, rule and check were committed in `48cf7f8`; the queue ran the code at `17ab8db`.
- **Expected:** the check would likely stop the learning test (a seed spread of M of at least
  0.16 moves); if the tests ran, both would "work"; every per-game run would learn by E12's
  rule, with a KL of at most 0.02 over its last 20 updates.
- **Saw:**
  - stage 1 ran in one session (11 hours 10 minutes on a T4). Every gate passes in all six runs,
    including the reproduction of E12's first update;
  - **the queue stopped at the check.** The seed spread, how much runs of one cell differ, is
    0.36 moves for greedy dev M at update 60 (three seeds need at most 0.16) and 0.029 bits for
    E (at most 0.008). About 7 seeds per cell would settle the learning test and 13 the
    separation test. The prediction for the check held; the separation test, which the card
    made no prediction for, stopped too. Even at the low ends of the spreads' 95% intervals, 4 and 6 seeds would be needed;
  - 4 of the 6 runs learn by E12's rule, and every run's KL stays at or below 0.016;
  - **post-run checks** (`post_run_check.py`, not pre-registered):
    - from the same start, the runs changed greedy dev M by −0.76 to +0.035 at update 60. The two
      arms' mean change over seeds is −0.41 at update 40 (−0.72 to −0.09) and −0.53 at update 60
      (−1.10 to +0.05);
    - the spread is in the length of won games (−0.62 to +0.15 on the games won both times), not
      in losses (every run turned 4 to 9 of the start's 9 losses into wins). One run, arm I at
      seed 2, switched its opening question from Q0 to Q7, more informative on the games it
      opened, after which its games got longer and its dev M did not improve;
    - the repeat of E12's third run (arm B at seed 0) trained on the same games and played the
      first update token for token the same, but parted from the second update on. It reached
      the same dev M at update 60 (8.09 against 8.10) by a different path, with E higher at
      every point by 0.015 to 0.021 (intervals over dev games above 0);
    - arm I minus arm B under per-game credit at λ = 1: +0.07 moves in M and −0.005 bits in E,
      with t intervals over seeds of about ±1.4 moves and ±0.10 bits.
- **Concluded:**
  - no verdict on M4, which has still never been trained with. Runs of one setting differ by
    about as much as the effects the project looks for, and the difference is in the policies
    they end with, so only more runs would narrow it;
  - an interval over dev games does not cover this. E12's comparisons of single runs (its
    effect of c, −0.56) are about one sd of the difference between two runs (0.51);
  - arm B at c = 0.05 and 2e-5 now has four runs, counting E12's third. Three learn, with a mean
    change of −0.60 (−0.93 to −0.28 over runs; two of them share their start). Three seeds, so
    weak evidence for the size; the direction holds in every run.
- **Set:** no setting.
- **Next:** the team decision on M4, test at more seeds or set aside
  ([credit decision](../../docs/decision-2026-12-17-step-level-credit.md); its draft recommended
  setting M4 aside). Decided on 2026-12-17: neither; M4 became the credit rule of the main run. Dated notes went to the re-pricing draft and to E12's third run's record. E8 gets the
  first measured seed spread.
- **Files:** [record](iteration-3-memory-and-curve/E13-17ab8db-818f76f0-pilot/decision.md),
  [post-run check](iteration-3-memory-and-curve/E13-17ab8db-818f76f0-pilot/post_run_check.py); the
  queue's Drive store `egrpo-shared/E13/17ab8db-818f76f0-pilot/`: six run zips (each sha256 in
  `progress.json`, copied to the record) and the session zip
  `sessions/20261217T035058Z-17ab8db-pilot.zip`, sha256 `488bffb8…`.

### E14: the automatic search and the test of H1

- **Why:** E14, pre-registered in "Where iteration 3 stands", below.
  - Part 1, the search: which settings make arm B learn within 60 updates?
  - Part 2, the test of H1: arms B and I in pairs at the setting the search chose, λ = 1, δ = 0.95,
    per-game credit, 60 updates, new seeds. Each run played the 500 test games, and the sessions
    never saw a result.
  - The official `E14_analysis.ipynb` ran once on Colab, on 2026-12-18 at 21:12 UTC. Its verdict
    is the verdict of record. Two local reviews recompute and probe it:
    `notebooks/experiments/E14_search_review.ipynb` (the search) and
    `notebooks/experiments/E14_pairs_review.ipynb` (the pairs, with the same `h1_verdict` function).
- **Expected:** the search would gain a little over the default (a simulation gave 0.46 moves on
  average). "No gain as large as 10%" was the likeliest verdict on H1, because at λ = 1 the two
  arms' updates barely differ at the start (E11; the pre-registration).
- **Saw, the search** ([search findings](../../docs/findings-2026-12-18-e14-search.md)):
  - 17 scored runs of arm B (15 on the L4, 2 on T4s); 3 of them were stopped at update 40 by the
    stop rule. An 18th run was left at update 20 when the search chose, and it is not counted.
  - When the search chose (2026-12-17, 21:43 UTC), its model had 16 search runs and E13's two
    arm B runs. The best searched setting had a 39% chance of beating the default, and 80% was
    needed, so the test ran at the default: c 0.05, 2e-5, β 0.04, T 1.0.
  - Runs of one setting differ a lot: the model put the spread between seeds at 0.46 moves of dev M.
    The L4 scored 0.21 moves lower than T4s (sd 0.16), as one shared offset.
  - High learning rates gave both the best runs and the worst. The two best scores came at 6.1e-5
    and 7.0e-5, and the three runs that the stop rule ended at update 40 had rates from 5.2e-5 to
    8.4e-5.
- **Saw, the test of H1** ([findings](../../docs/findings-2026-12-18-e14-h1-test.md)):
  - 10 complete pairs (4 on T4s, 6 on the L4). Arm B's test M was 8.478, and arm I's 8.534. Not
    counted: pair 5 (arm B stopped at update 35, arm I never started) and pair 57 (stopped early).
  - The bonus saved −0.056 moves, 95% interval −0.323 to +0.212, against a bar of 0.848 (10% of
    arm B's M). Success changed by −0.3 percentage points.
  - The verdict is the same on each GPU type alone, without the four pairs that hold a run
    continued by a second session, and with any one pair left out.
  - A saving as large as the bar is rejected (one-sided p = 0.00002). The largest saving
    consistent with the data is 2.5% of M.
  - Both arms beat the untrained start on the test games by about 0.5 moves: arm B −0.50 (−0.69
    to −0.31), arm I −0.44 (−0.70 to −0.19). The start was measured on a T4; on T4s alone the
    changes are −0.50 and −0.69. On the dev games, neither change is clear at update 60.
  - The arms played alike. Early-question EIG, I − B: +0.002 bits (−0.014 to +0.018). Losses
    and the length of wins did not differ between the arms.
  - In training, only about 1.4% of arm I's advantage differed from arm B's (1 − cos²(A_I, A_B)
    on its own games). That is about what the start gives at E14's move cost: 1.7% at the first
    update. The 3.1% of the arm-separation report was at c = 0.01; on E14's games c = 0.01 would
    give about 5%. Arm I's late KL was 1.29 times arm B's (0.89 to 1.86).
  - The T4 pairs leaned towards arm I (+0.195) and the L4 pairs against it (−0.223), p = 0.051, a
    comparison chosen after the data. Arm I's mean differed by GPU type (by 0.42 moves) and arm
    B's did not, but arm B's interval (±0.38) cannot rule out a difference of that size. GPU
    type and seed set are tangled.
  - The five runs that a second session continued (B-p02, B-p03, B-p04, I-p03, I-p55)
    continued from their trained weights.
- **Concluded:**
  - H1 is not supported at λ = 1 with per-game credit, at the default setting, within 60
    updates. The verdict is "no gain as large as 10%".
  - A likely reason is that the bonus barely changes a per-game update.
  - Confidence is high within that scope. The scope does not cover λ = 0.2, 150 updates or
    per-move credit.
  - E15 (per-move credit, the same test games) found a gain at the bar. The two differ in credit,
    seeds, GPUs, code and design, so side by side they are a description: whether the credit
    rule explains the difference was not tested.
  - The search found no setting better than the default, which the main run already uses.
- **Set:** no setting. No main-run setting may be chosen from the test's result (guidance 4).
  E14 played the whole 500-game test split, before E15 did (its start on 2026-12-17 from 21:45
  to 21:56 UTC; E15's start from 22:20 to 22:30).
- **Changed after the data:** no rule or prediction. The reviews' descriptive sections were
  planned after the result files were opened.
  - The results were first opened while one session was still running. A first version of the
    record used the 9 pairs then available (commit `d61efa1`) and gave the same verdict.
  - Pair 56 then finished by itself and was counted by the official analysis. Pair 57 began just
    before the analysis, was stopped early, and is not counted.
  - An independent review on 2026-12-18 (three reviewers who had not written the record) found
    no error that changes the choice or the verdict. It corrected some readings, and found that
    the progress line of a test run printed its measurement's seconds, which track test M. The
    record's "Note added after the review" lists every change.
- **Files:** [record](iteration-3-memory-and-curve/E14-c43aa2b-f21c0a69-pilot/decision.md), the
  official analysis in the record's `analysis/` folder, and the two findings reports above. The
  Drive zips are in `egrpo-shared/E14/c43aa2b-f21c0a69-pilot/results/`, and each test run's
  sha256 is in the record's `runs.csv`.

### The main run with M4 credit: E15

- **Why:** the main run, decided by the team on 2026-12-17 after E13 was closed
  ([main-run decision](../../docs/decision-2026-12-17-main-run.md)). It gives the project's
  verdicts on H1 and H2 with M4 as the credit rule of every arm
  ([credit decision](../../docs/decision-2026-12-17-step-level-credit.md)). Arms B, I and U at 4,
  4 and 2 runs (training seeds 40 to 43), 60 updates each at c = 0.05, learning rate 2e-5 and
  λ = 1, sized by E13's seed spread. H1 is read on M over the 500 test games after update 60
  (bar: 10% of arm B's M, with at most 2 points of wins lost). H2 is read on the area under the
  greedy dev learning curve, arm B against arm I and arm U against arm I (bar: 5% of the
  reference arm's area). Each contrast gets a 95% t interval with the spread pooled over all 10
  runs. The design, predictions and rules were committed before any run; the queue ran the code
  at `f8c706a`.
- **Expected:** *no gain as large as the bar* for H1 and both halves of H2 (E11 found M4 barely
  separates the arms in real gradients, and E13 found arms I and B the same under per-game
  credit); at least 3 of the 4 arm B runs learn; a seed spread of test M of at most 0.5 moves;
  every run wins at least 95% of the test games and keeps its KL to the start at most 0.02.
- **Saw:**
  - the start and all 10 runs ran in one T4 session (18 hours 44 minutes). The start reproduced
    E13's (dev M 8.84, probe EIG 0.5866), every gate passed in every run, and the health stop
    passed after B40, I40 and U40;
  - **H1: supported.** Test M after update 60 is 8.25 for arm B and 7.36 for arm I: a gain of
    0.89 moves (0.63 to 1.16) against a bar of 0.82. Arm I won 0.8 points more of the test
    games. All four arm I runs end below all four arm B runs;
  - **H2, first half: no gain as large as the bar.** Curve area 8.54 for arm B and 8.41 for
    arm I: 0.13 (−0.15 to +0.41) against a bar of 0.43;
  - **H2, second half: no gain as large as the bar.** Curve area 8.27 for arm U: arm U minus
    arm I is −0.14 (−0.48 to +0.21) against a bar of 0.41;
  - the predictions for H2 held, and so did the spread of test M (0.16) and the win share (95.6%
    to 99.6%). The prediction for H1 failed, and so did arm B's learning (2 of 4 runs fell by
    0.5 on the dev games) and the KL bound in all six runs of arms I and U (0.043 to 0.062,
    against 0.012 to 0.019 for arm B);
  - **post-run checks** (`post_run_check.py`, not pre-registered; check 9 was added after an
    independent review on 2026-12-18, and the record's dated note reports it):
    - H1's interval stays above 0 under every method tried (Welch, Bonferroni for three
      hypotheses, pairs by seed, an exact permutation test with p = 0.029), but the gain as a
      share of arm B's M is 10.8% with an interval of 7.6% to 14.1%. The intervals cover new
      training seeds on these 500 test games. Allowing for a new draw of test games as well
      widens H1's interval to 0.59 to 1.19. On the dev games the same checkpoints give a gain
      of 0.47 (−0.03 to +0.97), 5.7% of arm B's dev M;
    - H2's first half is a narrow *no*: its high end, 0.409, is 0.018 below the bar. It reads
      *inconclusive* under Welch's interval, a Bonferroni correction, arms B and I pooled alone,
      and with any one of 9 of the 10 runs left out. The second half stays *no* under most of
      these;
    - every arm improved on the test games from the start's 8.98. Arm I's gain over arm B is
      mostly shorter won games (0.67 of the 0.89 moves): it asks 0.88 fewer questions per
      game, 0.29 fewer wasted questions with 2 left, and more informative early questions
      (+0.057 bits);
    - arm I's lead on the dev games comes late: arm B minus arm I is −0.14 at update 20, +0.29
      at 40 and +0.47 at 60. The curve area gives update 60 half the weight of updates 20 and
      40, so a late lead moves it little;
    - no measure detectably separates arm U from arm I (2 runs of arm U; test M, U − I +0.02,
      −0.30 to +0.35). Arm U's bonus adds up to about 1 in every won game (0.995 to 0.997 in
      training), so it hardly differs between won games. What it changes is where the credit
      lands within a game;
    - arms I and U moved further from the start than arm B (KL over the last third 0.054 and
      0.045, against 0.014), more than E13's per-game runs (at most 0.019) or E12's arm B at
      1e-4 (at most 0.024). Their credit per move has a positive mean of +0.10 to +0.12, all of
      it from the bonus; the task part is centred and as large as arm B's;
    - test M spreads 0.16 moves between runs (95% interval 0.11 to 0.33), against E13's 0.36
      for dev M, so H1's interval came out at ±0.27 instead of the planned ±0.60. Dev M at
      update 60 spreads 0.30.
- **Concluded:**
  - at c = 0.05, learning rate 2e-5, λ = 1 and 60 updates, with the bonus credited per move by
    M4, **H1 is supported, just at its bar**: firm that arm I plays better than arm B on these
    unseen test games, not firm that the gain reaches 10%;
  - **H2: no gain as large as the bar, in either half.** The bonus did not lower the curve area
    by 5%, and discounting it did not help by 5%. The first half's *no* is narrow;
  - **E14's test of H1, with per-game credit and otherwise the same setting, found no gain**
    (D −0.06, −0.32 to +0.21, bar 0.85; 10 pairs, on the same test games; "E14: the automatic
    search and the test of H1", above). The two are never pooled. Side by side they suggest the
    bonus lowered M only when credited per move. M4 was chosen at learning rate 0 for its
    promise to separate the arms, so H1's support holds for that choice of credit;
  - what is not ruled out: there is no arm S, and arms I and U moved further from the start
    than arm B, pushed by a bonus that is not centred. So part of the gain may come from that
    push rather than from information as such. Arm U's match with arm I cannot tell the two
    apart, since arm U gets the same push. Arm S or a centred bonus under M4 would settle it;
    neither was run.
- **Set:** no setting.
- **Files:** [record](iteration-3-memory-and-curve/E15-f8c706a-d29714d5-main/decision.md),
  [post-run check](iteration-3-memory-and-curve/E15-f8c706a-d29714d5-main/post_run_check.py),
  `test_games.csv` (the per-game rows H1 rests on); the queue's Drive store
  `egrpo-shared/E15/f8c706a-d29714d5-main/`: the start's and the ten runs' zips, with each run's
  final LoRA adapter (each sha256 in `progress.json`, copied to the record), and the session zip
  `sessions/20261217T221856Z-f8c706a-main.zip`, sha256 `44d93177…`. Dated notes went to the
  main-run, per-move credit, pricing and per-move-credit-screen decisions, to E11's fourth run's
  and E13's records, and to the step-level-credit and arm-separation findings.

### Where iteration 3 stands

**Done:** memory is fixed.

**Open:**
- **The learning signal.** No measured lever reaches ρ₈ = 0.5.
  - Per-move credit by M1 or M2 adds nothing (E11's second run).
  - Per-move credit by M4, the policy's own state values, removes the outcome's noise from
    the credit of moves made with 2 left (E10's fifth and sixth runs). In real gradients it
    about doubles ρ₈ (0.063 to 0.127 for arm B), but one draw of 48 games cannot tell the gain
    from 0 (E11's fourth run). By the committed rule, it was set aside (revisited by the team on
    2026-12-17). E13 then tried to test it in real training, but stopped before any M4 run: runs
    of one setting differ too much for three seeds per cell (about 7 would be needed to test
    learning). E15 then trained every arm with M4, and it trained stably. E15 does not test it
    against per-game credit; E15 beside E13 and E14 is a description only ("The main run with
    M4 credit: E15", above).
  - Filtering to groups with a win and a loss at temperature 1.0, pooled over E4 and E11's two
    runs, gives ρ₈ = 0.38 (0.13 to 0.62). That is three draws, but the interval is still wide,
    so it is weak evidence for the value.
  - Temperature 1.3 doubles the share of groups with a win and a loss, but its gain in ρ₈ over
    temperature 1.0 did not replicate.
  - Screens of 48 games per temperature cannot rank levers whose ρ₈ differs by less than about
    0.2 at temperature 1.0.
- **The reward's exchange rate** (E10's third and fourth runs). A larger move cost aims the
  update more at wasted questions, but makes it less consistent, on every draw. Whether
  re-priced updates still add up over a run was inconclusive at learning rate 0, so the GPU
  probe tests c = 0.05 against c = 0.01 in real training.
- **Real training at c = 0.01** (E12's first two runs). Sixty updates did not lower dev M by
  the bar, at 2e-5 or at 1e-4. At both learning rates the policy moved toward fewer early
  guesses (greedy losses 9 to 3, and 9 to 2), not toward fewer wasted questions. At 1e-4 won
  games got longer and wasted questions rose, and on the way greedy play lost 10 to 11 games
  at the move limit. That is one seed per setting.
- **Real training at c = 0.05** (E12's third and fourth runs). At 2e-5 greedy dev M fell by
  0.74 (−1.19 to −0.30), which passes the rule: the first setting to improve play from the hint
  start. Most of the fall is shorter greedy wins, from cutting long endgame loops. Sampled play
  did not improve, and a third of the fall rests on four games. At 1e-4 greedy dev M fell by
  0.49 (−0.94 to −0.05) after swinging up by 1.09 at update 20, short of the rule; sampled play
  improved by 1.01, the only setting where it did. Neither run cut wasted questions with 2 left.
  One seed per setting.
- **Real training at c = 0.05 and 2e-5, at more seeds** (E13's stage 1). Arm B now has four
  runs at this setting, counting E12's third: they changed greedy dev M by −0.74, −0.75, −0.31
  and −0.615 at update 60, a mean of −0.60 (−0.93 to −0.28 over runs), and 3 of the 4 learn by
  the rule. Arm I at λ = 1 changed it by −0.76, −0.755 and +0.035. Runs of one setting differ
  with an sd of about 0.36 moves at update 60, so a difference between two single runs, such as
  E12's comparisons, varies with an sd of about 0.51. The control at c = 0.01 has one run.
  E14's test of H1 then trained arm B ten more times at this setting, also with per-game credit
  (4 runs on T4s, 6 on an L4): greedy dev M changed by −0.20 at update 60 (−0.46 to +0.06), and
  2 of the 10 runs learn by the rule; on the 500 test games, M fell by 0.50 (−0.69 to −0.31).
- **The separation of arms I and B: answered in training by E15, with M4 credit.** Before E15
  it needed a design change. The candidates were:
  - a larger λ (at the start, 0.028 at λ = 1; but over three draws its pick is eligible in only
    1 of 3 folds; E10's fourth run);
  - the average-information bonus (0.165 at w = 1), or a penalty on wasted questions (0.22),
    both in every fold (E10's fourth run);
  - a start where information and outcome come apart;
  - M4 with arm I scored against arm B's values. It gave 0.083 at the advantage level, but
    0.0039 in real gradients at learning rate 0 (E11's fourth run), so it was set aside then.
    The team revisited it on 2026-12-17;
  - PODS, which separates the arms only because they train on different games.

  **The other candidates were set aside on 2026-12-17, superseded by M4.** (Added 2026-12-18: one
  of them, the larger λ, was adopted together with M4, as the next sentence says. The ones set
  aside are the other bonus forms, another start, and PODS.) The team kept the
  abstract's bonus at λ = 1 and credited it per move, instead of changing the reward or the
  start. A different bonus form would test a different hypothesis from the abstract's H1. In
  real training, M4 did separate the arms (E15): after 60 updates arm I asked fewer and more
  informative questions than arm B, and played the test games in 0.89 fewer moves. With
  per-game credit, E14's ten pairs did not separate them (D −0.06). A possible reading, not
  measured: at each state the bonus favours the more informative question in every update, so
  its small share of the gradient keeps one direction and adds up over a run. The alternative
  is not ruled out: the bonus is not centred, so arms I and U got a larger push toward their
  own sampled questions.

**Next (decided 2026-12-16):** the GPU probe on arm B, c in {0.01, 0.05} × learning rate in
{2e-5, 1e-4} (E10's fourth run). It is a new notebook, E12: one setting per Colab session, about
2 hours each. The exploit checks for c = 0.05 are written out in E12's card instead of an E2 run;
E2 re-runs only if c = 0.05 is adopted. The dev evaluation now also counts the endgame's wasted
questions (`game_summary`: `questions_at_two_left`, `zero_eig_at_two_left`). All four settings
have run ("E12's four settings, compared", above). Only c0.05_lr2e-5 learned, so the card's
table names re-pricing as the lever: next is a team decision on re-pricing
([pricing decision](../../docs/decision-2026-12-16-reward-pricing.md)). If c = 0.05 is adopted, E2
re-runs at the new c, then E4, E5, E6 and E8. (Decided on 2026-12-17: c = 0.05 was adopted for the
main run directly, and this chain was not re-run.)

**E13 (pre-registered 2026-12-16, run 2026-12-17),** M4 in real training: arms B and I, each
with per-game credit and with M4, at three training seeds each (c = 0.05, 2e-5, 60 updates).
Its stage 1, the six per-game runs, ran in one session, and its partway check stopped the queue
before any M4 run: three seeds can settle neither the learning test nor the separation test
("M4 in real training, three seeds per cell", above). Stage 1 also gave c = 0.05 at 2e-5 at
two more seeds, which the draft pricing decision's option B asks for (a dated note there).
Every session opened the notebook from this link, at the commit that sets `GIT_REF` to
`17ab8db`:
`https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/72321951c26b5f6ea26a27ef9de82f161110c36c/notebooks/explore/E13_per_move_credit_in_training.ipynb`.
Whether to test M4 at more seeds was a team decision
([credit decision](../../docs/decision-2026-12-17-step-level-credit.md)), made on 2026-12-17 and
described below.

**Pre-registered (2026-12-17): E14,** an automatic search, then a paired test of H1. Until now each
setting was tested by hand, one idea at a time. That showed what limits the learning signal and
found one setting that learned once (E12's third run). With several Colab GPUs the team now takes
up a direction it had left open: let an algorithm choose the next setting from all results so far.
- **The search.** 18 runs of arm B, 60 updates each, over the move cost (0.02 to 0.20), the learning
  rate (1e-5 to 1e-4), β (0.01 to 0.10) and the sampling temperature (1.0 to 1.3). The score is
  greedy dev M after update 60, minus the start's 8.84. The search starts from E12's four runs, and
  it repeats its leading setting on new seeds, because one good run can be luck.
- **The test of H1.** Arms B and I (λ = 1, δ = 0.95) in pairs at the chosen setting, on new seeds,
  measured on the 500 test games. The run notebook hides the results of these runs, and one
  person opens them, once, after every session has stopped, so nobody's choice of when to stop
  can follow a result. The verdict rule is in the card of `E14_analysis.ipynb`, and the number of
  pairs below.
- **What to expect.** In a simulation on 300 made-up score surfaces, with a seed-to-seed spread of
  0.3 moves, the search gained 0.46 moves over the default setting on average, and settings picked
  at random 0.40. So the algorithm helps a little, and most of the gain comes from trying many
  settings and repeating the best ones. At λ = 1 the
  two arms' updates barely differ at the start (E11), so "no gain as large as 10%" is the likeliest
  verdict.
- **Two GPU types (decided on 2026-12-17, before the first run).** One member has an L4 hours before
  the others have T4s, so the search uses both. Earlier runs all used T4s. The two types round
  numbers differently, and a common difference could be mistaken for a better or worse setting. The
  search's model therefore has one unknown offset for all L4 runs (expected within about 0.4
  moves). In 150 simulated searches, mixing the types cost nothing measurable: the gain over
  the default was 0.47 moves with T4s only, and 0.45 to 0.49 with an L4 that scored 0.3 moves lower,
  the same, or 0.3 higher. The offset term made no clear difference either (at most 0.02 moves, se
  0.01); it is kept as a safeguard. The team accepts the worst case, a slightly worse setting,
  because H1 does not depend on it: both runs of a pair use the same GPU type, T4 pairs (from 1) and L4 pairs
  (from 51) have their own seeds, and a run is only continued on the type it started on. The
  verdict uses all pairs; the analysis also shows each type on its own.
- **Beside E13.** E13 asks about the credit rule at one fixed setting, and E14 about the settings
  with per-game credit. E14 reads E13's arm B runs at seeds 1 and 2 if they are finished, and never
  E13's arm I. It changes nothing in E13's queue.

**What E14's test of H1 can claim (added 2026-12-17, while the search ran, before anyone could see
an I-vs-B result).** E14 is meant to help answer H1, not only to tune. Its second part is therefore
a test, not a pilot: the setting comes from arm B's runs alone, the seeds and games were fixed
before the first pair, the verdict rule was written before the first run, and nobody sees a result
until every session has stopped. E13's results, pushed the same day, set the number of pairs and
sharpen the limits below. Each limit narrows what the verdict covers; none of them stops the test.
- **At least 6 complete pairs (12 runs).** E13 measured how far runs of the same setting land
  apart: 0.36 moves between training seeds (95% interval 0.22 to 1.04, from six runs), so the
  difference within one pair varies by about 0.5 moves. With that spread, 2 or 3 pairs would most
  likely end "inconclusive". In a simulation of the verdict rule, 6 pairs give a clear verdict 89%
  of the time if the bonus does nothing ("no gain as large as 10%"), and 97% if it saves 1.2 moves,
  about 15% ("supported"). If the true gain sits near the 10% line, "supported" stays below about
  45% at any number of pairs. 6 pairs cost about 25 T4-hours or 15 L4-hours. More pairs are
  welcome. Each session's progress line, `H1 test at …: N pairs complete`, gives the count without
  any result: decide when to stop from that count and the time left, never from a result.
- **The bonus weight is 1, not the planned 0.2.** At the hint start, the share of arm I's
  advantage that differs from arm B's is 0.16% at λ = 0.2 and 3.1% at λ = 1
  (`docs/findings-2026-12-13-arm-separation.md`), so at 0.2 the bonus could hardly change the
  training. The verdict answers H1 for λ = 1 and δ = 0.95. λ = 0.2 is not tested here, and moving
  the main runs to λ = 1 would need a written team decision (guidance 3 under "Adding an
  experiment" in `notebooks/experiments/README.md`).
- **60 updates, not a main run's 150.** Every claim reads "within 60 updates".
- **One setting, chosen for arm B.** The verdict holds at that setting. Because arm I played no part
  in choosing it, the choice does not favour the bonus; a setting that suits arm I better could
  give a different answer.
- **H2 is not tested.** The analysis shows each arm's area under the dev learning curve as a
  description, without a verdict rule, and E14 has no arm U.
- **The test games are now used.** The I-vs-B runs, and the untrained start once, play all 500
  test games with 16 candidates, the whole test split at that size. The main runs should play new
  test games, for example a fresh set drawn from the same animals with rosters that no split has
  used. If they reuse these 500, their report must say that E14 played them first. Either way, no
  main-run setting may be chosen by E14's I-vs-B result (guidance 4 under "Adding an experiment" in
  `notebooks/experiments/README.md`).

Every session opens the run notebook from this link:
`https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/50f68f3b61ab11a249438911073f6c94570befff/notebooks/explore/E14_automatic_search.ipynb`.
When all sessions have stopped, one person opens the analysis:
`https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/50f68f3b61ab11a249438911073f6c94570befff/notebooks/explore/E14_analysis.ipynb`.

**Decided 2026-12-17: E13 is closed, and the main run is E15.** The team chose neither more M4
seeds in E13 nor setting M4 aside. M4 becomes the credit rule of every arm in one main run, E15,
which gives the verdicts on H1 and H2
([main-run decision](../../docs/decision-2026-12-17-main-run.md);
[credit decision](../../docs/decision-2026-12-17-step-level-credit.md)). E15 trains arms B, I
and U at 4, 4 and 2 seeds (40 to 43), 60 updates each at c = 0.05, 2e-5 and λ = 1, and plays the
500 test games at the start and after each run's last update. Its queue holds the start and 10
runs, about 18 T4-hours, and resumes across sessions as E13's did. Every session opens the
notebook from this link, at the commit that sets `GIT_REF` to `f8c706a`:
`https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/3682f358a904c657cd593c3af13d8f31cd10be21/notebooks/explore/E15_main_run_h1_h2.ipynb`.

**E15 finished on 2026-12-18,** in one session ("The main run with M4 credit: E15", above). At
its setting, with the bonus credited per move, H1 is supported, just at its 10% bar, and neither
half of H2 reaches its 5% bar (the first half narrowly). No measure separated arm U from arm I.
What the run cannot rule out: with no arm S, and with arms I and U moving further from the start
than arm B, part of the gain may come from that larger push rather than from information as
such. Arm S under M4, a centred bonus under M4, or an arm B run matched to arm I's KL would
settle it; none is planned. E14's test of H1, with per-game credit on the same test games, found
no gain as large as 10% (D −0.06, −0.32 to +0.21). The two are reported apart and never pooled.

**The team decision (made on 2026-12-17).** The list is kept as it stood before the decision. It
chose among:
- re-pricing the move cost to c = 0.05, the row E12's table names;
- a new learning-rate rule in E4 (E12 gives no support for 1e-4: it swung in both of its runs);
- more losses per game (a higher temperature or a harder start);
- more precision on per-move credit by M4, the policy's own state values. It about doubled ρ₈
  in E11's fourth run, but did not pass the bar at 48 games, and it does not separate the arms
  at learning rate 0 (it did in training: E15) (M1 and M2 did not pass in E11's second run;
  method 3, the greedy controller's values, would give the deciding question no credit:
  `docs/findings-2026-12-16-step-level-credit.md`). A
  test in training needs about 7 seeds per cell, about 41 more T4-hours (E13; its own
  [draft decision](../../docs/decision-2026-12-17-step-level-credit.md));
- a review of the design (λ, the scaling, the start) before more GPU time.

Whatever is chosen, its owner notebook re-runs first, then E6, then E8.

**What was chosen:** re-pricing to c = 0.05 and M4 as the credit rule, with λ = 1, at the same
learning rate, temperature and start, in one main run of 60 updates (E15). The owner notebooks,
E6 and E8 were not re-run: the main-run decision fixed the run length, and E13 had measured the
seed spread. So E2 and E5 were never run at c = 0.05 and λ = 1. Their main exploit checks were made in the later
notebooks instead: every win beats every loss (E12 for arm B; E13 and E15 in code, for the arms with
a bonus too), and guessing early does not pay (for arm B).

**What `feat/guided-grpo` leaves open, and why (2026-12-18).** This branch ends with E15. Each
item still open is listed here with the reason it is not settled on this branch:
- **Settled by decision; the write-up waits for the final docs round.** The team decision above
  was made on 2026-12-17: the main run uses c = 0.05 at 2e-5, λ = 1 and M4 (main-run decision).
  Some lines do not show this yet:
  - the pricing draft still reads *open*;
  - section 4 still shows `shared.json`'s values (c 0.01, λ 0.2, and 150 updates pending E6);
  - the list above and "then E6, then E8" are not marked as decided;
  - the notebooks README's table of departures from the abstract lacks the main run's;
  - the root README's "Current state" predates all training;
  - the section 9 rows on temperature 1.3 are still open.

  These lines span both main-run branches: this one, and `feat/hyperparameter-tuning`, which
  records E14. So they are edited once, after both branches merge, to avoid conflicting edits;
  the team decided this on 2026-12-18. E6 and E8 were planned for the 150-update design. The
  main-run decision fixed the run length at 60 updates, and E13 and E15 measured the seed
  spread directly, so neither is needed for the verdicts recorded so far.
- **Not run, by design: arm S under M4, a centred bonus under M4, and an arm B run matched to arm
  I's KL.** Each would show whether E15's gain comes from information or from the uncentred
  bonus's push. The main-run decision fixed the arms at B, I and U within about 18 T4-hours.
  Any of these would be a new, pre-registered run. The verdicts on H1 and H2 do not depend on
  them; the explanation of H1's gain does.
- **M4 against per-game credit in training: not tested, by design.** E13 was closed, and the main
  run uses M4 for every arm. E15 beside E13 and E14 is a description only.
- **Why the bonus's share of the gradient adds up over a run** (section 9): not measured. It would
  need per-move gradients through training. E15 measured directly the separation that this
  diagnostic was meant to predict.
- **Owned elsewhere:**
  - the `train_worker` resume fault: with a KL weight above 0, a run resumed inside itself
    through `rl_pipeline.train.train_worker` restarts from the policy's first weights. It was
    found on `feat/hyperparameter-tuning`, where E14 works around it, and it is not fixed in
    `src/rl_pipeline/train.py`. No run on this branch resumed inside itself (E13 and E15 each ran
    in one session), so no record here is affected. Do not resume a run through that path until
    it is fixed;
  - E10 and E11 clone `feat/guided-grpo` by name (`GIT_REF`). Until the final docs round pins
    them to commits, this branch must not be deleted after it merges.

**What `feat/hyperparameter-tuning` leaves open, and why (2026-12-18).** This branch ends with
E14. Each item still open is listed here with the reason it is not settled on this branch:
- **Settled by decision.** The main-run decision (2026-12-17) settles three questions that E14's
  record first put to the team. E14 and E15 are reported apart and never pooled; side by side they
  are a description. λ = 1 was adopted by written decision, so λ = 0.2 is not run. And the
  search's setting, the default, is the main run's setting, so the search changes no setting.
- **Not run, by design: a direct test of the credit rule.** It would train arms B and I with
  per-game and with per-move credit in one design, on the same seeds and GPU type, with arm S.
  The main-run decision spent the budget on E15 instead. Any such test is a new, pre-registered
  run. The verdicts on H1 do not depend on it; the explanation of why E14 and E15 differ does.
- **Not needed for any verdict:**
  - the start's dev M on the L4. Only one session's Colab output printed it, and it was not
    saved. The start check bounds it to 8.59 to 9.09. The test of H1 compares arms within a GPU
    type, and the start was compared on a T4;
  - whether E15's arm B falls into the loop of the stuck-with-2 endgame that E14's search found.
    E15's zips can show it (move-limit losses at update 20);
  - the serving cost. The official summary averages it over runs on two GPU types with
    different prices and speeds, so it describes neither. No hypothesis depends on it.
- **A standing rule for any later main run:** play new test games, or say in its report that E14
  and E15 played these 500 first. No later main run is planned.
- **Known limits of E14's code, found by the review; none changed a result.** E14 is closed, so
  they are recorded here, not fixed, apart from the first:
  - the progress line of a test run printed the seconds its measurement took. They track test M
    (r = 0.80 over the 12 L4 runs). Nothing shows that anyone used them: sessions were stopped by
    the pair count. `rl_pipeline.progress.measure_line` now hides them for test runs;
  - `E14_analysis.ipynb` warns, but goes on, while a run is still open (pair 57's arm B was);
  - the run notebook's card says that runs still training at the choice are finished, but the
    code does not finish them (search-18 stayed at update 20);
  - `pair_table` trusts the run names for the pairing; `E14_pairs_review` checks seeds and GPU
    types itself. A pair is dropped after two failures of either run; no test run failed.
- **The `train_worker` resume fault** (in `feat/guided-grpo`'s list above). E14 found it, and its
  own resume code (`src/rl_pipeline/search_run.py`) works around it. E14's five continued runs
  used that code and continued from their trained weights. Fixing `train_worker` and writing it
  up wait for the final round of documents, by the team's choice (2026-12-18). Until then, do
  not resume a run through `train_worker`.
- **The final round of documents** (by the team's choice, as in `feat/guided-grpo`'s list): the
  pricing draft's status, section 4 and the other project-wide lines. E14 adds dated notes to the
  pricing draft, E12's third run and E13's record, so that they carry its evidence until then.

**Update (2026-12-18, the final round of documents).** The write-up items in the two lists above
are done: the pricing decision is marked as decided, section 4 lists the main runs' values, the
lists above are marked as decided, and the notebooks README, the root README and section 9 are
up to date. `train_worker` now restores the trained weights on resume, with a test. Every live
notebook clones `main`. What stays open is in the next section.

### What iteration 3 found, and what it leaves open

Iteration 3 closed on 2026-12-18. Each line below repeats a conclusion recorded above or in the
named record; nothing here is a new result.
- **Memory.** Micro-batch 2 fits the worst-case update on a T4 (E1), and runs of 60 updates stayed
  within memory (E12 to E15).
- **Why nothing had learned.** At c = 0.01 and 2e-5, two independent updates agreed only about 13%
  (E4). No cheap lever brought that to 50% (E10, E11).
- **What made arm B learn.** c = 0.05 at 2e-5 (E12's third run). Over more seeds the gain on the dev
  games varies a lot (E13, E14). On the 500 test games the mean gain is about 0.5 moves with
  per-game credit (E14), and every arm B run improved with M4 (E15).
- **Seeds.** Runs of one setting differ by about as much as the effects the project looks for
  (E13), so the tests of H1 used 4 to 10 runs per arm.
- **H1, with the bonus credited per move: supported, just at its bar** (E15; 0.89 moves, 0.63 to 1.16,
  bar 0.82). It is firm that arm I plays better than arm B there, and not firm that the gain
  reaches 10%.
- **H1, with the bonus credited per game: no gain as large as 10%** (E14; −0.06 moves, −0.32 to
  +0.21, bar 0.85).
- **H2: no gain as large as its 5% bar, in either half** (E15); the first half's *no* is narrow.

**What it leaves open:**
- **Why E14 and E15 differ.** They differ in the credit rule, and also in seeds, GPU types, code and
  design. No run tested the credit rule directly.
- **Whether E15's gain comes from information.** There was no arm S, and arms I and U moved further
  from the start than arm B.
- **Other settings.** λ = 0.2, runs of 150 updates, and other start models were not tested. The
  verdicts hold for the 500 test games that both experiments played.

## 8. Threads that run across the iterations

### 8.1 The learning signal

1. **Iteration 1.** Nothing learned at 2e-5, from a start that won by chance. At 1e-4, arm I's
   questions changed, but play did not improve.
2. **Iteration 2.** The hint gave a start that wins 93%. But at 2e-5, E4, E5 and E6 still did not
   improve play.
3. **Iteration 3.** E4 measured why: an update of 8 groups is about 87% noise (ρ₈ = 0.13). Almost
   all the signal sits in the few groups with a loss, because all-won groups differ only by a
   move cost of 0.01 per move. E10 and E11 found that filtering and a slightly hotter sampler
   help, but not enough (best ρ₈ = 0.23 against a bar of 0.5). E11's second run then found
   that the hotter sampler's gain does not replicate, and that ρ₈ at temperature 1 varies
   widely between draws of samples (0.005 and 0.125 on the same games). A third draw gave 0.094
   on those games (E11's third run), which fits sampling noise. E10's third and fourth runs
   found that a larger move cost aims the update more at wasted questions, but makes it less
   consistent. Whether re-priced updates still add up was inconclusive at learning rate 0, so
   E12 tests it in real training. Its control, at today's setting, trained arm B for 60
   updates: the policy moved toward resolving before guessing, not toward fewer wasted
   questions, and dev M did not fall by the bar. At 5 times the learning rate (E12's second
   run) it moved the same way, faster and less stably, and wasted more questions. At c = 0.05
   (E12's third run) greedy dev M fell by 0.74, mostly from shorter wins, but sampled play did
   not improve. At c = 0.05 and 1e-4 (E12's fourth run) it fell by 0.49, short of the bar,
   after a swing at update 20, and sampled play improved. No setting cut wasted questions with
   2 left. Only c = 0.05 at 2e-5 passed the rule, so E12's table names re-pricing. E13 then
   ran that setting at three seeds for each arm. On average greedy dev M fell (−0.53 at update
   60, −1.10 to +0.05 over seeds), but runs of the same setting ended far apart (an sd of 0.36
   moves), and a repeat of E12's third run at its own seed took a different path from the
   second update on. E14's search trained arm B 17 more times at other settings and found none
   that its model judged better; its test of H1 trained arm B ten more times at this setting,
   lowering M on the 500 test games by 0.50 (−0.69 to −0.31), while greedy dev M fell less
   clearly (−0.20, −0.46 to +0.06). The main run, E15, trained arms B, I and U at that setting
   with M4 credit.
   Every run improved on the 500 test games, from the start's 8.98 to 8.25 for arm B, 7.36 for
   arm I and 7.38 for arm U (means over runs). On the dev games, 2 of the 4 arm B runs fell by
   the rule's 0.5.

**Tested in iteration 3:** credit per move, as M1 or M2, does not raise the signal. It turns
the update only 3% to 12% away from per-game credit (E11's second run). M4, the policy's own
state values, removes the outcome's noise from the credit of moves made with 2 left, at the
advantage level (E10's fifth run). In real gradients it about doubles ρ₈ (0.063 to 0.127 for
arm B), but the paired gain (+0.064, SE 0.052) is not shown at 48 games (E11's fourth run).
In real training M4 was not tested against per-game credit: E13 stopped before its M4 runs,
because three seeds per cell cannot settle a test with runs that differ this much. E15 then
trained every arm with M4. Every gate passed in its ten runs. Against E13's per-game runs, greedy
dev M at update 60 was 0.49 moves lower with M4 for arm I and about the same for arm B (0.05
higher); other seeds and sessions, so a description only.

### 8.2 GPU memory

1. **Iteration 1.** E1 found that the model fits with checkpointing, at 66% of the T4, on games
   of the initial length.
2. **Iteration 2.** The hint raised the token limits. E6 then crashed when one long game set the
   width of a whole update, and E1 reproduced the crash at micro-batch 4.
3. **Iteration 3.** Micro-batch 2 fits at 73.5%, with the update unchanged under dr_grpo.

**Unmeasured only at 150 updates:** the 2-row trainer over a run of the first planned length.
E6's next run would show it, if runs that long are made. At 60 updates it is measured. E12's
four runs each trained 60 updates at micro-batch 2 without a memory error (peak 13.25, 12.44,
13.24 and 12.43 GiB reserved), the second and fourth at 1e-4. E13's six runs did the same, one
after another in one process (peak 7.92 to 7.97 GiB allocated; 14.37 GiB reserved at most over
the six). E15's ten runs of 60 updates, with M4 credit, did the same in one process (peak 7.97
GiB allocated and 14.42 GiB reserved over the session). In both, the trainer never resets the
peak counters, so each run's peaks are the session's largest so far. E14's runs of 60 updates
fit on T4s (14.2 GiB reserved at most) and on an L4 (21.2 GiB), at about 8.0 GiB
allocated. The main run's length is 60
updates, so this settles memory for it. Runs of 150 updates were never made.

### 8.3 Telling arms I and B apart

1. **Iteration 1.** E2 found that I's bonus is partly extra speed pressure. E5, at the
   chance-level start, showed only arm I changing its questions.
2. **Iteration 2.** At the hint start, the bonus correlates 0.76 with fewer moves (E4). On dev
   games, I equals S (E5).
3. **Iteration 3.** The two arms' advantages have a cosine of 0.9992 (E4). No cheap lever and no
   per-move method separates them (E10, E11); PODS separates them only through different
   data. E10's third and fourth runs found that, at the start, a larger bonus weight within
   the bound that keeps wins above losses does separate them. Over three draws, question
   quality and the waste penalty separate in every fold, and the information bonus does not.
   Per move, scoring arm I against arm B's state values gives a distinct share of 0.083 at
   the advantage level; with arm I's own values the bonus cancels (0.002; E10's fifth run). In
   real gradients the first falls to 0.0039 (E11's fourth run): the bonus's part of each
   sample's gradient is much smaller than the advantages suggest. In real training with
   per-game credit, three seeds per arm show no difference between I and B (E13's stage 1):
   +0.07 moves in dev M and −0.005 bits in E, against seed-to-seed spreads of 0.36 moves and
   0.029 bits. In real training with M4 credit (E15, four seeds per arm), the arms did separate:
   after 60 updates arm I played the test games in 0.89 fewer moves than arm B (0.63 to 1.16),
   asking 0.88 fewer questions per game, fewer wasted questions with 2 left and more informative
   early questions. No measure separated arm U, whose bonus adds up to about 1 in every won
   game, from arm I. With per-game credit and otherwise the same setting, E14's ten pairs found
   no difference (arm B minus arm I −0.06 moves, −0.32 to +0.21; early-question EIG +0.002
   bits). In E14's training only about 1.4% of arm I's advantage differed from arm B's, about
   what the start gives at its move cost (1.7%; the 3.1% above was at c = 0.01). With no arm S, and with arms I and U moving further from the start than arm B, E15's
   gain is not yet traced to information as such.

**The structural reason** (arm-separation report): at this start, winning means having resolved
all uncertainty, so the bonus mostly repeats the outcome.

This matters more than the flat curve for H1. Under per-game credit, I and B did not learn
differently (E13, E14). With M4 credit they did (E15). That contrast is a description: the
experiments differ in more than the credit rule, and no run tested the credit rule directly.

## 9. Open questions and hypotheses

| Question | Status | Evidence so far |
|---|---|---|
| Does any setting make the policy improve on held-out games? | Yes for one setting, c = 0.05 at 2e-5, at many seeds (E12, all four settings run; E13's stage 1; E14; E15). E14's search found none that its model judged better (a 39% chance, 80% needed) | On the 500 test games, all ten of E15's runs at c = 0.05 and 2e-5, with M4 credit, improved on the start's 8.98: arm B to 8.07 to 8.35, arm I to 7.16 to 7.51, arm U to 7.22 to 7.54; on the dev games, 2 of its 4 arm B runs fell by the rule's 0.5 (E15). With per-game credit at the same setting, E14's 20 test runs lowered test M after 60 updates by about 0.5 moves (arm B −0.50, −0.69 to −0.31, 10 runs; arm I −0.44, −0.70 to −0.19); greedy dev M fell less clearly (arm B −0.20, −0.46 to +0.06). E14's search, 17 runs of arm B, found none that its model judged better than this one (`docs/findings-2026-12-18-e14-search.md`). c = 0.05 at 2e-5 lowered greedy dev M by 0.74 (−1.19 to −0.30) in 60 updates, mostly by shorter wins; sampled play did not improve (E12's third run). Four arm B runs at that setting: a mean of −0.60 (−0.93 to −0.28 over runs), 3 of 4 learn by the rule; with arm I at λ = 1 too, −0.53 over seeds (−1.10 to +0.05), from −0.76 to +0.035 by run (E13's stage 1). c = 0.05 at 1e-4 lowered it by 0.49 (−0.94 to −0.05), short of the rule, after +1.09 at update 20; sampled play improved by 1.01 (E12's fourth run). Flat at 2e-5 (E4, E5, E6; E12's control for arm B: −0.18, −0.55 to +0.18, with fewer early guesses); 1e-4 moved questions before the hint (E5 it. 1); at the hint start, 1e-4 with c = 0.01 did not improve dev M either (+0.06, −0.40 to +0.51) and swung on the way (E12's second run) |
| Does per-move credit raise ρ₈? | M1 and M2: no. M4: not shown; no longer needed, since the team adopted M4 by decision and E15 trained with it (2026-12-17) | M1, M2: every gain's interval contains 0, with upper ends of at most about 0.05, at T = 1.0 and 1.3 (E11's second run). M4: ρ₈ 0.063 to 0.127 for arm B, a paired gain of +0.064 (SE 0.052) at 48 games, so its interval contains 0 (E11's fourth run) |
| Does M4 help in real training? | Trained with (E15); not tested against per-game credit, by design (main-run decision) | E13 stopped before its M4 runs: with runs of one setting this far apart, a test needs about 7 seeds per cell for learning and 13 for separation. The team decided on 2026-12-17 to train every arm of the main run, E15, with M4 (`docs/decision-2026-12-17-step-level-credit.md`). In E15 every gate passed in all ten runs. Against E13's per-game runs, as a description only (other seeds and sessions), greedy dev M at update 60, per-game minus M4, is −0.05 for arm B (−0.72 to +0.62) and +0.49 for arm I (−0.16 to +1.13): lower with M4 for arm I, about the same for arm B. E14, with per-game credit and otherwise E15's setting, found no gain of arm I over arm B on the same test games (D −0.06, −0.32 to +0.21), against E15's 0.89 with M4: other seeds, GPUs and design, so also a description only |
| Why does arm I's per-move bonus shrink in real gradients? | Not measured; not needed for the verdicts | Under `sv_task`, the bonus's part of each sample's gradient is 0.068 of arm B's, against 0.32 in the advantages; not because early questions are sampled almost surely (E11's fourth run). Needs per-move gradients. Small as it is per update, it separated arms I and B over 60 updates of real training (E15), which measured directly the separation this diagnostic was meant to predict. Why the share adds up over a run is not measured (a possible reading in "Where iteration 3 stands") |
| Does T = 1.3 raise ρ₈ over T = 1.0? | Unclear, and not pursued: the main run kept T = 1.0, and E14's search, which covered 1.0 to 1.3, chose 1.0 | Yes in E11's first run (0.10 against 0.005); no in its second, on the same games (0.07 against 0.125). Only the doubling of groups with a win and a loss replicates |
| Can the design separate arms I and B at the hint start? | Yes in training, with M4 credit at λ = 1 (E15); not under per-game credit (E13, E14) | With M4 credit, after 60 updates arm I asks 0.88 fewer questions per game than arm B and plays the test games in 0.89 fewer moves (E15). Under per-game credit, three seeds per arm show no difference (E13's stage 1), and ten pairs find none on the test games (D −0.06, −0.32 to +0.21; E14). Before training, not at today's weights: cosine 0.9992. At the start, larger bonus weights within the win-over-loss bound do (0.028 to 0.58, E10's third run); over three draws, question quality and the waste penalty in every fold (fourth run); untested for exploits |
| Would the average-information bonus be safe and separating? | Set aside on 2026-12-17, superseded by M4: separating at the start; safety untested | A distinct share of 0.20 at w = 1 in real gradients (E10's third run), 0.165 over three draws in every fold (fourth run); needs E2's exploit checks. The team kept the abstract's bonus at λ = 1 and credited it per move instead (main-run decision); a different bonus form would test a different hypothesis from the abstract's H1 |
| Does a larger move cost make training waste fewer questions? | No, at either learning rate, in sampled play over 60 updates (E12's third and fourth runs) | On every draw it lowers ρ₈ (−0.032 ± 0.011 at c = 0.05, three draws) and raises the waste tilt (0.14 to 0.29); whether its updates still add up was inconclusive (E10's fourth run). At today's c = 0.01, 60 updates did not lower waste (+0.14 per game, −0.12 to +0.38; E12's control), and at 1e-4 raised it (+0.55, +0.08 to +1.05, sampled play; E12's second run). At c = 0.05 and 2e-5 it did not fall either (+0.59, +0.14 to +1.04, sampled play), though greedy play asked 0.40 fewer questions that rule nothing out anywhere in the game (−0.85 to +0.02; E12's third run). At c = 0.05 and 1e-4 it did not change (−0.02, −0.51 to +0.43, sampled play; E12's fourth run). In greedy play on the 500 test games after 60 updates at c = 0.05 and 2e-5 with M4 credit, arm B asked 1.59 wasted questions with 2 left per game, against the start's 1.77; arm I asked 1.30 (E15) |
| Does a gain at temperature 1.3 carry over to evaluation at temperature 1? | Untested, and no longer needed: no adopted setting uses a higher temperature | E11's caveat |
| How much do training seeds disagree? | Measured three times, at c = 0.05 and 2e-5 after 60 updates (E13's stage 1, E14, E15) | E15, with M4 credit, pooled over arms B, I and U (7 degrees of freedom): 0.16 moves in test M over 500 games, 0.30 in greedy dev M and 0.17 in the dev curve area. The spread has its own uncertainty: 0.16 in test M has a 95% interval of 0.11 to 0.33. Runs of one arm differ game by game, on the same games, by about 0.10 moves in M on the test games and 0.14 on the dev games (part of the seed spread). E13, with per-game credit: an sd of 0.36 moves in greedy dev M (95% interval 0.22 to 1.04) and 0.029 bits in E (0.017 to 0.082), pooled over arms B and I, three seeds each; mostly in how much won games shorten. The same seed does not repeat a run: E13's repeat of E12's third run parted from it at the second update (E13's stage 1). E14, with per-game credit, 10 runs per arm: an sd of 0.27 moves in test M for arm B and 0.35 for arm I; the difference within a pair varied by 0.37 (E14's test of H1). E14's search model put the spread of greedy dev M at 0.46 (its own fit, over 17 runs of arm B at several settings). E8 was never run |
| Does the 2-row trainer stay within memory over a full run? | Yes at the main run's length, 60 updates (E12, E13, E14, E15); runs of 150 updates were never made | E1's measurement is per update; 60 updates fit, at 13.25 GiB reserved at most (E12's four runs), and six runs of 60 updates in one process at 7.97 GiB allocated and 14.37 GiB reserved at most (E13's stage 1); ten runs with M4 credit in one process at 7.97 GiB allocated and 14.42 GiB reserved at most (E15); E14's runs on T4s and an L4 at 8.0 GiB allocated, and 14.2 and 21.2 GiB reserved at most. The trainer never resets the peak counters, so each run's peaks are its session's largest so far |
| H1: does the bonus (arm I) lower M on the test games by at least 10% against arm B, losing at most 2 points of wins? | Supported at E15's setting (c = 0.05, 2e-5, λ = 1 rather than the abstract's 0.2, 60 updates rather than the planned 150), with the bonus credited per move by M4, just at the bar. With per-game credit and otherwise the same setting: no gain as large as the bar (E14) | Test M after update 60: 8.25 for arm B and 7.36 for arm I, a gain of 0.89 moves (0.63 to 1.16) against a bar of 0.82; arm I won 0.8 points more. The gain is 10.8% of arm B's M (7.6% to 14.1%): firm above 0, not firm at 10%. The intervals cover new training seeds on these test games; allowing for a new draw of test games as well gives 0.59 to 1.19. On the dev games the gain at update 60 is 0.47 (−0.03 to +0.97), 5.7% of arm B's dev M. No arm S, and arms I and U moved further from the start than arm B, so the gain is not yet traced to information as such (E15). E14, with per-game credit: D −0.06 (−0.32 to +0.21) against a bar of 0.85, 10 pairs, on the same test games, so a saving above 2.5% of M is ruled out there; the two are never pooled. M4 was chosen at learning rate 0 for its promise to separate the arms, so E15's support holds for that choice of credit |
| H2: does the bonus lower the area under the learning curve, and does the discounted bonus (I) beat the undiscounted one (U)? | No gain as large as the 5% bar, in either half (E15); the first half narrowly | Curve area of greedy dev M: arm B minus arm I +0.13 (−0.15 to +0.41) against a bar of 0.43; arm U minus arm I −0.14 (−0.48 to +0.21) against 0.41. The first half reads *inconclusive* under the other interval methods applied to H1 (Welch, Bonferroni, arms B and I alone) and with any one of 9 of the 10 runs left out; the verdict of record stays the card's. Arm I's lead builds after update 40; no measure separates arm U from arm I, with 2 runs of arm U (E15) |

## 10. Re-running a past run

[`docs/REPRODUCING.md`](../../docs/REPRODUCING.md) gives the commit, the Colab link, the hardware and
the inputs of every kept run, and the checks that need no GPU.

**To re-run a run:**
1. Open its notebook from GitHub at the run's commit, and set `GIT_REF` in the first cell to the
   same full commit.
2. Apply the edits its record names, for example `TIME_BUDGET_MIN` or a larger game count.
   `config.json` holds every value the run used.
3. Registered files (warm start, probe states, sample games) are checked by sha256 against
   `shared.json`. At an older commit, `shared.json` names the files of that time.
4. Restart the Colab session before every run, so that the code of the right commit is
   loaded.

**Known limits:**
- **Renamed commits.** On 2026-12-07 the commit messages were rewritten. The code is identical,
  but three run commits now exist only in the original local repository:
  - `93f24be` (E1, it. 1) is now `733c52d`;
  - `977af7b` (E3, it. 1) is now `71bd8d6`;
  - `a26d06a` (two unkept E1 runs) is now `7d1e6da`.

  The full map is in [`sha-rewrite-2026-12-07.txt`](sha-rewrite-2026-12-07.txt).
- **Notebooks changed after the run.** In two runs the executed notebook is not exactly the code
  that ran: E5 `…222936Z` and E4 `…074737Z`. Analysis cells were added after the run and
  committed later (`71699c8` and `6bc671a`). For E4 `…074737Z`, read the settings from
  `config.json`, not from the notebook.
- **`git_dirty: true`** in eight kept runs most likely comes from a data file that every data rebuild
  rewrites (`data/processed/uci_zoo/profile_audit.json`), not from code edits. The runs are E1
  `…031047Z`, E2 `…143225Z`, E4 `…162909Z`, E5 `…110333Z`, E10 `…052915Z` and `…091658Z`, and E12
  `…090854Z` and `…215608Z`. The file stored the hash of the raw table with Windows line endings. It
  was regenerated and committed on 2026-12-18: only that hash changed, and the games did not.
- **Timing** varies 8–16% between Colab sessions, so times and costs will differ more on a re-run
  than memory or accuracy.
- **Large raw files are only in the Drive zips.** Several records' later checks read them, for
  example E10's post-run check reads E4's per-move log.
- **E14's two reviews** (`E14_search_review`, `E14_pairs_review`) run on a CPU, locally, from a
  copy of the search's Drive folder (`egrpo-shared/E14/c43aa2b-f21c0a69-pilot/`) in
  `temp/E14-search/` and `temp/E14-pairs/`, which git ignores. They check every zip's sha256
  before use, and the pairs review checks its verdict against the official analysis.

## 11. Glossary

- **Advantage:** how much better one game's return is than its group's average. GRPO raises the
  probability of the moves in games with a positive advantage.
- **Arm:** one reward design (B, I, U, S or T).
- **B_noise:** the number of groups per update at which signal and noise would be equal. About
  54 at the hint start.
- **Candidate hint:** the line "Still possible: G2 G5 …" after every move (iteration 2 on).
- **Distinct share:** how much of arm I's update arm B's update cannot reproduce, as 1 minus
  their squared cosine. The bar for "separated" is 0.01.
- **dr_grpo:** a GRPO loss variant (Dr. GRPO) that does not divide by each game's length.
- **Expected outcome:** scoring the final guess by its chance of being right (1 divided by the
  candidates left) instead of by its actual result. Screened in E10 and E11.
- **Filtering:** training only on groups that hold a win and a loss.
- **Gate:** a pass/fail condition written before a run. A failed gate means: do not copy the
  decision until the cause is understood.
- **GRPO:** Group Relative Policy Optimization. For each training game the model plays a group
  of G games, and each game is compared with its own group.
- **Group, informative group, mixed group:** the G games played on the same training game. A
  group is informative if their returns are not all equal, and mixed if it holds a win and a
  loss.
- **Headroom:** how much M could still fall, as a share of the warm start's M.
- **KL:** a measure of how far the policy has moved from the warm start. β weighs the penalty
  that keeps it close.
- **λ, δ, c:** the bonus weight, its discount per move, and the move cost. The pilots used 0.2, 0.95
  and 0.01; E13, E14 and E15 used 1, 0.95 and 0.05 (section 4).
- **M:** failure-penalized moves: the moves of a win, or 21 for a loss. Lower is better.
- **M4, state-value credit:** each move is credited with its own reward plus the change it makes in
  the value of the state, where the value of "k candidates left" is the policy's own average
  later reward from there. E15 trained every arm with it; in arm I the bonus is paid on the move
  that earned it.
- **Micro-batch:** the number of games processed together in one forward and backward pass.
  Smaller uses less memory.
- **Per-move credit:** giving each move its own advantage, from its *reward-to-go* (the rewards
  from that move to the end of the game), instead of one advantage for the whole game
  (*per-game credit*, the rule of every training run except E15's). M1 compares a move with the group's games at the same move
  number. M2 (anchor states) compares it with moves made from the same set of remaining
  candidates. Method 3 would subtract the greedy controller's value of the state. M1 and M2
  were screened in iteration 3 and not adopted; method 3 is untested.
  M4 has its own entry.
- **Pilot:** an exploratory run that sets the design. Never an effect estimate.
- **PODS:** play 8 games per training game and keep the 4 most different.
- **Probe EIG:** the expected information of the policy's next action, computed exactly from
  its probabilities at 128 fixed game positions. Conditional probe EIG counts questions only;
  question mass is the probability of asking rather than guessing.
- **ρ₈ (rho-8):** how far two independent updates of 8 groups agree, from 0 (pure noise) to 1
  (pure signal).
- **Warm start, SFT:** the model after supervised fine-tuning on scripted games, which every arm
  starts from.

## Appendix A: settings changed by each run

These tables are the iteration log as it stood before the review, updated where the review found
a status to correct. "Config commit" is the commit that applied the run's settings to
`shared.json`.

### Iteration 1 (2026-12-06 to 12-08)

| Notebook | Run | Status | Settings set or confirmed (config commit) |
|---|---|---|---|
| E1 | `E1-20261207T014446Z-a26d06a-pilot` | not kept | Ran without clearing the memory cache between stages; cited by the record of `…031047Z` |
| E1 | `E1-20261207T021433Z-a26d06a-pilot` | not kept | A repeat with 5 repeats; agreed with `…031047Z` within 0.3% per update |
| E1 | [`E1-20261207T031047Z-93f24be-pilot`](iteration-1-pre-hint/E1-20261207T031047Z-93f24be-pilot/) | of record | `model.revision`, `model.fallback_revision`; `model.gradient_checkpointing` true; `grpo.micro_batch` 4; `grpo.groups_per_update` 8; `cost.seconds_per_update` 88; `grpo.updates_per_run` 150 (`71bd8d6`) |
| E2 | `E2-20261207T140109Z-6fe3baf-pilot` | not kept | Gates passed with 400 games; replaced by the next run with all 2,000 |
| E2 | [`E2-20261207T143225Z-a3aefb5-pilot`](iteration-1-pre-hint/E2-20261207T143225Z-a3aefb5-pilot/) | of record | `reward.move_cost` from null to 0.01; λ = 0.2 and δ = 0.95 confirmed (`1885ccc`) |
| E3 | [`E3-20261207T043814Z-977af7b-pilot`](iteration-1-pre-hint/E3-20261207T043814Z-977af7b-pilot/) | superseded by iteration 2's E3 | `sft.start` from null to "greedy"; the warm-start files (`6fe3baf`) |
| E4 | `E4-20261207T150735Z-1885ccc-pilot` | not kept | Failed the sampling–training log-prob gate; the notebook's rules were rewritten (`1471ce9`) |
| E4 | [`E4-20261207T162909Z-1471ce9-pilot`](iteration-1-pre-hint/E4-20261207T162909Z-1471ce9-pilot/) | superseded by iteration 2's E4 | `grpo.scale_rewards` from "group" to "none"; `grpo.loss_type` from "grpo" to "dr_grpo"; G = 4, β = 0.04 and learning rate 2e-5 confirmed; `e4_siblings` (`67b54cc`) |
| E5 | [`E5-20261207T201810Z-9811dad-pilot`](iteration-1-pre-hint/E5-20261207T201810Z-9811dad-pilot/) | of record (first filed as `…223753Z`) | `eval.dev_games` from 64 to 200; reward settings and greedy decoding kept (`1dc9167`) |
| E7 | [`E7-20261207T225105Z-1dc9167-pilot`](iteration-1-pre-hint/E7-20261207T225105Z-1dc9167-pilot/) | of record | Keep the cached rollout driver (code, not a `shared.json` key) |
| E6 | [`E6-20261207T232307Z-1dc9167-pilot`](iteration-1-pre-hint/E6-20261207T232307Z-1dc9167-pilot/) | superseded by iteration 2's E6 | `grpo.updates_per_run` stays 150: the forecast gate failed because there was no learning curve (no config change) |
| E5 | [`E5-20261208T222936Z-1dc9167-pilot`](iteration-1-pre-hint/E5-20261208T222936Z-1dc9167-pilot/) | superseded before it was applied | Proposed `grpo.learning_rate` from 2e-5 to 1e-4 provisionally, and an E6 re-run at 1e-4 (not applied) |
| E8 (the DPO notebook, since retired) | `E8-20261207T134304Z-6fe3baf-pilot` | not kept | Its record is in git history (`git show 79583a4^:results/explore/E8/decision.md`). Notebook retired on 2026-12-13 |

**Notes for reading the iteration-1 runs.**
- **Numbering.** In these notebooks "E9" means the seed-variance notebook (now E8), and "E8"
  means the retired DPO notebook.
- **Renamed commits:** see section 10.
- **Local edits** made before a run (for example a longer `arm_minutes`) are recorded in that
  run's decision record and in its `config.json`.

### Iteration 2 (2026-12-08 to 12-13)

| Notebook | Run | Status | Settings set or confirmed (config commit) |
|---|---|---|---|
| E1 | `E1-20261209T051041Z-3440aa4-pilot` | not kept | Measured at the new token limits, but its controller games did not carry the hint (they do from `e9423d5` on); no decision written |
| E3 | [`E3-20261209T060547Z-3440aa4-pilot`](iteration-2-candidate-hint/E3-20261209T060547Z-3440aa4-pilot/) | of record | `sft.start` "greedy" confirmed (headroom 0.42); new `sft_adapter`, `probe_states`, `heldout_demos` (`163ad0f`) |
| E4 | [`E4-20261209T074737Z-163ad0f-pilot`](iteration-2-candidate-hint/E4-20261209T074737Z-163ad0f-pilot/) | of record | G = 4, `scale_rewards` "none", `loss_type` "dr_grpo", β = 0.04 and learning rate 2e-5 confirmed; new `e4_siblings` (`8238910`) |
| E5 | [`E5-20261209T110333Z-6bc671a-pilot`](iteration-2-candidate-hint/E5-20261209T110333Z-6bc671a-pilot/) | of record | All gates passed. `reward.move_cost` 0.01, λ 0.2, δ 0.95, `eval.dev_games` 200 and greedy decoding frozen (no value changed) |
| E6 | [`E6-20261213T170153Z-6bc671a-pilot`](iteration-2-candidate-hint/E6-20261213T170153Z-6bc671a-pilot/) | crashed | Out of GPU memory at update 140 of 142. The forecast gate fails on exponent stability alone, so `grpo.updates_per_run` stays 150 and stays pending on E6 (E6 plays with the hint from `112f7b5`) |
| E1 | [`E1-20261213T220954Z-c951065-pilot`](iteration-2-candidate-hint/E1-20261213T220954Z-c951065-pilot/) | of record | Gates failed: the worst-case update does not fit at micro-batch 4. Model, revisions, checkpointing, `groups_per_update` and `seconds_per_update` (88) confirmed; `grpo.micro_batch` and `cost.seconds_per_update` back in `pending` |

### Iteration 3 (2026-12-13 to 12-18)

| Notebook | Run | Status | Settings set or confirmed (config commit) |
|---|---|---|---|
| E1 | [`E1-20261213T235542Z-2f433a1-pilot`](iteration-3-memory-and-curve/E1-20261213T235542Z-2f433a1-pilot/) | of record | `grpo.micro_batch` from 4 to 2; `cost.seconds_per_update` 88 confirmed; model, revisions, checkpointing and `groups_per_update` confirmed (`1b2cd97`) |
| E4 | `E4-20261214T020006Z-f9b0c70-pilot` | not kept | Stopped at the gradient check's weight check, a false alarm. It measured the check's cost: 688 s for 64 groups |
| E4 | [`E4-20261214T025334Z-82bfe64-pilot`](iteration-3-memory-and-curve/E4-20261214T025334Z-82bfe64-pilot/) | of record | No value changes: `grpo.beta` and `grpo.learning_rate` confirmed (late KL 0.0030); `group_size`, `scale_rewards`, `loss_type` and `e4_siblings` stay with iteration 2's run, because this run's samples are identical to it (`c7d9709`) |
| E10 | [`E10-20261215T051411Z-8ec6b5c-pilot`](iteration-3-memory-and-curve/E10-20261215T051411Z-8ec6b5c-pilot/) | diagnostic | No setting. Filtering reaches ρ₈ 0.50 at about 2× the time per update (modelled), so it goes to E11 (`8ec6b5c`) |
| E11 | [`E11-20261215T051847Z-8ec6b5c-pilot`](iteration-3-memory-and-curve/E11-20261215T051847Z-8ec6b5c-pilot/) | diagnostic | No setting. No lever passes the screen; the best is T = 1.3 with filtering, ρ₈ 0.23 at about 1.4× (modelled) (`8ec6b5c`) |
| E10 | [`E10-20261215T201144Z-906ab6b-pilot`](iteration-3-memory-and-curve/E10-20261215T201144Z-906ab6b-pilot/) | diagnostic | No setting. Neither M1 nor M2 separates arms I and B. Sets E11's second-run predictions (`906ab6b`; predictions committed in `ac4acad`) |
| E11 | [`E11-20261215T203138Z-ac4acad-pilot`](iteration-3-memory-and-curve/E11-20261215T203138Z-ac4acad-pilot/) | diagnostic | No setting. Neither M1 nor M2 passes the bar at T = 1.0 or 1.3, so per-move credit is not adopted. On the same games, T = 1.0's ρ₈ differs from the first run's (`ac4acad`) |
| E10 | [`E10-20261216T024151Z-12802a7-pilot`](iteration-3-memory-and-curve/E10-20261216T024151Z-12802a7-pilot/) | diagnostic | No setting. A larger c trades ρ₈ for aim at wasted questions; the cross-fitted check could not decide on two draws, so a third E11 draw follows. Every bonus form separates at its largest safe weight (`12802a7`) |
| E11 | [`E11-20261216T031700Z-a4b8da0-pilot`](iteration-3-memory-and-curve/E11-20261216T031700Z-a4b8da0-pilot/) | diagnostic | No setting. One more draw for E10 (T = 1.0, 96 games); arm B's ρ₈ 0.153, and 0.084 on the 48 shared games (`a4b8da0`) |
| E10 | [`E10-20261216T052915Z-8e08f69-pilot`](iteration-3-memory-and-curve/E10-20261216T052915Z-8e08f69-pilot/) | diagnostic | No setting. The trade-off holds on every draw; the trainability check was inconclusive (draw 3's extra games set the verdict), so the GPU probe compares c = 0.01 with 0.05. Question quality and the waste penalty separate in every fold (`8e08f69`) |
| E12 | [`E12-20261216T065529Z-16b1896-pilot`](iteration-3-memory-and-curve/E12-20261216T065529Z-16b1896-pilot/) | diagnostic | No setting. The control (c = 0.01, 2e-5) does not learn by the rule; its policy moved toward fewer early guesses, not fewer wasted questions (`16b1896`) |
| E10 | [`E10-20261216T083601Z-add056b-pilot`](iteration-3-memory-and-curve/E10-20261216T083601Z-add056b-pilot/) | diagnostic | No setting. At the advantage level, M4 singles out the deciding question with 2 left; only `sv_task` separates (0.083); a move budget does not. A gate failed on rare states, so E10 re-runs with them pooled (`add056b`; predictions committed in `9089d05`) |
| E12 | [`E12-20261216T090854Z-16b1896-pilot`](iteration-3-memory-and-curve/E12-20261216T090854Z-16b1896-pilot/) | diagnostic | No setting. c = 0.01 at 1e-4 does not learn by the rule; fewer early guesses, but longer wins and more wasted questions, with losses at the move limit on the way; the KL prediction failed (`16b1896`) |
| E10 | [`E10-20261216T091658Z-40e48bb-pilot`](iteration-3-memory-and-curve/E10-20261216T091658Z-40e48bb-pilot/) | diagnostic | No setting. The fifth run with rare states pooled (13 to 15): every gate passes and its readings stand (`sv_task` 0.083, `sv_own` 0.002); its `state_value_sums.csv` feeds E11's fourth run (`40e48bb`) |
| E11 | [`E11-20261216T180348Z-f818244-pilot`](iteration-3-memory-and-curve/E11-20261216T180348Z-f818244-pilot/) | diagnostic | No setting. M4 does not pass the bar: ρ₈ about doubles, but the gain is not shown at 48 games, and the arms do not separate in real gradients (`sv_task` 0.0039), so M4 is set aside (`f818244`) |
| E12 | [`E12-20261216T194257Z-16b1896-pilot`](iteration-3-memory-and-curve/E12-20261216T194257Z-16b1896-pilot/) | diagnostic | No setting. c = 0.05 at 2e-5 learns by the rule (dev M −0.74), mostly from shorter greedy wins; sampled play and wasted questions with 2 left did not improve. With three settings run, the card's table names re-pricing as the lever (`16b1896`) |
| E12 | [`E12-20261216T215608Z-16b1896-pilot`](iteration-3-memory-and-curve/E12-20261216T215608Z-16b1896-pilot/) | diagnostic | No setting. c = 0.05 at 1e-4 does not learn by the rule (dev M −0.49, after +1.09 at update 20); sampled play improved, and wasted questions with 2 left did not fall. With all four settings run, the card's table names re-pricing as the lever (`16b1896`) |
| E13 | [`E13-17ab8db-818f76f0-pilot`](iteration-3-memory-and-curve/E13-17ab8db-818f76f0-pilot/) | diagnostic | No setting. Stage 1's six per-game runs only: the partway check stopped the queue before any M4 run (seed spread 0.36 moves and 0.029 bits; three seeds settle neither test). With E12's third run, c = 0.05 at 2e-5 has four arm B runs, 3 of 4 learning (`17ab8db`; card committed in `48cf7f8`) |
| E14 | [`E14-c43aa2b-f21c0a69-pilot`](iteration-3-memory-and-curve/E14-c43aa2b-f21c0a69-pilot/) | test of H1 | No setting. The search chose the default for E14's own test. The test's verdict on H1 is "no gain as large as 10%" (λ = 1, per-game credit, 60 updates). No main-run setting may be chosen from it (`c43aa2b`) |
| E15 | [`E15-f8c706a-d29714d5-main`](iteration-3-memory-and-curve/E15-f8c706a-d29714d5-main/) | main run | No setting. The verdicts, with M4 credit at c = 0.05, 2e-5, λ = 1 and 60 updates: H1 supported (test M 0.89 moves below arm B's, bar 0.82); H2 no gain as large as the bar in both halves, the first narrowly (`f8c706a`; the notebook opened at `3682f35`). E14's test of H1, with per-game credit, is reported apart (E14's row) |

**Settings kept outside `shared.json`:** the rollout driver, the cached driver
(`CachedTransformersPolicy`), from E7 in iteration 1.

## Appendix B: how to add a run to this document

To add a new notebook, or a new measured section to an existing one, first follow the rules
and the guidance in [Adding an experiment](../../notebooks/experiments/README.md#adding-an-experiment).

The full steps are in "Recording a decision" in
[`notebooks/experiments/README.md`](../../notebooks/experiments/README.md#recording-a-decision). For this
document:

1. **Add a row to the timeline** (section 3): date and time in UTC, iteration, run name (linked
   to its folder), its question in a few words, what it showed in one line, and its status.
2. **Add a block to its iteration's section,** in this form:

   ```
   ### E#: <the question in a few words>

   - **Why:** <what prompted this run now: the first pass, a re-run after a named change, or
     a diagnostic; name the run or document that led to it>.
   - **Expected:** <the main predictions, in words>.
   - **Saw:** <the main observations, with numbers and intervals>.
   - **Concluded:** <what it means, and how sure we are, in words>.
   - **Set:** <each setting changed or confirmed, with its old and new value>, or "no setting".
   - **Changed after the data:** <any rule, gate or prediction changed after seeing data>, or
     leave this line out.
   - **Files:** [record](<folder>/decision.md); Drive zip `egrpo-shared/E#/<name>.zip`,
     sha256 `<first 8 characters>…`.
   ```

3. **Update section 4** if the run set or confirmed a setting, and update the appendix tables.
4. **When an iteration closes,** add "What iteration N found, and why the direction changed".
5. **Write in plain language, keeping the technical terms.** Say what was measured, then what
   it showed, then what it means. State confidence in words next to every interval.
