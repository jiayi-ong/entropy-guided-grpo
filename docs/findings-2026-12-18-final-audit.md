# Final audit of the project's records (2026-12-18)

All planned runs were finished on 2026-12-18. Before the last merge into `main`, the whole project
was checked once more: are the results, the records and the documents complete, consistent and
correct? This report says what was checked and how, lists every conflict that was found, and says
what was done about each.

**The rule of the audit.** Results stay as they were recorded. No observation, verdict or
interpretation was rewritten. A correction is a dated note, or one of the few edits listed below.
Only status text was updated in place: what is open, what comes next, and where a file is.

## Summary

- **The verdicts on H1 and H2 reproduce exactly** from the committed results, for both E14 and E15.
  A test now repeats this check: `tests/test_recorded_verdicts.py`.
- **The numbers in the records match the saved data.** About 10,900 numbers in 33 decision records
  were compared with the runs' own files. 40 had no direct match, and all 40 were explained by hand.
- **One number was wrong in print:** an interval bound of −0.4645 was rounded to −0.47. It is −0.46. No
  conclusion depends on it.
- **The documents agree on H1 and H2.** Every statement names its setting, and no document pools
  E14 with E15.
- **All kept runs can be traced to a commit on `main`.** They all used the same lockfile.
- **One thing still limits a reader outside Columbia University:** the files that most GPU notebooks
  need are on Google Drive, and they open only for Columbia accounts.

## What was checked, and how

| Check | How | Result |
|---|---|---|
| H1 in E14 | The verdict rule applied again to the per-game rows of 20 runs (500 test games each) | Same: −0.056 moves (−0.323 to 0.212), "no gain as large as 10%" |
| H1 in E15 | The same, for 10 runs | Same: 0.893 moves (0.626 to 1.160), "supported" |
| H2 in E15 | The curve areas computed again from every run's saved points, with the spread pooled over all three arms | Same, both halves: 0.129 (−0.152 to 0.409) and −0.137 (−0.481 to 0.207) |
| E14's two review notebooks | Run again on local copies of the Drive files, after the folders were renamed | Same text, same verdicts, and identical figures |
| E14 by GPU type, and with one pair left out at a time | Computed again from `pairs.csv` | Same as the findings report |
| Numbers in each `decision.md` | A script looked up every number in the run's own files, allowing for rounding and units | About 10,900 checked, 40 unmatched, all explained: sums, rounding, or quotes from another run |
| The central history against the records | The same script, for each run's section and rows | 679 checked, 19 unmatched, all explained: E12's joint analysis, and three runs that were not kept |
| Intervals in the history and in `docs/` | Each compared with the records | One mismatch: conflict 1 below |
| The other `results/` folders | Numbers in each README compared with its data; totals of the baseline runs added up again from the raw rows | All match |
| Statements about H1 and H2 | Read in every document | Consistent |
| The runs' files | Commit, lockfile, configuration and changed files compared over the 32 kept runs | One lockfile for all; 8 runs with a changed file (conflict 2) |
| The data | Rebuilt from the raw table | The same games; one stored hash differed (conflict 3) |
| Links | Every link in every Markdown file, with its section | One was broken (conflict 10) |
| The notebooks at their own commits | Smoke-run on a CPU, each from a fresh copy of the repository | 28 of 29 pairs of commit and notebook pass. E7 at `1dc9167` needs a file from Drive even in smoke mode |

**What these checks cannot show.**
- The number check is permissive. It shows that a number in the text also occurs in the run's data.
  It cannot show that the sentence around it describes the right quantity.
- The smoke runs show that the code still runs. They do not repeat any result.
- No training run was repeated. The large raw files on Drive were not read again, except E14's local
  copies.

## Conflicts, and what was done

| # | Conflict | Evidence | Resolution | Status |
|---|---|---|---|---|
| 1 | Arm B's dev interval in E14 is printed as −0.47 to +0.06, and in one place as −0.46 | Unrounded: −0.4645 to 0.0605 | Two lines of the history corrected; dated notes in the pricing decision and in E13's record | done |
| 2 | The history said that five runs had a changed file in their working tree | `git_dirty` is true in 8 of the 32 kept runs | The history's section 10 names all eight | done |
| 3 | Every data rebuild changed `profile_audit.json`, which is the likely cause of conflict 2 | It stored the hash of the raw table with Windows line endings | The regenerated file is committed. Only that hash changed | done |
| 4 | `DATA_DECISIONS.md` says that legs cannot be asked and that 17 of 200 dev games stay tied | With the current 21 questions, 0 of 200 stay tied | Dated note | done |
| 5 | `CONTRACTS.md` allowed only per-game credit | E15 trained with per-move credit (M4) | The contract names both rules | done |
| 6 | The history listed a larger λ among the candidates set aside | The main run uses λ = 1 | Dated clarification | done |
| 7 | The guide says in one place that the Drive folder is open by link, and in another that it is not | All 8 input files asked for a sign-in on 2026-12-18 | The team then opened the folder to Columbia accounts, and the texts now say so. The audit has no such account, so it did not test the new access | done |
| 8 | E14's record keeps its configuration and notebook in `analysis/`, unlike the layout that the history describes | The folder itself | The history names the exception | done |
| 9 | `.gitignore` called the game manifests versioned | They are rebuilt and checked by hash, never committed | Comment corrected, folder ignored | done |
| 10 | Pointers to files that moved or never were in the repository: a design document, `README_STARTER.md`, `02c_controller_baselines.ipynb`, the branch `feat/web-game` | The link check and a search | Pointers corrected | done |
| 11 | The pricing decision was still marked open | The main-run decision of 2026-12-17 set c = 0.05 | Its fields are filled in, with sources | done |
| 12 | `shared.json` holds c = 0.01, λ = 0.2 and 150 updates, not the main runs' values | `config.json` of E13, E14 and E15 | The file stays as it is, because the runs' fingerprints cover all of it. The history's section 4 lists the values used instead | done |
| 13 | The history did not mention the notebook for training on filtered groups | Branch `personB/e12-filtered-training`, commit `3ccd73d` | Added to the timeline as "built, not run" | done |
| 14 | A run resumed through `train_worker` with β above 0 started again from its first weights | A new test failed without the fix | Fixed. No recorded run resumed this way: E14 had its own correct code, and E13's and E15's queues restart whole runs | done |
| 15 | Nine `CHECKLIST.md` files in `src/` read as work not started | Their boxes were never ticked | One line at the top says that they are planning notes | done |
| 16 | Three past notebooks clone a branch that no longer exists, `feat/off-policy-learning` (E10 at `add056b` and `40e48bb`, E11 at `f818244`) | The list of branches on GitHub | `docs/REPRODUCING.md` says to set `GIT_REF` to the commit, which works | done |

**Looked like conflicts, and are not.**
- *78% or 79% of groups all lost, without the hint.* 78% comes from E4's first pilot (512 games), and 79%
  from its run of record (1,600 games).
- *0.082 or 0.083 for M4's signal.* They come from different samples.
- *43.4 or 43.2 GPU-hours for E14.* The larger total also counts the start model's own test games (0.15
  hours).
- *A hash with an extra "sha256" in front,* in the settings of E5's run at `9811dad`. E5 does not read
  that file.

## For the reader of the results

None of these points is new or changes a verdict. They are easy to miss when only one document is
read.
- **"Supported" in E15 means that its rule was met:** the interval lies above 0 and the mean reaches the
  bar. The interval's low end, 0.63 moves, lies below the bar of 0.82.
- **H1 was tested twice, on the same 500 test games,** with different credit rules and different
  answers. A reader who quotes one test should also name the other.
- **The two tests do not show that the credit rule causes the difference.** No run compared the two rules
  with everything else held equal.
- **E2 and E5 were not re-run at the main runs' values.** Their main exploit checks were repeated in E12,
  E13 and E15 instead.

## What else changed in this round

- The folders `notebooks/explore`, `results/explore` and `configs/explore` are now called `experiments`. Of
  the 522 files in the run folders, 521 are byte-identical to before. The other one, E13's record, got
  the dated note of conflict 1.
- `06_train.ipynb` and `07_evaluation.ipynb` were removed. No experiment used them.
- The live notebooks clone `main`. The versions that ran are in the records and at their commits.
- `docs/REPRODUCING.md`, the verdict test and the experiment tree in the root README are new.
- No data file was removed. Each tracked one is used by an analysis, a test or the web game, or says how
  data were made.

## Open, for the team

- **No license.** The repository is public but has no license file, so a reader has no stated right to
  reuse the code.
- **The shared files are in one person's Drive account,** and open only to Columbia accounts. If that
  account closes, most GPU runs cannot be repeated. A copy in a public archive would remove both limits.
