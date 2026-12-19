# Findings: a review of the exploratory-run records (2026-12-15)

## Why this report exists

The exploratory notebooks (E1 to E8, E10 and E11) have now run in three iterations. Their
records are spread over several places: the iteration log (`results/experiments/README.md`), one
folder per kept run, the notebooks' question cards, and the decision and findings documents in
`docs/`. A researcher who audits the project needs to understand from these records:
- why each run was made;
- what it showed;
- why its settings were carried forward;
- why the direction changed between iterations.

This report reviews how well the records do that. It scores every run folder and the iteration
log on four factors:
- **completeness:** is the information there?
- **accuracy:** is it correct, and do the files agree with each other?
- **clarity:** is it easy to follow, and open about decisions?
- **reproducibility:** could someone re-run the experiment and expect similar results?

The report then describes how the gaps were closed without re-running any experiment, and lists
what cannot be recovered. The central history the review produced is the new
[`results/experiments/README.md`](../results/experiments/README.md).

## What was reviewed

- **The iteration log,** as it stood at commit `ac4acad` (2026-12-15).
- **The 18 run folders** under `results/experiments/iteration-*/`. For each one, the review read:
  - its `decision.md` (the decision record), `summary.json`, `config.json` and
    `environment.json`;
  - its figures and small raw files;
  - its executed notebook (`notebook.ipynb`).
- **The local exports of the runs, in `temp/`.** This folder is on the researcher's machine and
  is not tracked by git. It holds:
  - 21 run folders unpacked from the Drive zips, including 7 of the 8 runs the log calls "not
    kept";
  - the three zips of E10 and E11;
  - the executed notebooks of each iteration;
  - a map of the commits rewritten on 2026-12-07.
- **The documents that opened or redirected an iteration:**
  - [`docs/decision-2026-12-08-candidate-hint.md`](decision-2026-12-08-candidate-hint.md);
  - [`docs/findings-2026-12-13-e6-oom.md`](findings-2026-12-13-e6-oom.md);
  - [`docs/findings-2026-12-13-flat-curve.md`](findings-2026-12-13-flat-curve.md);
  - [`docs/findings-2026-12-13-arm-separation.md`](findings-2026-12-13-arm-separation.md);
  - [`docs/findings-2026-12-14-literature-review-no-learning.md`](findings-2026-12-14-literature-review-no-learning.md).
- **Git history:** the notebooks and `configs/experiments/shared.json` at each run's commit, and the
  config commits the log cites.

## How it was reviewed

**Four topics.** Each folder was read for four topics:
- **T1:** why the run was made;
- **T2:** its results and their interpretation (good signals, problems, implications,
  hypotheses);
- **T3:** why each setting was carried forward into later runs;
- **T4:** why the next step or the direction was chosen.

**Ratings.** Each topic gets one of four ratings:
- *Good:* complete and clear;
- *Adequate:* present, with a small gap or an unclear point;
- *Gap:* partly missing, or hard to find;
- *Missing:* not there.

A topic's rating combines completeness and clarity, because the two are hard to separate when
reading a record. Accuracy and reproducibility are rated once per folder.

**Checks done by script.** One read-only Python script ran these checks over every folder:
1. **Files.** The folder holds the files that "Recording a decision" in
   `notebooks/experiments/README.md` asks for. Every file the record cites is either in the folder or
   named as being only in the Drive zip.
2. **Commit.** The run's commit is reachable from the `rl-experiments` branch on GitHub, or is
   mapped by the list of rewritten commits. The `git_dirty` flag is noted, together with whether
   the record explains it.
3. **Unrecorded edits.** The executed notebook's code is compared, line by line, with the
   notebook at the run's commit (`git show <commit>:notebooks/explore/<file>`). The
   decision-record cell is left out, since it is filled in by hand on purpose.
4. **Record against summary.** The prediction and gate tables in `decision.md` match
   `summary.json`.
5. **Config against log.** `config.json` matches `shared.json` at the run's commit. This finds
   configuration edits made in the notebook.
6. **Repo against export.** The folder's `decision.md`, `summary.json`, `config.json` and
   `environment.json` match the local export of the same run.
7. **Complete run.** The notebook ran to the end, with no error outputs and no skipped code
   cells, or the record explains why not.

**Checks done by reading.**
- For each folder: the record, the executed notebook's question card and its "Your
  observations" cells, and the log's row for the run.
- For each iteration: the log's section against the document that opened the next iteration.

**Integrity of the pre-registration.** The review also listed every case where a rule, a gate
or a prediction was changed or overridden after data had been seen, and checked that each one
is stated openly.

**Spot checks of numbers.** Where a record's number could be recomputed cheaply from saved raw
data, the review recomputed it. The main case is iteration 1's E5 (finding F2).

**Limits of this review.**
- Numbers were spot-checked, not all recomputed.
- The Drive folder itself was not opened. The local exports stand in for it, and they are
  incomplete: the retired DPO run has no export, and the notebook session named `…223753Z`
  (F2) made none.
- Ratings are the reviewer's judgment.

## Summary

1. **The records are strong on results, interpretation and settings, and weak on motivation.**
   Every record separates what was observed from what it means, lists other explanations, and
   states its confidence. No `decision.md` says why its run was made. That information lived only
   in the notebook's question card and in the log (F1).
2. **One E5 record was filed under another run's name.** Iteration 1's E5 record was filed as
   `E5-20261207T223753Z-9811dad-pilot`, but it reports exactly the data of the run
   `…201810Z`, which the log called "not kept". The record's numbers are correct for that data.
   The folder is now renamed to `…201810Z` (F2).
3. **Every change of rule after seeing data is stated, except one.** That one is in a commit
   message only: E4's first rewrite loosened the log-prob gate from the largest gap at most 0.001
   to the mean gap at most 0.01 (F3).
4. **Some readings were later revised without a pointer back.** E4's iteration-2 record says
   "the policy learned this time". The flat-curve report later reads the same numbers as a
   setback and a recovery. The record did not point to that report (F4).
5. **The executed notebook is not always the code that ran.** In two runs, analysis cells were
   added after the run (later committed). In one of them, the configuration cell shows the
   defaults rather than the settings used (F5).
6. **`git_dirty: true` usually does not mean code was edited.** It is set in 5 runs. The likely
   cause, given in E2's record, is a data file that every data rebuild rewrites. Its suggested
   fix was never made (F6).
7. **Two files can disagree, with the record explaining why.** For example, E3's
   `summary.json` records a gate as FAIL that its record's table shows as PASS (F7).
8. **Three run commits exist only on the researcher's machine.** They were renamed on 2026-12-07.
   The rename map was not in the repository (F8).
9. **The iteration log answers "where did this setting come from?" well, and little else.** It
   has no timeline. Its iteration-3 section mixes plans, results and open decisions in one long
   list, and it uses compact shorthand (F9).
10. **Reproducibility is good overall.** Every kept run records its commit, its full config, its
    package versions and GPU, and its seeds. Shared artifacts are checked by sha256. The main
    limits are raw data that lives only in Drive zips, and the points above (F10).

## Scores

### The run folders

Ratings are for the folder **as it was before this review's additions**. The last column says
what the additions changed.

| Folder | T1 Why | T2 Results | T3 Settings | T4 Next | Accuracy | Reproducibility | After the additions |
|---|---|---|---|---|---|---|---|
| it. 1, E1 `…031047Z` | Gap | Good | Good | Good | Good | Adequate | T1 Good; renamed commit and `git_dirty` explained |
| it. 1, E2 `…143225Z` | Gap | Good | Good | Good | Good | Good | T1 Good |
| it. 1, E3 `…043814Z` | Gap | Good | Good | Good | Adequate | Adequate | T1 Good; gate mismatch and renamed commit explained |
| it. 1, E4 `…162909Z` | Gap | Good | Good | Good | Adequate | Adequate | T1 Good; gate changes recorded |
| it. 1, E5 `…201810Z` (filed as `…223753Z`) | Gap | Good | Good | Good | Gap | Gap | T1 Good; renamed to the run it describes, its files added, duplicate removed |
| it. 1, E5 `…222936Z` | Gap | Good | Good | Good | Good | Adequate | T1 Good; added cells explained |
| it. 1, E6 `…232307Z` | Gap | Good | Good | Good | Good | Good | T1 Good |
| it. 1, E7 `…225105Z` | Gap | Good | Good | Good | Good | Good | T1 Good; `summary.json`'s proposal explained |
| it. 2, E1 `…220954Z` | Gap | Good | Good | Good | Good | Good | T1 Good |
| it. 2, E3 `…060547Z` | Gap | Good | Good | Good | Adequate | Good | T1 Good; gate mismatch explained |
| it. 2, E4 `…074737Z` | Gap | Adequate | Good | Adequate | Adequate | Gap | T1 Good; later reading and notebook state recorded |
| it. 2, E5 `…110333Z` | Gap | Good | Good | Good | Good | Good | T1 Good |
| it. 2, E6 `…170153Z` | Gap | Good | Good | Good | Good | Adequate | T1 Good |
| it. 3, E1 `…235542Z` | Gap | Good | Good | Good | Good | Good | T1 Good |
| it. 3, E4 `…025334Z` | Gap | Good | Good | Good | Good | Good | T1 Good |
| it. 3, E10 `…051411Z` | Adequate | Good | n/a | Good | Good | Good | T1 Good |
| it. 3, E10 `…201144Z` | Adequate | Good | n/a | Good | Adequate | Good | T1 Good; "commit B" resolved |
| it. 3, E11 `…051847Z` | Adequate | Good | n/a | Good | Good | Good | T1 Good |

Why the ratings are what they are:
- **T1 is a Gap everywhere before the additions.** The question each notebook answers is in its
  question card, but the reason for *this* run is not in its record. That reason might be a
  first pass, a re-run after the candidate hint, or a probe after a flat curve. For E10 and E11
  the question card itself names the trigger (E4's ρ₈), so they rate Adequate.
- **T2 is Good almost everywhere.** The records state what was measured, then what it means, then
  other explanations, with intervals and confidence in words. E4 in iteration 2 is Adequate
  because one of its readings was later revised (F4).
- **T3 is Good wherever a run decides settings.** Each record names every key with its old and
  new value and the rule behind it, and it says plainly when a proposal is not copied (for
  example, E1 keeps 88 s per update against a measured 101 to 104 s, with a stated reason). E10
  and E11 decide no setting, so T3 does not apply.
- **T4 is Good almost everywhere.** Each record ends with follow-ups and a named next step.
- **Accuracy and reproducibility:** see findings F2 to F8.

### The iteration log (`results/explore/README.md` at `ac4acad`)

| Topic | Completeness | Accuracy | Clarity | Reproducibility |
|---|---|---|---|---|
| T1 Why each run | Gap: what opened each iteration and the planned re-runs are there, but not why each run was made | Good | Adequate | n/a |
| T2 Results | Adequate: one bullet list per iteration; nothing for runs that were not kept | Adequate: two statuses are wrong (F2, F11) | Gap: iteration 3's results sit among plans and open choices | n/a |
| T3 Settings | Good: every key changed, old and new, with its config commit | Good: every cited commit exists and touched `shared.json` where stated | Adequate: compact shorthand | Good: with `provenance`, every setting can be traced |
| T4 Direction | Good: what opened the next iteration is named, with its document | Good | Adequate | n/a |

## Findings in detail

### F1. No record said why its run was made

Every `decision.md` starts with its Observed tables. The reason for the run was in three other
places:
- the notebook's question card says what the notebook asks, but not why it ran *then*;
- the log's "Opened by" and "Planned re-runs" say why a group of runs happened;
- a few records mention it in passing, for example E5 `…222936Z`'s learning-rate override.

For re-runs and probes, an auditor reading one folder could not tell, from that folder, which
problem prompted the run.

**What was done:** each of the 18 records now ends with a dated section, "Added in the records
review (2026-12-15)". Its first paragraph, "Why this run", is written from the question card at
the run's commit and from the log. Each notebook's decision-record template now has a "Why this
run" section, so future records state it themselves (see "Changes to the recording process").

### F2. Iteration 1's E5: a record filed under another run's name

The log listed `E5-20261207T201810Z-9811dad-pilot` as "not kept: no decision written; the
exploit gate failed", and `E5-20261207T223753Z-9811dad-pilot` as the run of record. The review
found the following.

**What the files show** (observed):
- The Observed tables of the two runs' records are identical, number for number.
- The `…201810Z` export has a `decision.md` whose four open sections were never filled in. So a
  record was written, but not interpreted.
- The review recomputed the numbers that the `…223753Z` record quotes from the `…201810Z`
  export's raw `probe.jsonl` and `eval_games.jsonl`. They match:
  - probe EIG change: B +0.0064, I +0.0085, S +0.0031;
  - conditional probe EIG change: B +0.0007, I +0.0085, S +0.0020;
  - B's question mass: +0.020;
  - dev wins: start 9.4%, B 7.8%, I 7.8%, S 10.9%.
- The `…201810Z` config holds the settings the `…223753Z` record names: `arm_minutes` 40 and
  `TIME_BUDGET_MIN` 240.
- The `…223753Z` notebook never ran its export cell, so no zip of a run with that name exists.
  Its setup and configuration cells have no execution count. Its training cell prints "239 min
  left" after the third arm. A single 240-minute run with three arms of about 35 minutes each
  cannot print that.
- The file times in the `…201810Z` export are about five minutes earlier than the `…223753Z`
  run folder's start, if the researcher's machine keeps US Eastern time. This is a weak hint,
  because unpacking a zip may or may not keep the original times.

**What it means** (interpretation). The record describes the run `…201810Z`. The name
`…223753Z` is that of a later notebook session in which the record was written, and that session
made no export of its own. Whether that session also repeated the training cannot be told from
the files. On 2026-12-15 the team chose not to pursue the question: every number in the record is
a number of the `…201810Z` data either way, and the record's analysis is correct for that data.

**What was done** (the team's decision, 2026-12-15):
- The folder was renamed to `E5-20261207T201810Z-9811dad-pilot`, and the record's first line now
  names that run.
- That run's `config.json`, `summary.json`, `environment.json`, figures and small raw files were
  copied from its export, unchanged. Their sha256 values are in the record's addition.
- The central history lists the run once, as the run of record.

### F3. Changes of rules after seeing data

The notebooks write their predictions, gates and decision rules before each run, as a light
pre-registration. The review listed every case where one of these was changed or overridden
after the data were seen.

| Run | What changed after the data | Stated where |
|---|---|---|
| E1 `…021433Z` → `…031047Z` (it. 1) | The memory accounting formula was corrected after an out-of-memory result. Its "fits" predictions became consistency checks, not evidence | E1's record, "Alternative explanation" |
| E3 (it. 1 and 2) | The reference-check gate failed (0.028 and 0.020, against 0.01) and was accepted as a deviation. The masks were inspected after the gate ran | E3's records, "Decision" |
| E4 `…150735Z` → `…162909Z` (it. 1) | The rules were rewritten for an all-lost start. The log-prob gate went from the largest gap at most 0.001 to the mean gap at most 0.01, and the KL alarm from the largest value to the mean of the last third | **Commit `1471ce9`'s message only.** The record says the rules were rewritten, not which gates were loosened. Now in the record's addition |
| E5 `…201810Z` and `…222936Z` (it. 1) | The exploit gate failed, and the values were copied anyway, as a false positive of a rule with no noise margin | E5's records, "Decision" |
| E5 `…222936Z` (it. 1) | The learning rate was set to 1e-4 in the notebook, against `shared.json` | E5's record, "Interpretation" |
| E7 (it. 1) | Two departures from the rule: keep the cached driver despite one failed parity gate, and do not build prompt sharing | E7's record, "Decision" |
| E1 `…235542Z` (it. 3) | The checkpointing rule changed before the run, from "only if needed" to "stays on" | E1's record and the log |
| E4 `…074737Z` and `…025334Z` (it. 2 and 3) | Analyses not planned before the run (t-tests within the run; the I-against-B advantage cosine) | Both records say they were not planned |
| E10 `…051411Z` (it. 3) | An assumption was found broken after the run, and the failed predictions were re-checked with exact end reasons | E10's record, "Found after the run" |

So the project's practice is open about changes made after the data, with one exception: the
E4 gate change, which was in a commit message only.

### F4. Readings revised later, without a pointer back

- **E4 in iteration 2** says "The policy learned this time" and "Unlike the previous run, the 80
  updates changed play". The flat-curve report later reads the same numbers as "an early setback
  and a recovery, not an improvement". The log mentions this, but the record did not point to
  the report. The record's addition now does.
- **E4 in iteration 3** already has a note added after the record (2026-12-13), which corrects
  one of its claims. This is the pattern to follow.
- The other later revisions, mainly E6's reading of E5, are consistent with what the records
  themselves say, so those records need no pointer.

### F5. The executed notebook is not always the code that ran

Check 3 compared each executed notebook with the notebook at its commit.

- **Runs whose notebooks match their commit,** apart from the edits each record names (for
  example `TIME_BUDGET_MIN`, `sft_epochs`, `games`, `GIT_REF`): E1 in every iteration, E2, both
  E3 runs, E6 in both iterations, E7, E5 in iteration 2, E4 in iteration 3, both E10 runs and
  E11.
- **E5 `…222936Z`:** ten analysis cells were added in the notebook, and the record's
  conditional-EIG numbers come from them. They were committed later, in `71699c8`
  (2026-12-08). The record states the learning-rate override, but not the added cells.
- **E4 `…074737Z`:**
  - two analysis sections (3b and 5b) were added after the run; they were committed later, in
    `6bc671a` (2026-12-09);
  - the cells ran out of order;
  - the saved copy's configuration cell shows the committed defaults (128 sibling games, 40
    updates, 90 minutes) and was not executed in the saved copy, while `config.json` records
    200, 80 and 480. For that run, `config.json`, not the notebook, is the authority on
    settings.
- **E5 `…201810Z`:** its executed notebook comes from the later session `…223753Z`, which did
  not execute every setup cell and never ran its export cell (F2). Its `config.json` is the
  authority on settings.

### F6. What `git_dirty` means

`git_dirty` comes from `git status --porcelain --untracked-files=no` in the cloned repository
(`src/integration/runs.py`). It is true when a tracked file has changed in the clone. It does not
see edits made in the open Colab notebook. Five kept runs have it:
- E1, E2 and E4 in iteration 1;
- E5 in iteration 2;
- and, among unkept runs, the two earlier E1 runs of 2026-12-07.

E2's record gives the likely cause: rebuilding the game data rewrites one field of
`data/processed/uci_zoo/profile_audit.json`, so a second run in the same Colab session sees that
file as changed.
- **This fits four of the five kept runs.** Each started soon after another run that rebuilt
  the data, probably in the same Colab session: E2 after E2, E4 after E4, and E5 after E4.
- **It cannot be confirmed for E1 in iteration 1,** where the first E1 run of the day was already
  dirty.
- **One record misreads the flag:** E4 in iteration 1 attributes its notebook edits to it.
- **E2's suggested fix, regenerating and committing that file, was never made.** As of
  2026-12-15, `profile_audit.json` has not changed since 2026-12-06. So the flag will keep
  appearing for this reason alone.

### F7. Files that disagree, with the record explaining why

- **E3, both iterations.** `summary.json` records `masks_inspected` as 0 (FAIL). The record's
  table shows 1 (PASS), because the decision cell was run again after the flag was set by hand.
  Each record's Decision section explains this.
- **E7.** `summary.json`'s `decides` holds the automatic proposal, the reference driver. The
  record keeps the cached driver as a stated departure.
- **E1, iterations 2 and 3.** `summary.json` proposes 101.4 s and 104.1 s per update. The records
  keep 88 s with a stated reason: the real trainer took 81.7 s per update in E6, and E1's
  worksheet is known to overstate the cost. E4's later run measured 82.5 s, which agrees.

None of these is an error, but an auditor who reads `summary.json` alone would be misled. The
central history says, for each setting, which record is the authority.

### F8. Renamed commits

On 2026-12-07 the commit messages were rewritten to remove a trailer. This changed the commit
names but not the code. Three run commits now exist only in the researcher's local repository:
- `93f24be`, now `733c52d` (E1 `…031047Z`);
- `977af7b`, now `71bd8d6` (E3 `…043814Z`);
- `a26d06a`, now `7d1e6da` (two unkept E1 runs).

The log mapped the first two. The full map (14 commits) was only in `temp/`. It is now in
[`results/experiments/sha-rewrite-2026-12-07.txt`](../results/experiments/sha-rewrite-2026-12-07.txt).

### F9. The iteration log

**What it did well.**
- For every iteration: what opened it, what was carried over, every run with its status, every
  key changed with its old and new value and its config commit, and what opened the next
  iteration.
- Every commit it cites exists. Each one that is said to change `shared.json` does so.

**What it lacked.**
- A timeline of all runs, with dates and one-line results.
- The reason for each run (F1).
- Results for runs that were not kept. Several of them hold evidence later records rely on, for
  example E4's first pilot, which showed the 6% win rate that led to the candidate hint.
- A clear separation of observed results from plans and open choices. Iteration 3's section is
  one long list in which the memory remedy, the flat-curve diagnosis, three diagnostic runs,
  their results and the open team decision are interleaved.
- Plain language. Phrases such as "`reward.move_cost` null → 0.01", "(`…220954Z`)" and runs of
  key names are precise but hard to read for someone new to the project.
- Definitions of ρ₈, B_noise, distinct share and PODS, which it uses without defining.

**What was done:** the log was rewritten as the central history. Its settings tables are kept,
updated, in an appendix.

### F10. Reproducibility overall

**Strengths, in every kept run:**
- the commit, the Python and package versions, and the GPU (`environment.json`);
- the full configuration, including `shared.json` and the notebook's own keys (`config.json`);
- the seeds, one per source of randomness;
- the game manifests, checked against their sha256 before use;
- registered artifacts, checked by sha256 before use;
- the executed notebook.

E10 and E11 also pin `GIT_REF` to a full commit and include post-run check scripts.

**Limits:**
- **Large raw files live only in the run zips on the shared Drive.** Examples: per-move logs,
  sibling samples, evaluation rows and trainer batches. Records before iteration 3 rarely name
  the zip. Its name follows a fixed rule (`egrpo-shared/E#/<run folder name>.zip`), so the zips
  are findable.
- **Before iteration 3, runs used the branch tip, not a pinned `GIT_REF`.** `environment.json`
  still records the exact commit, so this is a convenience gap, not a loss.
- **Points F2, F5, F6 and F8 above.**
- **Session-to-session timing varies by 8–16%** (E1 in iteration 3). So times and costs will
  differ more on re-runs than accuracy or memory numbers.

### F11. Smaller items

- **The DPO run was said to have "no decision written".** In fact its filled-in record exists in
  git history, deleted when the notebook was retired:
  `git show 79583a4^:results/explore/E8/decision.md`. It concluded that DPO on question
  preferences is not a useful secondary baseline: probe EIG fell by 0.031, and dev moves rose by
  1.0.
- **"Commit B"** in E10's second record, and once in E11's notebook, is a label from an internal
  plan document. It means `ac4acad`. The record now says so, and the notebook's comment is left
  as it is.
- **A duplicated block** in iteration 1's E5 record was removed (F2's record).
- **E5 in iteration 1 has a figure line labelled "E4 gate" at 1e-3,** which no longer matches
  E4's gate. Both E5 records already note this.

## Remediation

### The process

No experiment was re-run. The process was:

1. **Keep the original record text.** Each fix is added at the end of `decision.md`, under the
   dated heading "Added in the records review (2026-12-15)". This follows what the E6, E10 and
   E11 records already do for findings made after a run. The only exception is iteration 1's
   E5 record (F2): its duplicated block, a copy error, was removed, and its first line now names
   the run it describes. Its addition says both.
2. **Recover from the best available source, in this order:**
   1. the executed notebook's printed outputs;
   2. the small raw files in the run folder;
   3. the local exports and zips (checked by sha256 where a record names one);
   4. git at the run's commit (the notebook's source, `shared.json`, commit messages);
   5. the findings and decision documents.
3. **End every gap in one of three states:**
   - *recovered:* fixed, with its source named;
   - *recoverable from Drive:* the information exists only in a named Drive zip;
   - *not recoverable:* say what is lost, and which claims it weakens.

### What was done, gap by gap

| Gap | State | Where it was fixed, and from what |
|---|---|---|
| No "why this run" in any record (F1) | Recovered | All 18 records' additions, from the question cards at each run's commit and the log |
| E5 filed as `…223753Z`: no config, summary or environment file; data source unclear (F2) | Recovered | Folder renamed to `…201810Z`, the run it describes; that run's files copied from its export; numbers recomputed from its raw files |
| E5 `…201810Z`: duplicated block (F11) | Recovered | Removed; stated in its addition |
| E4 iteration 1: gate changes not in the record (F3) | Recovered | Its addition, from commit `1471ce9`'s message |
| E4 iteration 2: "the policy learned" later revised (F4) | Recovered | Its addition, pointing to the flat-curve report |
| E4 iteration 2 and E5 `…222936Z`: notebooks not the code that ran (F5) | Recovered | Their additions, naming the later commits that hold the added cells (`6bc671a`, `71699c8`) and `config.json` as the authority |
| `git_dirty` unexplained or misread (F6) | Partly recovered | Additions to E1 and E4 (iteration 1) and E5 (iteration 2). The actual changed file for E1 in iteration 1 is not recoverable |
| `summary.json` against record (F7) | Recovered | Additions to both E3 records and to E7; explained in the central history |
| Renamed commits (F8) | Recovered | `results/experiments/sha-rewrite-2026-12-07.txt`, copied from `temp/` |
| Unkept runs without results in the log (F9) | Recovered | The central history's timeline and run entries, from the local exports |
| DPO run's record (F11) | Recovered | Located in git history; cited in the central history |
| "Commit B" (F11) | Recovered | E10's second record's addition |
| E6 iteration 2: no `summary.json`, no figures | Not recoverable | The run crashed before writing them. Its record rebuilt the tables from the saved files |
| Large raw files of every run | Recoverable from Drive | Each run's zip, `egrpo-shared/E#/<run folder name>.zip`. The central history says which records depend on them |
| The retired DPO run's raw files | Recoverable from Drive only | `egrpo-shared/E8/20261207T134304Z-6fe3baf-pilot.zip` by the naming rule; not in the local exports |

### What cannot be recovered, and what it weakens

- **Whether the later session `…223753Z` also repeated E5's training.** The team chose not to
  pursue this. It weakens nothing, since every number in the record is a number of the
  `…201810Z` data.
- **The exact uncommitted change behind `git_dirty` in iteration 1's E1.** The executed notebook
  matches its commit, so any change was outside the notebook. The most likely candidate does not
  touch the measurement. This weakens E1's memory and cost numbers very little.
- **E6 iteration 2's summary file and figures.** The record's tables were rebuilt from the saved
  points with the notebook's own functions, so nothing it claims is lost.

## Changes to the recording process

To keep future records consistent with these fixes:

- **Every notebook's decision record now opens with "Why this run".** The section is added to the
  template in the decision-record cell of E1 to E8, E10 and E11. It asks for the question, what
  prompted the run now, and the earlier run or document that led to it.
- **"Recording a decision" in `notebooks/experiments/README.md`** now asks the recorder to:
  - fill in "Why this run";
  - list any edit made in the notebook, and explain `git_dirty` if it is true;
  - name the run's Drive zip and its sha256;
  - record any rule, gate or prediction changed after seeing data;
  - add the run's entry to the central history, using its template;
  - add a dated note to an earlier record when a later run or report changes how that record
    should be read;
  - write in plain language, keeping the technical terms.
- **Its file list now matches practice:** predictions are kept in `summary.json`, and only E1
  also writes `predictions.json`.
- **The iteration log is now the central history,** with a run-entry template.

**Left for the team** (not done here, because they change data or code):
- Regenerate and commit `data/processed/uci_zoo/profile_audit.json`, so that `git_dirty`
  reflects only real edits (F6).
- Replace "commit B" in E11's notebook comment with `ac4acad`.

## How the checks can be repeated

The checks used only git, Python and the files named above. To repeat check 3 for one run:

```
git show <commit>:notebooks/explore/<notebook>.ipynb > committed.ipynb
```

Then compare the code cells of `committed.ipynb` with the run folder's `notebook.ipynb`,
leaving out the decision-record cell.

To repeat the F2 recomputation, read `probe.jsonl` from the `…201810Z` export. Average
`probe_eig`, `conditional_probe_eig` and `question_mass` by arm and update. Then subtract the
start's values from those at update 27.
