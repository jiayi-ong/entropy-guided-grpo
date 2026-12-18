# E1 decision record (20261207T031047Z-93f24be-pilot, mode pilot)

## Observed
Predictions:
                           name  observed op  threshold  passed
        rollout_share_of_update  0.255396  <       0.50    True
fits_1p5b_without_checkpointing  0.000000 ==       0.00    True
   fits_1p5b_with_checkpointing  1.000000 ==       1.00    True
     fp16_mean_abs_logprob_diff  0.007238  <       0.01    True

Gates:
                      name  observed op  threshold  passed
          oom_or_nonfinite  0.000000 ==       0.00    True
    peak_reserved_fraction  0.655281 <=       0.85    True
      fp16_nonfinite_count  0.000000 ==       0.00    True
fp16_mean_abs_logprob_diff  0.007238  <       0.01    True

Proposed values: {"model.name": "Qwen/Qwen2.5-1.5B-Instruct", "model.revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", "model.fallback_revision": "7ae557604adf67be50417f59c2c2f167def9a775", "model.gradient_checkpointing": true, "grpo.micro_batch": 4, "grpo.groups_per_update": 8, "cost.seconds_per_update": 87.784324317352, "grpo.updates_per_run": 205}

## Interpretation
- The abstract's model fits a free T4. Qwen2.5-1.5B in fp16 with a rank-8 LoRA adapter can train on 4 complete games at a time if
gradient checkpointing is on. The largest memory use of any stage is 10.25 GB (66% of the T4), when all 32 games of an update hold
their cache at the 1,640-token limit. The checkpointed update needs 9.16 GB (59%). Without checkpointing, the update runs out of
memory for both models (after using more than 14 GB). So the main runs keep the abstract's model size: QLoRA and the 0.5B fallback
are not needed, and the only hardware change from the abstract is LoRA in fp16 on a T4 instead of QLoRA on an L4.
- One update costs about 88 s. An update is 8 groups of G = 4 games (32 training games). With games as long as the random
controller's (10.6 moves on average, up to 20), playing them takes 22.4 s and training on them 65.4 s. With greedy-length games (5
moves), the update costs 81 s. That is about 41 updates per T4-hour. The plan assumed about 90 s (A1), so the time estimates of E3
to E9 need no rescaling for training.
- Training, not playing, is most of the cost. Playing the games is about a quarter of an update (25.5%; the prediction was below
50%). The forward and backward passes over 8 microbatches take 54 s, and the reference pass for the KL penalty takes 12 s (13%,
needed only while beta > 0). So the levers on cost are the number of games per update (G x groups) and beta, both set by E4, not
generation speed. E7 matters mainly for exactness.
- The main matrix fits the budget. With 12 runs and 60 T4-hours, a run could afford at most 205 updates if training used all of the
time. That is twice the provisional floor of 100. All five arms (B, I, U, S, T) with their planned seeds fit, so no arm has to be
dropped for cost.
- fp16 is precise enough for GRPO. Over 521 action tokens, fp16 log-probabilities differ from fp32 by 0.007 nats on average (median
0.004, largest 0.055), with no overflow. In a probability ratio, that is about 0.7% on average and 6% at worst, well inside GRPO's
clip range of +/-20% (epsilon = 0.2).
- Equal updates do not mean equal GPU time: an update costs 81 s with short games and 88 s with long ones. Arms that shorten games
will use less GPU time for the same number of updates. This is why the main runs compare arms at equal updates and report GPU time
alongside (README section 5.3).

## Alternative explanation
- Could the fit come from measuring each stage on an empty cache? Real training does not clear PyTorch's memory cache between
playing and training. Run 20261207T014446Z accidentally ran this same workload without clearing the cache: reserved memory rose to
97-99% of the T4, yet the worst-case cache stage and the checkpointed update both finished, because PyTorch frees cached blocks
before it gives up. So the fit does not depend on the clean cache. Not tested: memory over hundreds of updates (each stage ran only
4 times).
- Could the cost be low because the timed games are short? The timed games are scripted controller games, not the policy's own. If
every game ran to the 1,640-token context limit, playing would take about 31 s and training about 5% longer, so an update would
cost about 100 s. The cost per update therefore lies between about 81 s (greedy-length games) and 100 s (every game at the limit).
Training is already priced on the long side: every microbatch is timed with the 4 longest random games (1,460-1,561 tokens), while
an average random game has about 1,320.
- Could the cost be off because the timed update is not the real GRPO step? It is a stand-in: masked NLL and AdamW on one
microbatch, multiplied by 8, plus one reference pass per microbatch. TRL's GRPO step does the same forward and backward work but
adds its own overhead (advantages, logging, bookkeeping), so real updates may be somewhat slower. E4 and E5 time the real step.
- Could the agreement between runs be shallow? This run (3 repeats) and run 20261207T021433Z (5 repeats) agree within 3.3% per
stage and 0.3% per update (87.8 s against 87.6 s), and their memory peaks are identical. Both ran on Colab T4s on the same day,
possibly on the same machine. This shows the measurement is repeatable, not that every T4 (for example Kaggle's) runs at the same
speed. The fp16 numbers are identical across runs because that computation is deterministic, so they are one measurement, not
three.
- Could the predictions have passed for the wrong reason? The rollout-share prediction was fixed before any run, so its pass is
real evidence. The two "fits" predictions come from the accounting table, whose formula was corrected after run 20261207T021433Z
showed the out-of-memory result. Their pass here is a consistency check, not independent evidence. The evidence for the fit is the
measured memory.

## Decision, and the config keys to change
Use Qwen2.5-1.5B-Instruct with gradient checkpointing for the main runs. In configs/explore/shared.json:
- model.name: stays "Qwen/Qwen2.5-1.5B-Instruct"
- model.revision: "989aa7980e4cf806f80c7fef2b1adb7bc71aa306" (pins the weights measured here)
- model.fallback_revision: "7ae557604adf67be50417f59c2c2f167def9a775"
- model.gradient_checkpointing: true (required: without it the update runs out of memory)
- grpo.micro_batch: 4 (4 complete games per microbatch, as measured)
- grpo.groups_per_update: 8 (32 games per update; kept as configured, and affordable)
- cost.seconds_per_update: 88 (87.8 s measured with random-length games, rounded)
- grpo.updates_per_run: 150 (a first ceiling for E6; see below)
- In "pending": remove the six keys above, and change "grpo.updates_per_run" from "E1, then E6" to "E6".

Why 150 and not the worksheet's 205: 205 updates fill all 60 T4-hours with training alone (12 runs x 5.0 h). Every run also needs
dev evaluations and probe passes (E5 adds them to its budget check, which would fail at 205), learning-curve evaluations for H2, a
test evaluation, and room for a rerun. At 150 updates, a run takes 3.7 h and the matrix 44 T4-hours, leaving about 16 T4-hours (80
min per run). Even if every game ran to the context limit (about 100 s per update), the matrix would take 50 T4-hours. 150 is above
the provisional floor of 100, and E6 can only lower it (it proposes the smaller of this value and its forecast).

## Confidence and caveats
- Memory: high confidence. The fit with checkpointing and the failure without it were measured directly, for both models, with
identical peaks in two runs. The worst stage leaves 3.0 GB below the 85% gate. That is enough for the real GRPO step's extra
buffers, but not for a larger microbatch or a longer context without measuring again.
- Cost: moderate confidence. Timing noise is small (3 repeats, at most 3.2% spread; replicated by run 20261207T021433Z within
0.3%). The larger uncertainty is the workload: controller games instead of the policy's, a stand-in update, and one microbatch
multiplied by 8. The plausible range is about 81-100 s per update, before TRL's own overhead.
- Assumptions this decision rests on: G = 4 and 8 groups per update (if E4 changes G, the cost changes roughly in proportion; G = 8
would make it about 175 s per update). Beta > 0, so the reference pass is counted. 12 main runs and 60 T4-hours (planning inputs,
not measurements; E9 sets the number of runs). Kaggle's T4s behave like Colab's.
- Not measured here: evaluation and probe time (assumptions A2 and A3), memory over many updates, and fp16 error after training.
The 521 action tokens came from 32 greedy games scored by the base model with a fresh adapter; a more confident trained policy
could have a different error.
- Known flaw in the prediction table: it counts the model's tied output layer twice (about 0.47 GB for 1.5B), so its totals run a
little high. It changes no prediction and not the decision.
- Follow-ups: E3 can run now. E4 measures the real GRPO step's memory and time; if its seconds per update differ from 88 s by more
than about 10%, update cost.seconds_per_update. E5 reports the matrix time with evaluation included. E6 sets updates_per_run (at
most 150). Re-run E1 if the model, the LoRA targets, the context limit (the 32-candidate variant needs about 2,351 tokens), G,
groups_per_update or micro_batch change.

## Added in the records review (2026-12-15)

These notes were added after the run by the review of the exploratory-run records
(`docs/findings-2026-12-15-explore-records-review.md`). The text above is unchanged.

**Why this run.** This is E1's first pass, in iteration 1, with the initial design. E1 runs
first because every other notebook depends on its answers: whether the 1.5B model can be trained
on a free 15 GB T4 GPU, and how long one GRPO update takes. It was the third E1 attempt that day.
The first (`E1-20261207T014446Z-a26d06a-pilot`) did not clear the GPU memory cache between
stages. The second (`E1-20261207T021433Z-a26d06a-pilot`, 5 repeats) agreed with this run, and its
out-of-memory result led to a correction of the memory accounting before this run (see the
record's "Alternative explanation"). This run is the clean measurement that the settings came
from.

**Notes from the review.**
- **The commit was renamed.** On 2026-12-07 the commit messages were rewritten, and `93f24be`
  became `733c52d`. The code is identical; only the message changed. To re-run this measurement,
  use `733c52d`. The full list of renamed commits is in `results/explore/sha-rewrite-2026-12-07.txt`.
- **`git_dirty` is true, but the record does not mention it.** This flag means that a file
  tracked by git had changed in the cloned repository on Colab. It does not cover edits made in
  the open notebook. The executed notebook's code matches the notebook at the commit line for
  line, so the change was outside the notebook. E2's record gives the likely cause: rebuilding
  the game data rewrites one field of `data/processed/uci_zoo/profile_audit.json`. For this run
  the cause cannot be confirmed, because the first E1 run of the same day already had the flag.
  It is not recoverable.
- **Where the large raw file is.** `demo_turns.jsonl` (1.2 MB) is only in the run's zip on the
  shared Drive. The local export used by the review had it.
