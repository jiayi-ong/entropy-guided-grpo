# E1 decision record (20261213T235542Z-2f433a1-pilot, mode pilot)

## Observed
Predictions:
                           name  observed op  threshold  passed
        rollout_share_of_update  0.249542  <       0.50    True
fits_1p5b_without_checkpointing  0.000000 ==       1.00   False
   fits_1p5b_with_checkpointing  1.000000 ==       1.00    True
     fp16_mean_abs_logprob_diff  0.005843  <       0.01    True
   fits_1p5b_grpo_update_at_cap  1.000000 ==       1.00    True

Gates:
                      name  observed op  threshold  passed
          oom_or_nonfinite  0.000000 ==       0.00    True
    peak_reserved_fraction  0.735079 <=       0.85    True
      fp16_nonfinite_count  0.000000 ==       0.00    True
fp16_mean_abs_logprob_diff  0.005843  <       0.01    True

Proposed values: {"model.name": "Qwen/Qwen2.5-1.5B-Instruct", "model.revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", "model.fallback_revision": "7ae557604adf67be50417f59c2c2f167def9a775", "model.gradient_checkpointing": true, "grpo.micro_batch": 2, "grpo.groups_per_update": 8, "cost.seconds_per_update": 104.05975324033426, "grpo.updates_per_run": 172}

## Interpretation
- The remedy works. With 2 rows per micro-batch, TRL's GRPO update fits at every width for both models, with no out-of-memory
error. For Qwen2.5-1.5B at the cap of 1,360 tokens, peak reserved memory is 11.49 GB (73.5% of the 15.64 GB T4; 8.57 GB
allocated). With 4 rows the same update ran out of memory. At E6's crash width of 1,313 it is 11.21 GB (71.7%). This row is now
the highest of the chosen setup, so it sets the peak_reserved_fraction gate (0.735, limit 0.85).
- Memory per completion token halved, as Eq. E1.6 predicts for half the rows: 3.79 MB per token for 1.5B and 3.72 for 0.5B,
against 7.33 and 7.47 with 4 rows. That is about 3.1 fp32 copies of the logits of 2 rows (1.22 MB per token each).
- The margin at the cap is 1.80 GB under the 85% gate (13.29 GB). Reserved memory grows by about 6 MB per token between 1,313 and
1,360, so the gate would be reached about 300 tokens past the cap. The longest possible game needs 1,344.
- The forecast was 0.80 (12.45 GB reserved); the measurement is 0.96 GB lower. Allocated memory matched the forecast's basis: 8.57
GB, against 8.82 GB for 4 rows at width 680 (the same logits) on iteration 2's line. The difference is the allocator's spare
memory: 2.93 GB above allocated at the cap here, against 3.9-4.5 GB with 4 rows.
- Micro-batch 2 costs no measurable time. The real GRPO step took 3.60 s per row at 727 tokens and 3.93 s at 842, against 3.40 and
3.87 s with 4 rows (1-6% more). But stages that do not depend on the micro-batch ran 8-16% slower for 1.5B in this session than in
iteration 2 (playing the random games: 18.9 s against 16.3 s), so the difference is within session-to-session variation. The
worksheet gives 104.1 s per update (26.0 s playing, 78.1 s training: 16 micro-batches of 4.88 s), against 101.4 s with 4 rows.
- The rest repeats iteration 2. The stages that do not depend on the micro-batch used the same memory (rollout 9.05 GB; worst-case
cache 10.24 GB, 65.5%). fp16 log-probabilities differ from fp32 by 0.0058 nats on average over 521 action tokens (99th percentile
0.034, largest 0.053), identical to iteration 2, with no overflow. Playing is 25% of an update.
- The prediction fits_1p5b_without_checkpointing failed. Eq. E1.2 computed 11.16 GB for the 1.5B update without checkpointing,
under the 13.29 GB limit, so it predicted a fit. The update ran out of memory at 14.91 GB allocated. The 0.5B update without
checkpointing fit, but used 11.36 GB against 6.17 GB computed. With checkpointing the equation is accurate: 6.42 GB computed
against 6.25 GB measured for 1.5B, and 3.81 against 3.92 GB for 0.5B. So only its activation term without checkpointing is too
small: about 3x for 0.5B (7.8 GB against 2.6 GB), and at least 1.7x for 1.5B.
- So the change to the checkpointing rule before this run did not change the choice. The change assumed, from Eq. E1.2, that the
stand-in update might fit without checkpointing. It does not, so the old rule ("only if needed") would also have chosen
checkpointing. The new rule stays, because section 5b measures the worst case only with checkpointing.

## Alternative explanation
- Did the update fit because of a different GPU or session, rather than the halved rows? No. The stages that do not depend on the
micro-batch used the same memory as in iteration 2, to two decimals, and the slope halved, as the logits of 2 rows predict.
- Does the synthetic batch (the longest random game repeated to the width) represent the real trainer at 2 rows? With 4 rows, E1's
line matched E6's logged peaks within about 1%. The construction is the same here, but the 2-row trainer has not run yet: E6's
re-run is the check.
- Could real training need more than these isolated stages? Each stage here starts with an emptied cache. In training, memory
reserved by sampling stays reserved: with 4 rows, E4 and E6 held 14.0-14.3 GiB reserved from their first updates. The update's own
peak (8.57 GB allocated at the cap) leaves room, but fragmentation could still matter.
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True stays the untested fallback.
- Is the 1-6% time difference a real cost of micro-batch 2? One run per setting cannot separate it from session variation. Either
way it is below the 10% bar for changing cost.seconds_per_update.
- Why does Eq. E1.2 underestimate the update without checkpointing? Something held only when activations are kept for the backward
pass is missing from its per-layer term (34 bytes per token and hidden unit). The cause is not identified. It matters only for
setups without checkpointing, which are no longer candidates.

## Decision, and the config keys to change
The memory gates pass: the 1.5B setup with gradient checkpointing and micro-batch 2 fits the worst-case update. In
configs/explore/shared.json:
- grpo.micro_batch: 4 -> 2. Remove it from "pending".
- cost.seconds_per_update: stays 88. Remove it from "pending". The real trainer took 81.7 s per update in E6 with 4 rows.
Micro-batch 2 adds at most about 6% to its 63 s of training (about 4 s), so about 86 s, within the 10% bar set in iteration 1. The
worksheet's 104.1 s keeps its known upward bias: random-controller games, with every micro-batch at the widest random game.
- model.name ("Qwen/Qwen2.5-1.5B-Instruct"), model.revision, model.fallback_revision, model.gradient_checkpointing (true) and
grpo.groups_per_update (8): unchanged, confirmed by this run.
- grpo.updates_per_run: stays 150, pending on E6. The worksheet's 172 updates fill all 60 T4-hours with training alone; at 88 s
per update, 12 runs of 150 take 44 T4-hours.
- "pending" keeps only "grpo.updates_per_run": "E6". Provenance: every key above points to this run (iteration 3), except
grpo.updates_per_run.

No other notebook re-runs for micro-batch 2:
- E4, E5 and E8: under dr_grpo the update does not depend on the micro-batch
(test_dr_grpo_update_does_not_depend_on_the_microbatch).
- E3: its SFT adapter is a registered artifact, and nothing re-trains it.
E6 runs next at micro-batch 2, after the flat-curve diagnosis.

## Confidence and caveats
- Memory: high confidence that the worst case fits. Two models, four widths, three repeats each, no out-of-memory error, and the
slope halved as predicted. The margin at the cap is 1.8 GB.
- Cost: moderate confidence. There is one run per setting, and the session-to-session variation (8-16% on unchanged stages) is
larger than any effect of the micro-batch.
- Not measured: the real 2-row trainer over a full run, and its reserved memory with sampling in between. Check E6's logged peaks.
- Two couplings to fix before E3 or E4 re-run at micro-batch 2. Smoke mode pins micro-batch 4 in E4-E8, so the smoke tests do not
catch them:
  - E3 sets the sequences per SFT step to grpo.micro_batch x accumulation (4 x 4 = 16 for the registered adapter). A re-run must
    use accumulation 8 to train the same SFT.
  - E4's row-by-row audit (cell 33) takes micro_batch // G groups, which is 0 at micro-batch 2. It needs at least one group.
- Follow-ups: fix the two couplings; diagnose the flat curve; then run E6 at micro-batch 2, watching peak reserved memory.

## Added in the records review (2026-12-15)

These notes were added after the run by the review of the exploratory-run records
(`docs/findings-2026-12-15-explore-records-review.md`). The text above is unchanged.

**Why this run.** This run opened iteration 3. The previous E1 run showed that the worst-case
update does not fit at micro-batch 4. The team chose micro-batch 2 as the remedy on 2026-12-13,
and this run measures it at the completion cap.

**Notes from the review.** None beyond the record. Its settings, evidence and reasons for keeping
88 s per update are complete and consistent with `summary.json` and the log.
