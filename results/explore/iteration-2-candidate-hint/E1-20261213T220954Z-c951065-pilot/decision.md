# E1 decision record (20261213T220954Z-c951065-pilot, mode pilot)

## Observed
Predictions:
                           name  observed op  threshold  passed
        rollout_share_of_update  0.263210  <       0.50    True
fits_1p5b_without_checkpointing  0.000000 ==       0.00    True
   fits_1p5b_with_checkpointing  1.000000 ==       1.00    True
     fp16_mean_abs_logprob_diff  0.005843  <       0.01    True
   fits_1p5b_grpo_update_at_cap  0.000000 ==       0.00    True

Gates:
                      name  observed op  threshold  passed
          oom_or_nonfinite  1.000000 ==       0.00   False
    peak_reserved_fraction  0.936786 <=       0.85   False
      fp16_nonfinite_count  0.000000 ==       0.00    True
fp16_mean_abs_logprob_diff  0.005843  <       0.01    True

Proposed values: {"model.name": "Qwen/Qwen2.5-1.5B-Instruct", "model.revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", "model.fallback_revision": "7ae557604adf67be50417f59c2c2f167def9a775", "model.gradient_checkpointing": true, "grpo.micro_batch": 4, "grpo.groups_per_update": 8, "cost.seconds_per_update": 101.36158791833894, "grpo.updates_per_run": 177}

## Interpretation
- E6's crash is reproduced, and its cause is confirmed. Section 5b runs TRL's own GRPO loss on one micro-batch of 4 rows, through
accelerate's fp16 wrapper, as training does. For Qwen2.5-1.5B it ran out of memory at completion widths of 1,313 tokens (E6's
crash) and 1,360 (the cap). It fit at 842 (E6's widest batch before the crash), with 14.51 GB peak reserved (93% of the T4), and
at 727 (the longest random game), with 13.05 GB (83%).
- Memory grows in a straight line with the completion width, by 7.3-7.5 MB per token: 7.33 for 1.5B (727 to 842) and 7.47 for 0.5B
(all four widths; 7.34, 7.48 and 7.59 between neighbouring widths). One fp32 copy of the logits of 4 rows costs 2.43 MB per token,
so about three copies are alive at the peak (Eq. E1.6), as predicted.
- At micro-batch 4, no allocator setting can bring the 1.5B worst case under the 85% gate. Extending the line, the update needs
13.5 GB allocated at 1,313 tokens and 13.8-13.9 GB at 1,360. That is 86% and 88-89% of the 15.64 GB card, before any
fragmentation.
- The 0.5B fallback does not solve this. It shares the 151,936-token vocabulary, so its logits are just as large, and it uses a
constant 2.47 GB less (the same gap at 727 and 842). It did not run out of memory, but its peak reserved memory reached 15.48 GB
(99%) at 1,313 and 14.68 GB (94%) at 1,360.
- The rest of the pre-hint result holds with the hint's longer contexts. The checkpointed stand-in update fits (11.39 GB reserved,
73%); without checkpointing, both models run out of memory. The largest rollout stage, with all 32 games holding their cache at
the context limit, peaks at 10.24 GB (65%). fp16 log-probabilities differ from fp32 by 0.0058 nats on average over 521 action
tokens (median 0.0022, 99th percentile 0.034, largest 0.053), with no overflow. Playing is 26% of an update.
- The worksheet's cost, 101.4 s per update (26.7 s playing, 74.7 s training), is too high for the real trainer. It uses
random-controller games (10.6 moves on average, up to 20) and the stand-in update. In E6 the real trainer took 81.7 s per update
on average (median 84.0 s, range 63-92 s, 139 updates, playing included), with the policy's 8.6-move games. TensorBoard's wall
clock gives a median of 84.2 s. The worksheet's 177 updates per run fill all 60 T4-hours with training, like the pre-hint run's
205.

## Alternative explanation
- Could the failure come from E1's setup rather than the update: memory left over from earlier stages, or the synthetic batch (a
real game repeated to the target width)? No. Each stage starts with an emptied cache, and the synthetic batch reproduces the real
trainer. E6 logged peaks of 9.30 GB and 10.13 GB (8.66 and 9.44 GiB) at widths 733 and 842. E1's line gives 9.21 GB and 10.01 GB
at the same widths, about 1% lower. Token values and masks do not change tensor sizes.
- Is the cap too strict a test? No. E6 reached 1,313 tokens in its 140th update, with a game of 20 invalid actions. The longest
possible game needs 1,344 tokens, and the trainer allows 1,360. Such a game is rare (1 of 4,480 in E6), but one came within 140
updates.
- Is fragmentation the real cause, so that an allocator setting would be enough? Only partly. The failing runs had enough free
memory in total, so PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True might let micro-batch 4 run, with about 1.5 GB to spare at
the cap. But allocated memory alone is above the 85% gate there. Not tested.
- Could the straight line hide faster growth? The 0.5B steps rise slightly (7.34, 7.48, 7.59 MB per token), so the true need at
the cap may be a little higher than extrapolated, not lower. The 1.5B line rests on two points. The 0.5B line plus the constant
2.47 GB gives the same answer (13.5 GB at 1,313, 13.9 GB at 1,360).
- Why are E1's times above the real trainer's? The random games are longer than the policy's, and every micro-batch is timed at
the widest random game. Section 5b's real GRPO step also took 13.6 s per micro-batch at 727 tokens for 1.5B, about 4.3 s more than
the stand-in update plus the reference pass (9.3 s). The 0.5B gap is similar (4.0 s), so the extra work follows the shared
vocabulary (TRL's fp32 log-softmax and entropy), not the model size. Yet E6's trainer, which runs the same code, spent about 63 s
of each update on training: about 8 s per micro-batch at its mean width of 652. That is faster than both E1 measurements, for an
unknown reason (another Colab T4, or per-call overhead in section 5b). So section 5b's times are not used for cost.
- The new prediction fits_1p5b_grpo_update_at_cap = 0 was written after E6's crash. Its pass confirms the cause rather than
testing it independently. The independent evidence is the slope and the match with E6's logged peaks.

## Decision, and the config keys to change
The 1.5B setup stands, but the main runs cannot start at micro-batch 4: its worst-case update does not fit, and both memory gates
fail. A remedy must be chosen, and measured by re-running E1, before any main run. This run does not choose one. In
configs/explore/shared.json:
- model.name: stays "Qwen/Qwen2.5-1.5B-Instruct" (the 0.5B has the same logits and also fails the 85% gate)
- model.revision and model.fallback_revision: unchanged (the hashes measured here)
- model.gradient_checkpointing: stays true
- grpo.groups_per_update: stays 8
- grpo.micro_batch: stays 4 for now; add "grpo.micro_batch": "E1 (worst-case update)" to "pending"
- cost.seconds_per_update: stays 88. The real trainer's 81.7 s in E6 is within 10% of it, the bar the pre-hint record set for
changing it. Add "cost.seconds_per_update": "E1 (worst-case update)" to "pending", because the remedy may change the cost.
- grpo.updates_per_run: stays 150 (pending on E6). At 88 s per update, 12 runs of 150 updates take 44 T4-hours.

Candidate remedies (estimates from this run; none measured yet):
- Micro-batch 2 (16 micro-batches per update). It halves the logits: about 9 GB allocated at the cap (under 60%). With the
1.2-1.45x fragmentation seen here, reserved memory would be about 10.6-12.8 GB (68-82%), close to the gate, so only a measurement
can tell. Under dr_grpo the update is unchanged: the loss is divided by micro-batch x max_completion_length and by the
accumulation steps, so 2 x 16 equals 4 x 8. validate_options in src/rl_pipeline/train.py currently rejects micro-batches that are
not a multiple of G. E1 measures this remedy with update_games = 2.
- Log-probabilities at action positions only. This removes most of the logits memory (at most 80 action tokens per row out of
1,360), and probably the extra 4 s per micro-batch. It changes TRL's loss code, which the adapter leaves to TRL by design.
- expandable_segments alone may stop the crash, but it cannot pass the 85% gate (88-89% allocated at the cap).
- Not remedies: the 0.5B fallback (99% reserved at 1,313), and lowering max_moves or shortening the hint (these change the
experiment).

## Confidence and caveats
- Memory: high confidence in the failure and its cause. Two models, four widths, three repeats each, and a match within about 1%
with E6's real trainer at the same widths. The 1.5B extrapolation rests on its two widths that fit, backed by the 0.5B's four.
- The 85% gate's margin was gone before the crash. E6's reserved memory sat at 14.0 GiB (96%) from update 2 on, and here the
842-token batch reached 93% reserved. Micro-batch 4 worked in E6 only because no batch came near the cap.
- Cost: moderate confidence. The 81.7 s comes from one run (139 updates) from one start policy; arms that change game length
change it. The gap between section 5b's step times and the real trainer is unexplained.
- Not measured: any remedy, the fragmentation at a smaller micro-batch, and whether expandable_segments prevents the crash. The
crash rate per run is uncertain (one event in 140 updates).
- Follow-ups: choose the remedy; re-run E1 with it (for micro-batch 2, update_games = 2), and start the main runs only when both
memory gates pass at 1,360; add these measurements to docs/findings-2026-12-13-e6-oom.md; E6's record sets updates_per_run.

## Added in the records review (2026-12-15)

These notes were added after the run by the review of the exploratory-run records
(`docs/findings-2026-12-15-explore-records-review.md`). The text above is unchanged.

**Why this run.** This is a planned re-run of E1 in iteration 2, for two reasons:
- the candidate hint raised the token limits, to 1,360 completion tokens and 2,440 context tokens;
- E6's iteration-2 run then ran out of GPU memory at update 140
  (`docs/findings-2026-12-13-e6-oom.md`).

So E1 now measures the worst-case GRPO update at the new completion cap. An earlier attempt
(`E1-20261209T051041Z-3440aa4-pilot`) measured the new limits, but without the hint in its
controller games, and wrote no decision.

**Notes from the review.**
- **The proposed values were not copied, and the record says why.** `summary.json` proposes
  101.4 s per update and 177 updates per run, from E1's own worksheet. The record keeps 88 s and
  150 updates and gives its reasons in its Decision section.
