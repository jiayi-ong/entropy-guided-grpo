# Findings: E6 ran out of GPU memory at update 140 (2026-12-13)

## Why this report exists

E6 (`E6_learning_curve_forecast`) measures a learning curve at five points and checks a
forecast against the last point. Its pilot run `20261213T170153Z-6bc671a-pilot`, on a Colab
T4 with a 240-minute budget and 142 planned updates, stopped with `CUDA out of memory` at
update 140. That was after point 4 (update 71), whose forecast was written, and before
point 5 (update 142), the point the forecast is checked against.

Earlier notebooks had concluded that training fits a free T4. This report:
- explains the cause of the crash;
- says whether that conclusion was wrong;
- lists what the crash means for the main runs.

The analysis used only the saved notebook output and the library source. The run folder
itself stayed on the Colab machine.

## What happened

The error came from the backward pass of a GRPO update:

> Tried to allocate 2.97 GiB. GPU 0 has a total capacity of 14.56 GiB of which 2.07 GiB is
> free. … 9.80 GiB is allocated by PyTorch, and 2.55 GiB is reserved by PyTorch but
> unallocated.

The training log prints one record per update with the batch's token counts. Updates
1–139 ran normally, at about 78 s each. The crash came while training on the 140th
rollout batch, after its games had been played and scored.

## Cause

### 1. The failing request is one full-vocabulary logits tensor in fp32

To score a completion, the update computes the model's logits: one score per vocabulary
token, at every completion position. The request matches that tensor exactly for one
micro-batch:

  4 rows × 1,311 positions × 151,936 vocabulary entries × 4 bytes = 2.97 GiB.

The code makes it this large for three reasons:
- **fp32, not fp16.** Training runs in fp16 mixed precision, and accelerate casts the
  model's outputs to fp32 (`convert_outputs_to_fp32`, accelerate 1.11.0,
  `accelerator.py:1756`).
- **Every completion position.** TRL 0.29.0 computes logits for
  `logits_to_keep = completion width + 1` positions (`grpo_trainer.py:2040` and `:1067`).
  It divides them by the sampling temperature, which makes a new tensor of the same size
  (`:1078`). Then it takes log-probabilities with `selective_log_softmax` (`utils.py:552`).
- **The backward pass builds more tensors of the same size:** the gradients of the
  gather and the log-sum-exp, then of the division and the slice.

So the update holds several tensors of this size at once.

### 2. One long game sets the width of every micro-batch in its update

TRL pads all 32 completions of an update to the longest one
(`grpo_trainer.py:1652`), and only then splits them into 8 micro-batches of 4 (`:1126`).
The longest game of the 32 therefore sets the logits width for all 8 micro-batches.

### 3. Update 140 contained a game far longer than any before

The log gives, per update, `tokens/padded_batch` = 32 × (longest prompt + longest
completion) and `tokens/prompt` (the sum of prompt lengths). From these:

  longest completion ≈ padded_batch / 32 − prompt / 32.

This slightly overstates the longest completion, because it subtracts the mean prompt
length (1,064–1,069 tokens) rather than the longest. The estimates were:

| Updates | Longest completion in the batch (tokens) |
|---|---|
| 1–139 | 372 to 845 (median 679) |
| 140 | about 1,317 |

The 1,317 estimate agrees with the 1,311 positions implied by the 2.97 GiB request.

The cap is `model.max_completion_length` = 1,360. By `check_token_limits`
(`src/rl_pipeline/rollout.py:240`), the longest possible Zoo game needs 1,344 completion
tokens. That requires all 20 moves, with every feedback turn listing all 16 candidates
(E1's header). A completion of about 1,311 tokens is 97.5% of that worst case.
- *Inference, not verified:* the game was a near-20-move stall whose actions removed
  almost no candidates. The batch's records would confirm it. They are in
  `trainer/batches/step-00000139/rank-0/` of the run folder on the Colab machine.

### 4. Fragmentation set the moment; the width is the cause

When the error happened, free memory plus reserved-but-unused memory was
2.07 + 2.55 = 4.62 GiB, more than the 2.97 GiB requested. No single block was large
enough, so fragmentation decided the moment of failure. The underlying cause is the
width.
- Each fp32 copy of the logits grows by 4 × 151,936 × 4 bytes = 2.32 MiB per completion
  token.
- At 1,311 tokens, three live copies would be about 9 GiB. On top of that come about
  3 GiB of fp16 weights and about 1 GiB of checkpointed activations, on a 14.56 GiB card.
  The count of three is the estimate in E1's Eq. E1.2, not a measurement.
- At E6's previous largest width (845), the same count gives about 6 GiB.

**About 94% of this memory is for positions the loss ignores.** The loss uses only the
policy's action tokens. TRL's `completions/max_length`, which counts only those tokens,
never exceeded 78 per row in E6. The rest of the completion is environment feedback,
which is masked out of the loss but still gets full-vocabulary logits.

## Was the "fits a free T4" forecast wrong?

No. It was right for what it measured, and later used beyond that range. The records
said so at the time.

- **E1 (pre-hint run `20261207T031047Z-93f24be`) measured a fit,** at 9.16 GB peak
  reserved for the checkpointed update.
  - Its update kept 501 logit positions. The completion limit before the candidate hint
    was 560 tokens; the hint raised it to 1,360 (2.4×).
  - E1's record warned: "not enough for a larger microbatch or a longer context without
    measuring again", and "Re-run E1 if … the context limit … change[s]".
  - E1 has not been re-run since the hint.
  - E1's update is also a stand-in (masked NLL without accelerate's fp32 output cast or
    TRL's loss), so it understates the real update's memory.
- **E3 and E4 flagged the gap explicitly:** "E1 has not checked memory at the new
  1,360-token limit."
- **E4 measured the real GRPO update, but only on typical batches.**
  - Its "longest game (78 completion tokens)" is TRL's `completions/max_length`. That
    counts action tokens, not the padded width that drives memory. The width is visible
    only in `tokens/padded_batch`.
- **E4 understated how tight memory was, through a unit error.**
  - It reported "14.4 of the T4's 15.6 GiB". The T4 has 15.6 GB = 14.56 GiB (the error
    message above confirms it).
  - Its peak reserved memory was therefore about 98–99% of the card, above E1's own 85%
    gate.
- **E5's `matrix_fits_budget` gate counts GPU hours, not memory.** It says nothing about
  whether an update fits.

## What it means for the main runs

- **A crash in any given run is likely, not rare.**
  - E6 hit the trigger once in 140 updates. Taken as a constant rate, the chance of at
    least one crash in a 150-update run is about 66%.
  - With one event the uncertainty is wide: the exact 95% interval for the rate gives
    3% to over 99% per run.
  - The rate is probably not constant: it depends on how often the policy stalls,
    which training can change.
- **The rate may differ between arms** (inference). E5 saw arm B stall more often than I
  or S (13 move-limit training games out of 416, against 5 and 2). If arms crash at
  different rates and crashes are handled case by case, the arms stop differing only in
  their reward. Any remedy must apply to all arms in the same way.
- **Resuming probably repeats the crash** (inference from `src/rl_pipeline/trainer.py`,
  lines 133–142). The trainer caches each rollout batch under a key built from the
  prompts and the adapter weights, and reuses it on resume. A resumed run replays the
  same long batch. Retrying does not help; the worst case itself must fit.
- **E6 has no answer yet.** Point 5 was never measured, so its gate (power law against
  the constant forecast) cannot be evaluated. `grpo.updates_per_run` stays at E1's
  provisional 150. Points 0–4 and `forecast.json` exist only on the Colab machine.
- **E1's pending re-run would not catch this as it stands.** Its update stage is the
  stand-in, run on the 4 longest controller games, not on the 1,360-token worst case.

## Options, to choose after the measurement

These are listed, not chosen. Each needs the measurement below first.

- **Compute log-probabilities only at action positions.** This would remove most of the
  logits memory. It changes TRL's loss code, which the adapter (`trainer.py`) leaves to
  TRL by design.
- **Micro-batch 2 instead of 4.** This halves the logits. Under `dr_grpo` the loss is
  divided by (micro-batch × `max_completion_length`) and by the accumulation steps, so
  2 × 16 gives the same update as 4 × 8. `validate_options` currently rejects
  micro-batches smaller than the group size.
- **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.** This reduces fragmentation
  without changing the update, but it may not be enough at the 1,360-token cap.
- **The 0.5B fallback.** It shares the 151,936-token vocabulary, so its logits are just
  as large. It saves only about 2 GB of weights.

Lowering `max_moves`, or shortening the candidate list in the hint, would change the
experiment itself.

## What is verified and what is inferred

Verified from saved output and source code:
- the size and timing of the failing request;
- the per-update widths;
- TRL's padding and logits path, and accelerate's fp32 cast;
- the content of the E1/E3/E4/E5 records.

Inferred, and still to check:
- that the long game was a stall;
- that about three fp32 copies are alive at the peak;
- the crash rate per run, and whether it differs by arm;
- that resuming repeats the crash.

## Next step: measure the worst case on a T4

E1 gains a section "5b. Worst-case GRPO update". It runs TRL's own loss on one
micro-batch of 4 rows, through the accelerate fp16 wrapper as in training, at four
completion widths:
- the longest random game's real width;
- 845 (E6's largest before the crash);
- 1,311 (the crash);
- 1,360 (the cap).

It records peak memory for both models. The cause above is confirmed if:
- peak memory grows about linearly with the width, at roughly k × 2.32 MiB per token
  with k ≈ 3. E1 reports decimal units: 2.43 MB per copy, about 8 MB per token with
  activations;
- the update runs out of memory, or passes 85% reserved, at widths of 1,311 or more.

If the results differ, the investigation reopens. Candidates are another buffer that is
still alive, the reference pass for the KL term, or rollout cache memory that was not
released.

## Where the raw results live

- The crash and the training log: `temp/notebooks run 2/E6_learning_curve_forecast.ipynb`,
  cell 19 (local copy of the executed notebook). Parsing the `tokens/padded_batch` and
  `tokens/prompt` records of that cell reproduces the width table.
- The run folder: `runs/explore/E6/20261213T170153Z-6bc671a-pilot/` on the Colab machine.
  It was not exported, because the export cell did not run.
- The earlier records: `results/explore/E3`, `E4` and `E5` (`decision.md`), and the
  pre-hint E1 notebook in `notebooks/explore/reference/run-1-pre-hint/`.
