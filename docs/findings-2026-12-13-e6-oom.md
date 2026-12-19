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

The analysis uses the saved notebook output, the library source, and the run folder,
which was exported after the crash. The run folder confirmed most of the first analysis
and corrected one inference (what made the game long, section 3).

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

  4 rows × 1,313 positions × 151,936 vocabulary entries × 4 bytes = 2.97 GiB.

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

The run folder keeps every training game (`trainer/batches/step-*/rank-0/*.json`). The
longest completion of each update's 32 games was:

| Updates | Longest completion in the batch (tokens) |
|---|---|
| 1–139 | 370 to 842 (median 677) |
| 140 | 1,313 |

The training log gives the same numbers without the run folder. Its
`tokens/padded_batch` is 32 × (longest prompt + longest completion). For update 140 that
is 32 × (1,070 + 1,313) = 76,256, exactly the logged value.

The cap is `model.max_completion_length` = 1,360. By `check_token_limits`
(`src/rl_pipeline/rollout.py:240`), the longest possible Zoo game needs 1,344 completion
tokens. That requires all 20 moves, with every feedback turn listing all 16 candidates
(E1's header). The 1,313-token game is 97.7% of that worst case.

**What made the game so long: 20 invalid actions in a row.** The game is
`step-139-rank-0-group-5-sample-0`.
- The policy wrote `Q0.`, `Q2.`, `Q6.`, `Q1.`, … (question IDs with a trailing period),
  and finally `G15.`. The ID parser rejected every one.
- So no candidate was ever removed. Every feedback turn listed all 16, and the game ended
  at the move limit. 80 of its 1,313 completion tokens are actions.

This corrects the first analysis, which guessed a stall on questions that removed nothing.

**It is the only such game in the run.**
- Across all 4,480 training games, 95 of 38,537 actions were invalid (0.25%). The rate
  did not rise over training.
- Six games hit the move limit. The other five had valid actions (at most one invalid)
  and completions of 687–724 tokens, because their questions removed candidates and
  shortened the list.

So an ordinary 20-move game is about half the dangerous width. The extreme width needs a
sustained format failure under temperature-1 sampling. Greedy evaluation had a
valid-action rate of 1.0 at every measured point.

### 4. Fragmentation set the moment; the width is the cause

When the error happened, free memory plus reserved-but-unused memory was
2.07 + 2.55 = 4.62 GiB, more than the 2.97 GiB requested. No single block was large
enough, so fragmentation decided the moment of failure. The underlying cause is the
width.
- Each fp32 copy of the logits grows by 4 × 151,936 × 4 bytes = 2.32 MiB per completion
  token.
- At 1,313 tokens, three live copies would be about 9 GiB. On top of that come about
  3 GiB of fp16 weights and about 1 GiB of checkpointed activations, on a 14.56 GiB card.
  The count of three is the estimate in E1's Eq. E1.2, not a measurement.
- At E6's previous largest width (842), the same count gives about 6 GiB.

**The training memory log agrees.** `trainer/metrics-0.jsonl` records, after each
update, the running maximum of allocated memory since the session started.
- It rose only when a wider batch arrived: 7.92 GiB (width 568, update 1), 8.66 GiB
  (733, update 2) and 9.44 GiB (842, update 25).
- The last step is 7.1 MiB per completion token. That is about three fp32 copies, after
  subtracting about 0.5 MiB of checkpointed activations per token.
- Extrapolated to 1,313 tokens, this gives 12.7 GiB. The failure implies 12.77 GiB
  (9.80 allocated + 2.97 requested).
- Reserved memory sat at 14.0 GiB (96% of the card) from update 2 on.

Two jumps are thin evidence for a slope. E1's §5b measures it directly.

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
  - E6 hit the trigger once in 140 updates (one game in 4,480). Taken as a constant
    rate, the chance of at least one crash in a 150-update run is about 66%.
  - With one event the uncertainty is wide: the exact 95% interval for the rate gives
    3% to over 99% per run.
  - The rate is probably not constant: it depends on how often sampling produces a
    sustained format failure, which training can change.
- **Whether the rate differs between arms is unknown.** The trigger was a run of invalid
  actions, not the valid-action stalls that E5 counted. B stalled more than I or S
  there, but such games stay near 700 tokens. If format failures turn out to differ by
  arm, and crashes are handled case by case, the arms stop differing only in their
  reward. Any remedy must apply to all arms in the same way.
- **Resuming probably repeats the crash** (inference from `src/rl_pipeline/trainer.py`,
  lines 133–142). The trainer caches each rollout batch under a key built from the
  prompts and the adapter weights, and reuses it on resume. A resumed run replays the
  same long batch. Retrying does not help; the worst case itself must fit.
- **E6's forecast fails its gate even without point 5.**
  - Point 5 was never measured, so the first half of the gate (power law against the
    constant forecast) cannot be evaluated.
  - The second half can. The fitted exponent changes by up to 73% when one fitting point
    is dropped, against a 50% limit.
  - So the pre-registered rule keeps E1's 150 updates either way.
  - The curve itself is nearly flat: by update 71 the policy had closed 1.5% of the gap
    to the probe-EIG ceiling.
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
  without changing the update. The memory log suggests the cap needs about 13.1 GiB
  allocated, 90% of the card. That might fit without fragmentation, but with little
  margin and above the 85% gate.
- **Stop sustained invalid-action runs from reaching full width.** This targets what
  actually triggered the crash. Any such change alters the game, so it is a design
  decision, not a memory fix.
- **The 0.5B fallback.** It shares the 151,936-token vocabulary, so its logits are just
  as large. It saves only about 2 GB of weights.

Lowering `max_moves`, or shortening the candidate list in the hint, would change the
experiment itself.

## What is verified and what is inferred

Verified from saved output, the run folder and source code:
- the size and timing of the failing request;
- the per-update widths;
- the long game's 20 invalid actions;
- the invalid-action and move-limit counts over training;
- TRL's padding and logits path, and accelerate's fp32 cast;
- the content of the E1/E3/E4/E5 records.

Inferred, and still to check:
- that about three fp32 copies are alive at the peak (the memory log suggests it, from
  two points);
- the crash rate per run, and whether it differs by arm;
- that resuming repeats the crash.

## Next step: measure the worst case on a T4

E1 gains a section "5b. Worst-case GRPO update". It runs TRL's own loss on one
micro-batch of 4 rows, through the accelerate fp16 wrapper as in training, at four
completion widths:
- the longest random game's real width;
- 842 (E6's largest before the crash);
- 1,313 (the crash);
- 1,360 (the cap).

It records peak memory for both models. The cause above is confirmed if:
- peak memory grows about linearly with the width, at roughly k × 2.32 MiB per token
  with k ≈ 3. E1 reports decimal units: 2.43 MB per copy, about 8 MB per token with
  activations;
- the update runs out of memory, or passes 85% reserved, at widths of 1,313 or more.

If the results differ, the investigation reopens. Candidates are another buffer that is
still alive, the reference pass for the KL term, or rollout cache memory that was not
released.

## Outcome (added 2026-12-13)

- **The cause is confirmed.** E1-20261213T220954Z-c951065-pilot ran this measurement with 4
  rows. Memory grew by 7.33 MB per completion token for 1.5B (about 3 fp32 copies), and the
  update ran out of memory at 1,313 and 1,360 tokens.
- **The remedy is micro-batch 2.** `validate_options` no longer rejects it: TRL shuffles
  each update's rows before splitting them, so micro-batches never held whole groups.
  `test_dr_grpo_update_does_not_depend_on_the_microbatch` shows the update is unchanged.
- **It fits.** E1-20261213T235542Z-2f433a1-pilot measured 2 rows: 3.79 MB per token, and
  11.49 GB peak reserved at the 1,360-token cap (73.5% of the T4, under the 85% gate).
  `grpo.micro_batch` is now 2 in `configs/experiments/shared.json`.
- **Still to check:** the real trainer over a full run at micro-batch 2. E6's re-run will
  log its peak reserved memory.

## Where the raw results live

- The crash, the training log and the small run files:
  `results/experiments/iteration-2-candidate-hint/E6-20261213T170153Z-6bc671a-pilot/`. It holds:
  - the executed notebook (`notebook.ipynb`; the crash is in cell 19);
  - the per-update metrics and memory (`trainer/metrics-0.jsonl`);
  - points 0–4 (`checkpoints_metrics.jsonl`) and `forecast.json`.
- The full run folder, with every training game and turn (`trainer/batches/`) and the dev
  games of points 0–4 (`eval_games.jsonl`), is too large for git. It is in the run's Drive
  zip, and locally in `temp/E6-20261213T170153Z-6bc671a-pilot/`.
- The earlier records are in iteration 2's E3, E4 and E5 folders, and the pre-hint E1 run is
  in `results/experiments/iteration-1-pre-hint/E1-20261207T031047Z-93f24be-pilot/`. See the
  iteration log, `results/experiments/README.md`.
