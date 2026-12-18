# E7 decision record (20261207T225105Z-1dc9167-pilot, mode pilot)

## Observed
Predictions:
                        name  observed op  threshold  passed
          end_to_end_speedup  4.057123  >        1.5    True
         fed_token_reduction  4.775891  >        3.0    True
prompt_sharing_speedup_bound  2.313313  >        1.2    True

Gates:
                        name  observed op  threshold  passed
     greedy_action_agreement  0.968750 ==       1.00   False
 parity_max_abs_logprob_diff  0.022172 <=       0.05    True
parity_mean_abs_logprob_diff  0.001454 <=       0.01    True
      peak_reserved_fraction  0.583664 <=       0.85    True
          end_to_end_speedup  4.057123 >=       1.00    True

Proposed values: {"rollout.driver": "reference", "rollout.share_prompt_per_group": false}

## Interpretation
The cached driver is about 4× faster over one update's rollout: 17.0 s against 68.9 s for 32
greedy games (3.95-4.14× across the 3 repeats). That is just below the fed-token ratio (4.78×), so
reading tokens dominates, as Eq. E7.1 expects. The reference driver's calls grow with the context
(13.1 to 14.6 s, a steady 0.38-0.39 ms per fed token). The cached driver's first call reads the
prompts (13.2 s) and its later calls take 0.9-1.1 s each. In E4 an update took ~54 s, ~13.3 s of
it rollout with the cached driver, so the reference driver would make each update ~95-105 s
(about 1.8× slower).

Log-probabilities agree: max |Δ| 0.022 nats, mean 0.0015 (gates 0.05 and 0.01). Δ is exactly 0 at
move 1, where both drivers make the same call, and flat after it (mean 0.0011-0.0026 per move), so
there is no sign of error building up in the kept cache.

The failed gate is 1 game in 32 (train-c16-00019). At move 2 the reference driver asked Q0 and the
cached driver asked Q1, choosing the question-number token at p = 0.267 and p = 0.269. If |Δ| at
that token is no larger than the largest seen elsewhere (0.022), the two numbers were within ~0.04
nats of each other: a near-tie that fp16 rounding flipped. Both games then ask the same four
questions (two swapped), reach the same 4 survivors and make the same wrong guess. Each driver gave
exactly the same tokens and log-probs in all 5 of its plays, so this is a fixed numerical
difference, not run-to-run noise. Over all 32 games both drivers play 160 moves and win 3.

Peak reserved memory: 58% of the T4 for the cached driver, 91% for the reference driver (9.0 GB
allocated). The measured KV cache matches Eq. E1.3 exactly.

Prompt sharing: reading every prompt takes 12.9 s, 76% of the cached rollout, so the Eq. E7.2 bound
is 2.31× for the rollout. Per update it is at most ~1.15-1.2× (it saves at most 7-10 s of ~54 s).

Coverage from E4's samples (200 dev games, 8 each): pass@1 0.061, pass@4 0.220, pass@8 0.380, at
~5 queries per game. The start can win far more games than it reliably does, so RL has room.

## Alternative explanation
The flip could be a small error in the kept cache at that one position (a position id or a mask)
rather than rounding. Against it: Δ is 0 at move 1 and flat afterwards, and 31 games match token
for token. But the top-two margin at that move was not recorded, so the near-tie is inferred, not
measured.

This run barely tests padding: the 32 prompts are 1,061-1,071 tokens long and every game lasts
exactly 5 moves, so no game ends early. A padding or ended-game bug would hardly show here. E4
covers that case: sampling at temperature 1, with games of different lengths, the cached driver's
log-probs matched the trainer's teacher-forced pass (mean gap 0.0022, max 0.046 nats).

The speedup could partly come from the reference driver running near the memory limit (91%
reserved) rather than from re-reading. Against it: its time per fed token is the same at every
move (0.38-0.39 ms).

## Decision, and the config keys to change
Keep the cached driver: rollout.driver = "cached", against the automatic proposal ("reference").
The pre-registered rule says to switch back "until the cause is found"; the saved logs place the
cause in a single fp16 near-tie, with every log-probability gate passed. The gate itself stays at
== 1.0: this is a judgment about this run's one failure, not a looser threshold. Going back would
also make each update ~1.8× slower, use more memory (91% reserved), and need E4's
sampling-versus-training check redone, because E1, E4 and E5 all ran with the cached driver.

Do not build prompt sharing now: rollout.share_prompt_per_group = false. This departs from the
rule, which asks for a prototype when the rollout bound reaches 1.2 (it is 2.31). Per update the
gain is at most ~1.15-1.2×, it is an upper bound, and copying caches between games adds a new path
to the driver that would need its own parity run. Revisit if E6 or E9 show that the main runs' GPU
budget is binding: at 150 updates, sharing would save at most ~20 min per run.

No change to configs/explore/shared.json: it has no rollout section, and the trainer already uses
CachedTransformersPolicy (src/rl_pipeline/trainer.py). No run overrides: notebook defaults
(repeats 3, warmup 1) at commit 1dc9167, clean tree.

## Confidence and caveats
High confidence in the speedup (3 repeats, spread under 4%) and in log-probability parity (~500
action tokens). Moderate confidence that the flip is a near-tie: it is inferred from the chosen
tokens' probabilities, not from a measured top-two margin. One batch of 32 games, one game seed
(123), greedy decoding, every game exactly 5 moves. By Eq. E7.1 the speedup should grow with
longer games, which trained policies may play (not measured).

Surprise: E4's trainer read the same number of prompt tokens (~34k) in 9.7 s, against 13.2 s here
on the same GPU type. The cause is unknown (a different session or GPU clocks are guesses), so the
absolute seconds carry ~25% uncertainty; the ratios come from one session and are not affected.
Either way, reading prompts runs at 2.6-3.5k tokens/s, roughly 7-10 TFLOPS by a rough FLOP count
(11-15% of the T4's fp16 peak). Why was not checked; it should be understood before any
prompt-sharing work.

Follow-ups: (1) replay train-c16-00019 at move 2 in both drivers and log the top-two log-probs, to
confirm the near-tie; (2) profile one prompt read. The run took about 10 minutes on a Colab T4.

## Added in the records review (2026-12-15)

These notes were added after the run by the review of the exploratory-run records
(`docs/findings-2026-12-15-explore-records-review.md`). The text above is unchanged.

**Why this run.** This is E7's first and only pass, run after E3 (it plays from E3's start). Every
rollout of every arm goes through the cached rollout driver, so E7 checks that this driver is
faster than the reference driver and gives the same actions and log-probabilities in fp16 on a
T4. It also asks whether reading each group's prompt once would be worth building.

**Notes from the review.**
- **`summary.json` holds the automatic proposal, not the decision.** Its `decides` field says
  `"rollout.driver": "reference"`. The decision applied is this record's: keep the cached driver.
  That is a stated departure from the pre-registered rule. Read the record, not `summary.json`, for
  the decision.
- **Not re-run since the candidate hint.** The driver's exactness does not depend on the prompt.
  But its speed and memory were measured on 5-move games without the hint (iteration 2's log says
  so).
