# Prompt-format probes: base model, dev games, 16 candidates (2026-12-06)

Evidence for a design draft, sections 2.3 and 2.4 (a working document that is not in the
repository; its findings are in
[`docs/findings-2026-12-06-policy-context.md`](../../docs/findings-2026-12-06-policy-context.md)).
The question was why most actions in the saved baselines are invalid:
context length, or the prompt format.

These are throwaway diagnostic scripts, not pipeline code. They import the repository's
`src/` (environment, parser, catalog, `public_prompt`) and rebuild the new prompt formats
themselves; nothing in `src/` was changed. The files are byte-for-byte copies of what ran.

## Setup shared by all probes

- Model `Qwen/Qwen2.5-1.5B-Instruct`, revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`,
  fp32, CPU, one game at a time (batch size 1, no padding).
- Dev games from the repository's manifests, first N games, named and anonymous variants.
- An explicit `GenerationConfig` or a hand-written sampling step, so the model repo's
  `generation_config.json` (`repetition_penalty=1.1`) is never applied.
- Prompt formats: R0 is the current `public_prompt` as raw text. R1 adds headers, `Q3:` and
  `G3: name=...` lines. R2 adds a closing instruction. C0–C3 use Qwen's chat template:
  C0 current text with Qwen's default system message, C1 current text with our own system
  message, C3 R2's text with the default system message, C2 R2's text with our own system
  message. The exact strings are in `format_probe.py`.

## Files

| File | What it is |
|---|---|
| `first_move_probe.py`, `probe.jsonl` | Greedy first move, current raw format, table cut to 8, 16 or 32 rows (context-length test, 50 games). |
| `probe_INVALID_repetition_penalty.jsonl` | **Invalid, do not use.** An earlier version of `first_move_probe.py` called `generate` without a `GenerationConfig` and so inherited `repetition_penalty=1.1`; kept only as a record. |
| `format_probe.py`, `format_probe.jsonl`, `format_probe.log` | First move under each prompt format (160 records): exact probability that one temperature-1 sample is a valid action (walk over the ID tree), its split into questions and guesses, and the greedy action. The log covers one invocation only; the script resumes from its output file, and the other cells were written by a later invocation. The `check:` line is the tree walk checked against a full forward pass. |
| `multiturn_probe.py`, `multiturn.jsonl` | Full greedy games, R0 and C1, 10 games per variant, KV cache kept across moves. Each R0 game is compared with the saved baseline game. |
| `sampled_groups_probe.py`, `sampled_groups.jsonl`, `sampled_groups.log` | Full sampled games (temperature 1, full vocabulary), R0 and C2, 5 games per variant, 4 rollouts per game sharing the prompt, seed 0, `TaskReward(move_cost=0.02)`. |
| `feedback_wording_probe.py`, `feedback_wording.jsonl`, `feedback_wording.log` | Does the model use the answers, and does restating the question in the feedback help? Forced histories of 1, 3 or 5 informative questions, two wordings, true vs flipped answers, exact next-action probabilities (240 conditions). See "Feedback wording" below. |
| `summarize_probe.py`, `summarize_multiturn.py`, `summarize_sampled.py`, `summarize_feedback_wording.py` | Print the tables used in the design draft from the `.jsonl` files. |

## How they were run

From the repository root, with the project environment (`uv sync --extra cpu`) and
`HF_HUB_OFFLINE=1` once the model is cached. Each script's first argument is the repository
root and the second the output file; the rest is in the script's docstring. The game
manifests (`data/manifests/`) are not tracked, so the first argument must be a checkout that
has them; these runs used the main checkout, whose `src/` was identical (commit `9b27755`).

```bash
P=results/context-probes-dev-c16-12-06-26
python $P/sampled_groups_probe.py . $P/sampled_groups.jsonl 5 4 0 \
  "R0 raw, current text" "C2 chat, custom system, headers + end instruction"
PYTHONIOENCODING=utf-8 python $P/summarize_sampled.py $P/sampled_groups.jsonl
```

Memory: the fp32 model needs about 6.5 GB. Run one probe at a time.

## Results in brief

Observed (details and tables in the design draft):

- Current raw format, first move: 7% (named) and 11% (anonymous) of temperature-1 samples
  are valid actions. Greedy decoding hid this: all 10 greedy named first moves were valid.
- Shorter tables did not help (8 rows: 8/10 and 2/10 greedy valid).
- Chat template plus our own system message plus a closing instruction (C2): at least 99%
  valid, at 16 and 32 candidates.
- Sampled groups: under R0, 1–4% of actions are valid, 35 of 40 rollouts loop on invalid
  text, and in 0 of 10 groups do the rewards differ. Under C2, 100% are valid, no loops,
  3 of 10 groups have differing rewards; the model asks at most one question, then guesses.
- Greedy multi-turn: all 20 R0 games are identical, move for move, to the saved baseline
  games, while the probe keeps a KV cache across moves and the saved run did not.

Interpretation (a hypothesis): without the chat template the instruct model continues the
document instead of answering, so it writes table rows, both sides of the dialogue and
counts up through the transcript.

## Feedback wording: does the model use the answers? (decision D5)

**Question.** After a move the model sees `Environment: yes. Moves remaining: 17.`, which
does not say which question "yes" answers; the model must link it to its own `Q3` and look
up Q3 in the question list about 1,000 tokens earlier. Would restating the question,
`Environment: Q3 (is milk true?) yes. Moves remaining: 17.`, help the model use the
answers?

**Method.** The untrained model asks at most one question before guessing, so ordinary games
cannot show this. `feedback_wording_probe.py` forces the history instead. For each of the
first 10 dev games (16 candidates), named and anonymous, it asks K = 1, 3 or 5 informative
questions (greedy expected information gain, the choice of a good player), leaving about
8, exactly 2 and exactly 1 consistent candidates. Each history is shown with both wordings,
and with the true answers or with every answer flipped (same questions). The format is C2
(chat template, custom system message, headers, closing instruction); every transcript was
checked against Qwen's own chat template. The probability of each clean next action
(`<ID><|im_end|>`) is computed exactly by walking the ID tree, checked against a full
forward pass (0.135568 vs 0.135568). 240 conditions; run by the requester in their own
terminal on 2026-12-06, 13:32–14:21 (fp32, CPU).

Measures: *consistency*, the share of the guess probability on candidates consistent with
the true answers (chance = consistent / 16); *answer effect*, consistency when shown true
answers minus when shown flipped answers (0 = answers ignored); *repeat share*, the share of
the question probability on questions already asked.

**Observed** (both variants pooled, 20 game-variant pairs per row):

| K | Wording | Valid | Guess | Consistency, true | Consistency, flipped | Answer effect | Chance | Repeat share |
|---|---|---|---|---|---|---|---|---|
| 1 | current | 0.988 | 0.973 | 0.484 | 0.481 | +0.003 | 0.487 | 0.004 |
| 1 | restated | 0.990 | 0.983 | 0.482 | 0.478 | +0.003 | 0.487 | 0.003 |
| 3 | current | 0.991 | 0.825 | 0.109 | 0.109 | +0.000 | 0.125 | 0.019 |
| 3 | restated | 0.991 | 0.844 | 0.110 | 0.112 | −0.002 | 0.125 | 0.012 |
| 5 | current | 0.994 | 0.796 | 0.057 | 0.057 | +0.000 | 0.062 | 0.026 |
| 5 | restated | 0.993 | 0.825 | 0.062 | 0.056 | +0.006 | 0.062 | 0.024 |

Restated minus current answer effect, paired by game and variant (95% bootstrap interval):
K=1 +0.000 (−0.009 to +0.009); K=3 −0.002 (−0.007 to +0.002); K=5 +0.006 (+0.003 to
+0.010). Named and anonymous agree (tables printed by `summarize_feedback_wording.py`).

- The base model's guesses ignore the answers under both wordings: consistency is at
  chance, and flipping every answer leaves the guesses unchanged (answer effect at most
  0.007).
- Restating the question makes no practical difference. The only interval that excludes zero
  (K=5) is +0.006 of guess probability, against a chance level of 0.062.
- Guesses lean to the first rows whatever the answers: 43% of the guess probability is on
  G0–G4 (31% if uniform), 26% on G10–G15 (37.5% if uniform).
- The chat format holds over multi-turn history: 99% of the next-action probability is on
  clean valid IDs after 1–5 moves, with either wording.
- Restating does not make the model copy the question back: repeat share stays at 1–3%.
- After one answer the model almost always guesses (97–98%); after 3–5 forced questions the
  guess share falls to about 80%.

**Interpretation (hypotheses, not tested here).** The wording is not what limits the base
model: it does not attempt the deduction at all, so there is nothing for clearer feedback to
improve yet. Whether a policy that is learning to deduce would learn faster with restated
answers is a different question that only training runs can answer. For training, using
the answers has to be learned from reward: with the task reward, a sampled guess is rewarded
only when it is right, about 1 time in 16 at the start, so an SFT start (E3) or a reward for
informative questions is likely needed before GRPO has much to reinforce.

**Limitations.** Untrained model only; 10 games per variant; one restated wording; forced
histories use the questions a good player would ask, not the model's own; clean actions only
(a lower bound on valid actions).

## Known limitations

- Small samples: 10 games per cell for first moves and greedy games, 5 games × 4 rollouts
  per cell for sampled groups.
- The scripts do not pass the repository's `ruff` rules (13 findings, all style; checked
  that none changes a result). Exclude this folder from linting or fix the style if it is
  committed.
